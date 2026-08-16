"""Assemble the analysis-ready feature matrix.

This is the pivot point of the pipeline. Everything upstream is rasters on a
common grid; everything downstream — attribution, the physics-informed network,
scenario simulation — works on the tabular matrix produced here.

The tabular form is deliberate. It collapses roughly 20 GB of imagery into a few
hundred megabytes of Parquet, and it carries no dependency on rasterio, GDAL or
any local path, so ``models/`` trains identically on this laptop, on Kaggle or on
Colab. Portability is a property of the data handoff rather than something
retrofitted later.

Two groups of columns deserve note:

*Fractional cover* (``tree_frac``, ``built_frac``, ...) is what interventions
actually modify. Per decision D2 these are continuous neighbourhood fractions,
never class labels, because a 30 m pixel is never wholly one surface and a
scenario that adds 30% canopy has to be representable.

*Physics columns* (``dTs_dalbedo``, ``dTs_def``, ``ef_inferred``) carry the
per-pixel energy-balance derivatives from decision D5. They are the targets the
network's input gradients are trained to match.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from ..acquire import landsat, meteo
from ..acquire.lulc import CLASSES, NAME_TO_CODE
from ..config import Config
from ..grid import Grid
from ..physics import emissivity as em
from ..physics import energy_balance as eb
from ..physics import rte
from . import geography, morphology, spectral

#: Columns an intervention may perturb. Kept explicit so a typo in
#: interventions.yaml fails loudly instead of silently modifying nothing.
MUTABLE_FEATURES = (
    "albedo", "emissivity", "ndvi", "fvc", "ndwi",
    "tree_frac", "grass_frac", "water_frac", "built_frac", "impervious_frac",
    "svf",
)


def _read(path: str | Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1)


def load_static_layers(cfg: Config, grid: Grid) -> dict[str, np.ndarray]:
    """Load the time-invariant rasters produced by the acquire stage."""
    raw = Path(cfg.path("raw"))
    latest_year = max(cfg.lulc.years)

    layers = {
        "lulc": _read(raw / "lulc" / f"io_{latest_year}.tif"),
        "lulc_crosscheck": _read(raw / "lulc" / "worldcover.tif"),
        "lulc_agreement": _read(raw / "lulc" / "agreement.tif"),
        "elevation": _read(raw / "dem" / "elevation.tif"),
        "built_surface": _read(raw / "ghsl" / "built_surface.tif"),
        "built_height": _read(raw / "ghsl" / "built_height.tif"),
        "population": _read(raw / "ghsl" / "population.tif"),
    }

    # OSM layers are optional: the Overpass fetch is slow and the pipeline must
    # not depend on it. LULC covers the same ground more coarsely.
    for name in ("water", "green", "roads"):
        path = raw / "osm" / f"{name}_frac.tif"
        layers[f"osm_{name}"] = _read(path) if path.exists() else None

    return layers


def cover_fractions(
    lulc: np.ndarray, grid: Grid, cfg: Config, radius_m: float = 150.0
) -> dict[str, np.ndarray]:
    """Neighbourhood fraction of each land-cover class.

    Computed over a window rather than per pixel because interventions act at
    neighbourhood scale and because the fraction of surrounding canopy, not the
    label of the pixel itself, is what governs its temperature.
    """
    # The class is named "trees" but the intervention catalogue speaks of
    # "tree_frac"; alias rather than rename so both vocabularies stay readable.
    aliases = {"trees": "tree"}

    out: dict[str, np.ndarray] = {}
    for code, name in CLASSES.items():
        if code == 0:
            continue
        binary = (lulc == code).astype("float32")
        out[f"{aliases.get(name, name)}_frac"] = morphology.neighborhood_mean(
            binary, radius_m, grid
        )
    return out


def build_scene_features(
    cfg: Config,
    grid: Grid,
    scene: landsat.Scene,
    static: dict[str, np.ndarray],
    kb_inverse: float = 4.19,
) -> dict[str, np.ndarray]:
    """Compute every feature layer for one Landsat scene."""
    bands = scene.bands
    lulc = static["lulc"]

    # -- physics: emissivity, LST -----------------------------------------
    ndvi = em.ndvi(bands["nir08"], bands["red"])
    emis = em.emissivity_from_ndvi(ndvi, cfg, red=bands["red"])
    lst = rte.retrieve_lst(
        bands["trad"], bands["urad"], bands["drad"], bands["atran"], emis, cfg
    )
    fvc = em.fractional_vegetation_cover(
        ndvi, float(cfg.physics.emissivity.ndvi_soil), float(cfg.physics.emissivity.ndvi_veg)
    )

    # -- spectral ----------------------------------------------------------
    features = spectral.compute_all(bands)
    features["fvc"] = fvc
    features["emissivity"] = emis
    features["lst"] = lst

    # -- morphology --------------------------------------------------------
    features.update(
        morphology.compute_all(static["built_surface"], static["built_height"], grid, cfg)
    )

    # -- geography ---------------------------------------------------------
    features.update(
        geography.compute_all(
            cfg, grid, lulc, static["elevation"], osm_water=static.get("osm_water")
        )
    )

    # -- cover fractions ---------------------------------------------------
    features.update(cover_fractions(lulc, grid, cfg))
    features["built_frac"] = static["built_surface"].astype("float32")

    impervious = static["built_surface"].astype("float32")
    if static.get("osm_roads") is not None:
        impervious = np.clip(impervious + static["osm_roads"], 0.0, 1.0)
    features["impervious_frac"] = impervious
    features["road_frac"] = (
        static["osm_roads"] if static.get("osm_roads") is not None
        else np.zeros(grid.shape, dtype="float32")
    )

    # -- meteorology -------------------------------------------------------
    met = meteo.acquire(cfg, grid, scene.date, scene.datetime_utc, log=lambda *_: None)
    features.update(met)

    # -- energy balance ----------------------------------------------------
    lw_down = eb.longwave_down(met["air_temperature"], met["vapour_pressure"])
    gamma = eb.gamma_from_lulc(lulc, cfg)
    ra = eb.aerodynamic_resistance(
        met["wind_speed"], features["roughness_z0"], features["displacement_height"]
    )
    u_star = eb.friction_velocity(
        met["wind_speed"], features["roughness_z0"], features["displacement_height"]
    )
    rah = ra + eb.excess_resistance(u_star, kb_inverse)

    net_rad = eb.net_radiation(features["albedo"], met["shortwave_down"], lw_down, emis, lst)
    ground = eb.ground_heat_flux(net_rad, gamma)
    ef = eb.infer_evaporative_fraction(lst, met["air_temperature"], rah, net_rad, ground, cfg)

    features.update({
        "longwave_down": lw_down,
        "net_radiation": net_rad,
        "ground_flux": ground,
        "aero_resistance": rah,
        "ef_inferred": ef,
        "gamma": gamma,
    })
    features.update(
        eb.seb_sensitivities(
            lst, features["albedo"], emis, met["shortwave_down"], lw_down, rah, gamma, ef, cfg
        )
    )

    # -- context -----------------------------------------------------------
    features["population"] = static["population"]
    features["lulc_class"] = lulc.astype("float32")
    features["lulc_agreement"] = static["lulc_agreement"].astype("float32")
    features["valid_mask"] = scene.valid.astype("float32")

    return features


def to_dataframe(
    features: dict[str, np.ndarray],
    grid: Grid,
    scene: landsat.Scene,
    cfg: Config,
    max_rows: int | None = 200_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Flatten to a table, drop unusable pixels, and stratify-sample.

    Water is excluded outright: the Bay of Bengal is 30% of the AOI, is
    thermally inert, and hosts no interventions. Leaving it in would let the
    model earn most of its apparent skill separating sea from land — a task of
    no interest here — and would flatter every error metric.

    Sampling is stratified by land-cover class so that minority but decisive
    classes (trees at 3%, wetland at 0.8%) are not swamped by built-up land.
    """
    valid = features["valid_mask"].astype(bool)
    valid &= np.isfinite(features["lst"])
    valid &= features["lulc_class"] != NAME_TO_CODE["water"]
    valid &= features["lulc_class"] > 0
    valid &= ~features["is_sea"].astype(bool)

    idx = np.flatnonzero(valid.ravel())
    if idx.size == 0:
        return pd.DataFrame()

    if max_rows and idx.size > max_rows:
        classes = features["lulc_class"].ravel()[idx]
        rng = np.random.default_rng(seed)
        chosen: list[np.ndarray] = []
        present = np.unique(classes)
        per_class = max(max_rows // max(len(present), 1), 1)
        for code in present:
            pool = idx[classes == code]
            take = min(per_class, pool.size)
            chosen.append(rng.choice(pool, take, replace=False))
        idx = np.concatenate(chosen)
        # Top up with a random draw if small classes left the quota unfilled.
        if idx.size < max_rows:
            remaining = np.setdiff1d(np.flatnonzero(valid.ravel()), idx, assume_unique=False)
            if remaining.size:
                extra = rng.choice(remaining, min(max_rows - idx.size, remaining.size), replace=False)
                idx = np.concatenate([idx, extra])

    data: dict[str, np.ndarray] = {}
    for name, array in features.items():
        if name == "valid_mask":
            continue
        data[name] = np.asarray(array, dtype="float32").ravel()[idx]

    rows, cols = np.unravel_index(idx, grid.shape)
    xx, yy = grid.coords()
    data["row"] = rows.astype("int32")
    data["col"] = cols.astype("int32")
    data["x"] = xx.ravel()[idx].astype("float64")
    data["y"] = yy.ravel()[idx].astype("float64")
    data["date"] = scene.date
    data["scene_id"] = scene.scene_id

    return pd.DataFrame(data)


def build(
    cfg: Config,
    grid: Grid,
    scene_set: str = "primary",
    max_rows_per_scene: int = 200_000,
    force: bool = False,
    log=print,
) -> pd.DataFrame:
    """Build the multi-scene feature matrix and cache it as Parquet."""
    out_path = Path(cfg.path("processed")) / f"features_{scene_set}.parquet"
    if out_path.exists() and not force:
        log(f"[stack] cached: {out_path.name}")
        return pd.read_parquet(out_path)

    static = load_static_layers(cfg, grid)
    items = landsat.select_scenes(cfg, scene_set)
    frames: list[pd.DataFrame] = []

    for n, item in enumerate(items, 1):
        if not landsat.is_cached(cfg, item.id):
            log(f"[stack] {n}/{len(items)} downloading {item.properties['datetime'][:10]}")
            scene = landsat.load_scene(item, grid, cfg)
            landsat.save_scene(cfg, scene, grid)
        else:
            scene = landsat.load_cached_scene(cfg, item.id, grid)

        features = build_scene_features(cfg, grid, scene, static)
        frame = to_dataframe(features, grid, scene, cfg, max_rows=max_rows_per_scene,
                             seed=int(cfg.model.seed) + n)
        frames.append(frame)
        log(f"[stack] {n}/{len(items)} {scene.date}: {len(frame):,} rows, {frame.shape[1]} cols")

    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(out_path, index=False)
    size_mb = out_path.stat().st_size / 1e6
    log(f"[stack] wrote {out_path.name}: {len(combined):,} rows x {combined.shape[1]} cols ({size_mb:.0f} MB)")
    return combined
