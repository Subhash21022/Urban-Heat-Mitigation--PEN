"""Landsat Collection-2 Level-2 acquisition from the Microsoft Planetary Computer.

This is the backbone of the pipeline. The reason Collection-2 Level-2 was chosen
over a ready-made LST product is that it ships the *radiative transfer terms*
alongside the thermal band:

    trad   thermal radiance at sensor      L_TOA
    urad   upwelled path radiance          L_up
    drad   downwelled sky radiance         L_down
    atran  atmospheric transmittance       tau
    emis   ASTER-GED derived emissivity    epsilon

That makes it possible to derive land surface temperature from first principles
in ``physics/rte.py`` rather than accept a black-box band, and to validate the
result against the shipped ``lwir11`` (ST_B10) as a built-in correctness check.

Chennai's AOI falls entirely inside WRS-2 path 142 / row 051, so no cross-scene
mosaicking is required — verified against the catalogue, not assumed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Sequence

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from ..config import Config
from ..grid import Grid, reproject_to_grid, write_raster

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

#: Surface reflectance bands and their common names.
SR_BANDS = ("blue", "green", "red", "nir08", "swir16", "swir22")

#: The thermal chain — the reason this collection was chosen.
THERMAL_BANDS = ("lwir11", "trad", "urad", "drad", "atran", "emis")

#: Everything the pipeline reads by default.
DEFAULT_BANDS = SR_BANDS + THERMAL_BANDS + ("qa_pixel",)

#: Which scaling rule from ``config.landsat.scaling`` applies to each asset.
_SCALE_KIND = {
    **{b: "surface_reflectance" for b in SR_BANDS},
    "lwir11": "surface_temperature",
    "emis": "emissivity",
    "atran": "atran",
    "trad": "radiance",
    "urad": "radiance",
    "drad": "radiance",
}

# GDAL settings for reading remote COGs efficiently. Without these, GDAL issues
# a directory listing per asset and re-reads headers constantly, which turns a
# windowed read into a multi-minute operation.
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "268435456",
}


@dataclass
class Scene:
    """One Landsat acquisition, aligned to the analysis grid."""

    scene_id: str
    date: str
    platform: str
    cloud_cover: float
    datetime_utc: str
    bands: dict[str, np.ndarray]

    @property
    def valid(self) -> np.ndarray:
        """Pixels that are neither fill nor cloud-contaminated."""
        return self.bands.get("valid_mask", np.ones(self._shape, dtype=bool))

    @property
    def _shape(self) -> tuple[int, int]:
        return next(iter(self.bands.values())).shape

    def __repr__(self) -> str:  # pragma: no cover - display only
        clear = float(np.nanmean(self.valid)) * 100 if "valid_mask" in self.bands else float("nan")
        return (
            f"Scene({self.date} {self.platform} cloud={self.cloud_cover:.1f}% "
            f"usable={clear:.1f}% bands={len(self.bands)})"
        )


# ---------------------------------------------------------------------------
# Catalogue search
# ---------------------------------------------------------------------------
def open_catalog() -> pystac_client.Client:
    """Open the Planetary Computer STAC catalogue with automatic asset signing."""
    return pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)


def search_scenes(
    cfg: Config,
    date_range: tuple[str, str] | None = None,
    months: Sequence[int] | None = None,
    max_cloud: float | None = None,
) -> list:
    """Search the catalogue for usable Landsat scenes over the AOI.

    ``months`` filters to a season *after* the catalogue query, because STAC
    cannot express "May in any year". For Chennai this matters: the hot season
    is defined as pooled Feb-Jun across several years, since May-June alone
    yields only ~10 usable scenes in five years.
    """
    lc = cfg.landsat
    start, end = date_range or tuple(lc.date_range)
    cloud = lc.max_cloud_cover if max_cloud is None else max_cloud

    catalog = open_catalog()
    search = catalog.search(
        collections=[lc.collection],
        bbox=list(cfg.bbox),
        datetime=f"{start}/{end}",
        query={
            "eo:cloud_cover": {"lt": cloud},
            "platform": {"in": list(lc.platforms)},
        },
    )
    items = list(search.items())

    if months:
        wanted = set(months)
        items = [i for i in items if datetime.fromisoformat(
            i.properties["datetime"].replace("Z", "+00:00")).month in wanted]

    items.sort(key=lambda i: i.properties["datetime"])
    return items


def select_scenes(cfg: Config, scene_set: str = "primary") -> list:
    """Resolve a named scene set to STAC items.

    ``primary``     the curated near-cloudless hot-season dates from config
    ``hot_season``  every scene in the configured hot-season months
    ``all``         everything within the configured date range and cloud limit
    """
    lc = cfg.landsat
    if scene_set == "primary":
        wanted = set(lc.primary_scenes)
        items = search_scenes(cfg)
        chosen = [i for i in items if i.properties["datetime"][:10] in wanted]
        missing = wanted - {i.properties["datetime"][:10] for i in chosen}
        if missing:
            raise RuntimeError(
                f"configured primary scenes not found in catalogue: {sorted(missing)}"
            )
        return chosen
    if scene_set == "hot_season":
        return search_scenes(cfg, months=lc.hot_season_months)
    if scene_set == "all":
        return search_scenes(cfg)
    raise ValueError(f"unknown scene set {scene_set!r}; expected primary|hot_season|all")


# ---------------------------------------------------------------------------
# Windowed reads
# ---------------------------------------------------------------------------
def _read_window(href: str, grid: Grid) -> tuple[np.ndarray, object, CRS, float | None] | None:
    """Read only the part of a remote COG that overlaps the analysis grid.

    A full Landsat band is ~7600x7700 px; the Chennai AOI is a small corner of
    it. Reading the window rather than the scene is the difference between a
    few MB and a few hundred MB per band.
    """
    with rasterio.open(href) as src:
        bounds_src = transform_bounds(grid.crs, src.crs, *grid.bounds, densify_pts=21)
        window = from_bounds(*bounds_src, transform=src.transform)
        window = window.round_offsets().round_lengths()

        # Pad by a pixel so bilinear resampling at the edge has neighbours.
        window = Window(window.col_off - 1, window.row_off - 1,
                        window.width + 2, window.height + 2)
        full = Window(0, 0, src.width, src.height)
        try:
            window = window.intersection(full)
        except rasterio.errors.WindowError:
            return None
        if window.width <= 0 or window.height <= 0:
            return None

        data = src.read(1, window=window)
        return data, src.window_transform(window), src.crs, src.nodata


def _apply_scaling(band: str, raw: np.ndarray, cfg: Config) -> np.ndarray:
    """Convert integer DNs to physical units using the Collection-2 scale factors."""
    kind = _SCALE_KIND.get(band)
    if kind is None:
        return raw.astype("float32")

    rule = cfg.landsat.scaling[kind]
    out = raw.astype("float32")
    # DN 0 is fill in every scaled Collection-2 product.
    out[raw == 0] = np.nan
    return out * float(rule["scale"]) + float(rule["offset"])


def cloud_mask(qa_pixel: np.ndarray) -> np.ndarray:
    """Build a validity mask from the Collection-2 ``QA_PIXEL`` bitmask.

    Bits rejected: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow.
    Dilated cloud and shadow matter disproportionately for thermal work — a
    shadow edge produces a cold anomaly that looks exactly like a cooling
    intervention, which is precisely the artefact this project must not chase.
    """
    qa = qa_pixel.astype("uint16")
    reject = (
        (qa & (1 << 0))       # fill
        | (qa & (1 << 1))     # dilated cloud
        | (qa & (1 << 2))     # cirrus
        | (qa & (1 << 3))     # cloud
        | (qa & (1 << 4))     # cloud shadow
    )
    return reject == 0


def load_scene(
    item,
    grid: Grid,
    cfg: Config,
    bands: Iterable[str] = DEFAULT_BANDS,
    apply_mask: bool = True,
) -> Scene:
    """Read one scene's bands onto the analysis grid, scaled and cloud-masked."""
    signed = pc.sign(item)
    out: dict[str, np.ndarray] = {}

    with rasterio.Env(**GDAL_ENV):
        for band in bands:
            if band not in signed.assets:
                continue
            result = _read_window(signed.assets[band].href, grid)
            if result is None:
                continue
            raw, transform, src_crs, nodata = result

            if band == "qa_pixel":
                # Categorical bitmask — nearest neighbour only; interpolating
                # bit flags would be meaningless.
                aligned = reproject_to_grid(
                    raw, transform, src_crs, grid, resampling="nearest", src_nodata=nodata
                )
                out["qa_pixel"] = aligned
                continue

            scaled = _apply_scaling(band, raw, cfg)
            out[band] = reproject_to_grid(
                scaled, transform, src_crs, grid, resampling="bilinear"
            )

    if "qa_pixel" in out:
        valid = cloud_mask(out["qa_pixel"])
        out["valid_mask"] = valid
        if apply_mask:
            for band in list(out):
                if band in ("qa_pixel", "valid_mask"):
                    continue
                out[band] = np.where(valid, out[band], np.nan).astype("float32")

    props = item.properties
    return Scene(
        scene_id=item.id,
        date=props["datetime"][:10],
        platform=props.get("platform", "unknown"),
        cloud_cover=float(props.get("eo:cloud_cover", np.nan)),
        datetime_utc=props["datetime"],
        bands=out,
    )


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
def scene_dir(cfg: Config, scene_id: str):
    return cfg.path("raw", "landsat", scene_id)


def is_cached(cfg: Config, scene_id: str, bands: Iterable[str] = DEFAULT_BANDS) -> bool:
    d = scene_dir(cfg, scene_id)
    return all((d / f"{b}.tif").exists() for b in bands if b != "qa_pixel") and (
        d / "qa_pixel.tif"
    ).exists()


def save_scene(cfg: Config, scene: Scene, grid: Grid) -> None:
    """Persist an aligned scene as per-band GeoTIFFs.

    One file per band rather than a single stack: the layers stay inspectable in
    QGIS, which is worth a great deal when a thermal result looks wrong and the
    question is whether the physics or the alignment is at fault.
    """
    d = scene_dir(cfg, scene.scene_id)
    for band, array in scene.bands.items():
        dtype = "uint8" if band == "valid_mask" else ("uint16" if band == "qa_pixel" else "float32")
        nodata = 0 if band in ("valid_mask", "qa_pixel") else np.nan
        write_raster(d / f"{band}.tif", array, grid, dtype=dtype, nodata=nodata)

    (d / "meta.txt").write_text(
        "\n".join([
            f"scene_id={scene.scene_id}",
            f"date={scene.date}",
            f"platform={scene.platform}",
            f"cloud_cover={scene.cloud_cover}",
            f"datetime_utc={scene.datetime_utc}",
        ]),
        encoding="utf-8",
    )


def load_cached_scene(cfg: Config, scene_id: str, grid: Grid) -> Scene:
    """Reload a previously saved scene from disk."""
    d = scene_dir(cfg, scene_id)
    meta = dict(
        line.split("=", 1)
        for line in (d / "meta.txt").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    bands: dict[str, np.ndarray] = {}
    for path in sorted(d.glob("*.tif")):
        with rasterio.open(path) as src:
            arr = src.read(1)
        bands[path.stem] = arr.astype(bool) if path.stem == "valid_mask" else arr

    return Scene(
        scene_id=meta.get("scene_id", scene_id),
        date=meta.get("date", ""),
        platform=meta.get("platform", ""),
        cloud_cover=float(meta.get("cloud_cover", "nan")),
        datetime_utc=meta.get("datetime_utc", ""),
        bands=bands,
    )


def acquire(
    cfg: Config,
    grid: Grid,
    scene_set: str = "primary",
    force: bool = False,
    log=print,
) -> list[Scene]:
    """Download and cache a scene set. Safe to re-run: cached scenes are skipped."""
    items = select_scenes(cfg, scene_set)
    log(f"[landsat] {len(items)} scene(s) in set {scene_set!r}")

    scenes: list[Scene] = []
    for n, item in enumerate(items, 1):
        date = item.properties["datetime"][:10]
        if not force and is_cached(cfg, item.id):
            log(f"[landsat] {n}/{len(items)} {date} cached, skipping")
            scenes.append(load_cached_scene(cfg, item.id, grid))
            continue

        log(f"[landsat] {n}/{len(items)} {date} downloading {item.id}")
        scene = load_scene(item, grid, cfg)
        save_scene(cfg, scene, grid)
        usable = float(np.mean(scene.valid)) * 100
        log(f"[landsat] {n}/{len(items)} {date} done — {usable:.1f}% usable pixels")
        scenes.append(scene)

    return scenes
