"""Sentinel-3 SLSTR land surface temperature — the night-time observation.

Landsat crosses Chennai at about 10:28 local time. That is a real limitation of
any Landsat-only heat study, because the canonical urban heat island is a
*nocturnal* phenomenon: the city stores radiation in concrete and asphalt during
the day and releases it after sunset, when rural surroundings have already
cooled. A daytime-only analysis measures surface heating, not the heat island
most literature describes, and would mis-rank interventions — high-albedo
surfaces work only while the sun is up, whereas thermal mass and
evapotranspiration keep acting at night.

Sentinel-3 SLSTR gives both, free and without authentication:

    descending  ~10:00 local  daytime, comparable to Landsat
    ascending   ~22:30 local  night-time, the classic UHI signal

The cost is resolution — 1 km against Landsat's 30 m — so this is used for
city-scale diurnal characterisation and for validating that the recommended
interventions do not merely shift heat into the night, not for pixel-level
targeting.

The product is distributed on an irregular satellite swath, so it is regridded
by nearest neighbour rather than warped: interpolating 1 km observations onto a
30 m grid would invent detail that was never measured.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import planetary_computer as pc
import requests

from ..config import Config
from ..grid import Grid, write_raster

COLLECTION = "sentinel-3-slstr-lst-l2-netcdf"

#: Swath pixels further than this from a grid cell are not used. Slightly over
#: one SLSTR pixel diagonal, so gaps stay gaps instead of being filled by a
#: distant neighbour.
MAX_NEIGHBOUR_DIST_M = 1200.0


@dataclass
class Granule:
    item_id: str
    datetime_utc: str
    phase: str          # "day" | "night"
    local_solar_hour: float
    lst: np.ndarray     # kelvin, on the analysis grid


def local_solar_hour(dt_utc: str, longitude: float) -> float:
    """Approximate local solar time, which is what actually determines phase.

    Orbit direction is a proxy for day/night but not a reliable one at all
    latitudes; solar hour is unambiguous.
    """
    dt = datetime.fromisoformat(dt_utc.replace("Z", "+00:00"))
    utc_hour = dt.hour + dt.minute / 60 + dt.second / 3600
    return (utc_hour + longitude / 15.0) % 24.0


def classify_phase(hour: float) -> str:
    """Day if the sun is up (06:00-18:00 solar), night otherwise."""
    return "day" if 6.0 <= hour < 18.0 else "night"


def search_granules(cfg: Config, date_range: tuple[str, str], phase: str | None = None) -> list:
    """Find SLSTR LST granules over the AOI, optionally filtered to day or night."""
    from .landsat import open_catalog

    catalog = open_catalog()
    items = list(
        catalog.search(
            collections=[COLLECTION],
            bbox=list(cfg.bbox),
            datetime=f"{date_range[0]}/{date_range[1]}",
        ).items()
    )
    lon = float(cfg.city.center_wgs84[0])
    if phase:
        items = [
            i for i in items
            if classify_phase(local_solar_hour(i.properties["datetime"], lon)) == phase
        ]
    items.sort(key=lambda i: i.properties["datetime"])
    return items


def _fetch(href: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    response = requests.get(href, timeout=600)
    response.raise_for_status()
    dest.write_bytes(response.content)
    return dest


def load_granule(item, grid: Grid, cfg: Config, cache_dir: Path | None = None) -> Granule | None:
    """Download one granule and regrid its LST onto the analysis grid."""
    import netCDF4 as nc
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    signed = pc.sign(item)
    tmp = Path(cache_dir or tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)

    try:
        lst_path = _fetch(signed.assets["lst-in"].href, tmp / f"{item.id}_lst.nc")
        geo_path = _fetch(signed.assets["slstr-geodetic-in"].href, tmp / f"{item.id}_geo.nc")
    except Exception:                                   # noqa: BLE001
        return None

    with nc.Dataset(lst_path) as ds:
        lst = np.ma.filled(ds.variables["LST"][:].astype("float32"), np.nan)
        exception = np.ma.filled(ds.variables["exception"][:].astype("int16"), 0)
    with nc.Dataset(geo_path) as ds:
        lat = np.ma.filled(ds.variables["latitude_in"][:].astype("float64"), np.nan)
        lon = np.ma.filled(ds.variables["longitude_in"][:].astype("float64"), np.nan)

    # Any non-zero exception flag marks cloud, missing input or a failed
    # retrieval. Thermal work cannot tolerate these: an undetected cloud reads
    # as a strong cool anomaly, exactly the signature of a successful
    # intervention.
    lst = np.where(exception == 0, lst, np.nan)

    west, south, east, north = cfg.bbox
    margin = 0.15
    inside = (
        (lon >= west - margin) & (lon <= east + margin)
        & (lat >= south - margin) & (lat <= north + margin)
        & np.isfinite(lst)
    )
    if inside.sum() < 50:
        return None

    transformer = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    px, py = transformer.transform(lon[inside], lat[inside])
    values = lst[inside]

    tree = cKDTree(np.column_stack([px, py]))
    gx, gy = grid.coords()
    dist, idx = tree.query(np.column_stack([gx.ravel(), gy.ravel()]), k=1)

    out = np.where(dist <= MAX_NEIGHBOUR_DIST_M, values[idx], np.nan)
    out = out.reshape(grid.shape).astype("float32")
    out[(out < 223.15) | (out > 363.15)] = np.nan

    hour = local_solar_hour(item.properties["datetime"], float(cfg.city.center_wgs84[0]))
    return Granule(
        item_id=item.id,
        datetime_utc=item.properties["datetime"],
        phase=classify_phase(hour),
        local_solar_hour=hour,
        lst=out,
    )


def composite(
    cfg: Config,
    grid: Grid,
    phase: str,
    date_range: tuple[str, str],
    max_granules: int = 20,
    log=print,
) -> tuple[np.ndarray, int]:
    """Median-composite several granules of one phase.

    A median across granules suppresses residual undetected cloud, which is the
    dominant error in single-scene thermal imagery.
    """
    items = search_granules(cfg, date_range, phase=phase)[:max_granules]
    log(f"[s3] {phase}: {len(items)} granule(s) in {date_range[0]}..{date_range[1]}")

    cache = Path(cfg.path("raw", "sentinel3"))
    stack: list[np.ndarray] = []
    for n, item in enumerate(items, 1):
        granule = load_granule(item, grid, cfg, cache_dir=cache)
        if granule is None:
            continue
        coverage = float(np.isfinite(granule.lst).mean()) * 100
        if coverage < 20:
            log(f"[s3] {phase} {n}/{len(items)} skipped ({coverage:.0f}% coverage)")
            continue
        stack.append(granule.lst)
        log(
            f"[s3] {phase} {n}/{len(items)} {granule.datetime_utc[:16]} "
            f"solar {granule.local_solar_hour:04.1f}h, {coverage:.0f}% coverage"
        )

    if not stack:
        return np.full(grid.shape, np.nan, dtype="float32"), 0

    with np.errstate(all="ignore"):
        merged = np.nanmedian(np.stack(stack), axis=0).astype("float32")
    return merged, len(stack)


def acquire(
    cfg: Config,
    grid: Grid,
    date_range: tuple[str, str] | None = None,
    force: bool = False,
    log=print,
) -> dict[str, np.ndarray]:
    """Build day and night LST composites for the hot season."""
    import rasterio

    out_dir = cfg.path("raw", "sentinel3")
    window = date_range or ("2024-03-01", "2024-06-30")
    layers: dict[str, np.ndarray] = {}

    for phase in ("day", "night"):
        path = out_dir / f"lst_{phase}.tif"
        if path.exists() and not force:
            with rasterio.open(path) as src:
                layers[phase] = src.read(1)
            log(f"[s3] {phase} composite cached")
            continue

        merged, n = composite(cfg, grid, phase, window, log=log)
        if n:
            write_raster(path, merged, grid)
            log(
                f"[s3] {phase} composite from {n} granules: "
                f"median {np.nanmedian(merged) - 273.15:.1f} C, "
                f"{np.isfinite(merged).mean()*100:.0f}% coverage"
            )
        layers[phase] = merged

    return layers
