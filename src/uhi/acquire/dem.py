"""Terrain acquisition — Copernicus DEM GLO-30.

Chennai is nearly flat (most of the AOI sits below 30 m), so elevation is a weak
direct driver of surface temperature here. It earns its place for two other
reasons: the SUHI rural reference matches on elevation to avoid comparing the
city against terrain that differs for non-urban reasons, and the sea-surface
mask used for the distance-to-coast field is anchored on it.

The AOI straddles the N12E080 and N13E080 one-degree tiles, so the tiles are
mosaicked before use.
"""

from __future__ import annotations

import numpy as np
import rasterio

from ..config import Config
from ..grid import Grid, write_raster
from . import _stac


def fetch_elevation(cfg: Config, grid: Grid) -> np.ndarray:
    """Copernicus GLO-30 elevation in metres, on the analysis grid."""
    items = _stac.search(cfg, cfg.dem.collection)
    if not items:
        raise RuntimeError(f"no {cfg.dem.collection} items over the AOI")
    dem = _stac.mosaic_to_grid(items, "data", grid, resampling="bilinear")

    # GLO-30 encodes ocean as exactly 0.0. Keep it — it is what defines the
    # coastline — but clip the small negative artefacts that bilinear
    # resampling produces at the shore.
    dem = np.where(dem < -20, np.nan, dem)
    return dem.astype("float32")


def acquire(cfg: Config, grid: Grid, force: bool = False, log=print) -> np.ndarray:
    """Download and cache the DEM."""
    path = cfg.path("raw", "dem") / "elevation.tif"
    if path.exists() and not force:
        with rasterio.open(path) as src:
            log("[dem] cached")
            return src.read(1)

    log("[dem] downloading Copernicus GLO-30")
    dem = fetch_elevation(cfg, grid)
    write_raster(path, dem, grid)
    finite = np.isfinite(dem)
    log(
        f"[dem] elevation {np.nanmin(dem):.1f}-{np.nanmax(dem):.1f} m, "
        f"median {np.nanmedian(dem):.1f} m, {finite.mean()*100:.1f}% valid"
    )
    return dem
