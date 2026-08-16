"""Shared helpers for pulling tiled STAC collections onto the analysis grid.

LULC and DEM products are distributed as tiles that rarely align with a city
boundary — Chennai's AOI straddles two 1-degree Copernicus DEM tiles and sits at
the corner of a Sentinel-2 MGRS tile. These helpers fetch the covering set and
mosaic it onto the grid in one step.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import planetary_computer as pc
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from ..config import Config
from ..grid import Grid, reproject_to_grid

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "VSI_CACHE": "TRUE",
}


def read_asset_to_grid(
    href: str, grid: Grid, resampling: str = "bilinear"
) -> np.ndarray | None:
    """Windowed read of one remote asset, reprojected onto the analysis grid."""
    with rasterio.open(href) as src:
        bounds_src = transform_bounds(grid.crs, src.crs, *grid.bounds, densify_pts=21)
        window = from_bounds(*bounds_src, transform=src.transform)
        window = window.round_offsets().round_lengths()
        window = Window(window.col_off - 1, window.row_off - 1,
                        window.width + 2, window.height + 2)
        try:
            window = window.intersection(Window(0, 0, src.width, src.height))
        except rasterio.errors.WindowError:
            return None
        if window.width <= 0 or window.height <= 0:
            return None

        data = src.read(1, window=window)
        return reproject_to_grid(
            data, src.window_transform(window), src.crs, grid,
            resampling=resampling, src_nodata=src.nodata,
        )


def mosaic_to_grid(
    items: Iterable,
    asset: str,
    grid: Grid,
    resampling: str = "bilinear",
    categorical: bool = False,
) -> np.ndarray:
    """Mosaic a set of STAC items' assets onto the grid, first valid value wins.

    Tiles overlap slightly at their seams; taking the first finite value is
    sufficient because overlapping tiles of the same product agree there.
    """
    out: np.ndarray | None = None
    with rasterio.Env(**GDAL_ENV):
        for item in items:
            signed = pc.sign(item)
            if asset not in signed.assets:
                continue
            tile = read_asset_to_grid(signed.assets[asset].href, grid, resampling=resampling)
            if tile is None:
                continue

            if out is None:
                out = tile
                continue

            if categorical:
                gap = (out == 0)
            else:
                gap = ~np.isfinite(out)
            out = np.where(gap, tile, out)

    if out is None:
        fill = 0 if categorical else np.nan
        dtype = "uint8" if categorical else "float32"
        return np.full(grid.shape, fill, dtype=dtype)
    return out


def search(cfg: Config, collection: str, **kwargs) -> list:
    """Search a Planetary Computer collection over the AOI."""
    from .landsat import open_catalog

    catalog = open_catalog()
    result = catalog.search(collections=[collection], bbox=list(cfg.bbox), **kwargs)
    return list(result.items())
