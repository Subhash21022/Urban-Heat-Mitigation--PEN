"""The analysis grid.

Every raster in this project — Landsat thermal, Sentinel-2 NDVI, 10 m LULC,
30 m DEM, rasterised OSM footprints — is resampled onto one common grid defined
here. Doing that once, explicitly, avoids the classic geospatial failure where
layers are silently misaligned by a fraction of a pixel and the model quietly
learns the offset instead of the physics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin
from rasterio.warp import calculate_default_transform, reproject, transform_bounds

from .config import Config

RESAMPLING = {
    "nearest": Resampling.nearest,
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
    "average": Resampling.average,
    "mode": Resampling.mode,
    "max": Resampling.max,
    "min": Resampling.min,
}


@dataclass(frozen=True)
class Grid:
    """A fixed raster grid: CRS, affine transform, and pixel dimensions."""

    crs: CRS
    transform: Affine
    width: int
    height: int

    # -- construction ------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: Config, bbox: tuple[float, float, float, float] | None = None) -> "Grid":
        """Build the analysis grid from a WGS84 bbox and a target CRS/resolution.

        Bounds are snapped outward to whole multiples of the resolution so the
        grid origin is stable: re-running with a slightly different bbox will
        not shift every pixel by a sub-pixel amount.
        """
        crs = CRS.from_string(cfg.crs)
        res = cfg.resolution
        west, south, east, north = bbox if bbox is not None else cfg.bbox

        left, bottom, right, top = transform_bounds(
            CRS.from_epsg(4326), crs, west, south, east, north, densify_pts=21
        )

        left = np.floor(left / res) * res
        bottom = np.floor(bottom / res) * res
        right = np.ceil(right / res) * res
        top = np.ceil(top / res) * res

        width = int(round((right - left) / res))
        height = int(round((top - bottom) / res))
        return cls(crs=crs, transform=from_origin(left, top, res, res), width=width, height=height)

    # -- geometry ----------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def resolution(self) -> float:
        return float(abs(self.transform.a))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(left, bottom, right, top)`` in the grid CRS."""
        left, top = self.transform.c, self.transform.f
        right = left + self.width * self.resolution
        bottom = top - self.height * self.resolution
        return left, bottom, right, top

    @property
    def bounds_wgs84(self) -> tuple[float, float, float, float]:
        return transform_bounds(self.crs, CRS.from_epsg(4326), *self.bounds)

    def profile(self, dtype: str = "float32", count: int = 1, nodata=np.nan) -> dict:
        """A rasterio profile for writing a COG on this grid."""
        return {
            "driver": "GTiff",
            "dtype": dtype,
            "count": count,
            "width": self.width,
            "height": self.height,
            "crs": self.crs,
            "transform": self.transform,
            "nodata": nodata,
            "compress": "deflate",
            "predictor": 2 if dtype.startswith("float") else 1,
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }

    def coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Pixel-centre easting/northing arrays, each of shape ``(height, width)``."""
        res = self.resolution
        left, _, _, top = self.bounds
        xs = left + (np.arange(self.width) + 0.5) * res
        ys = top - (np.arange(self.height) + 0.5) * res
        return np.meshgrid(xs, ys)

    def lonlat(self) -> tuple[np.ndarray, np.ndarray]:
        """Pixel-centre longitude/latitude arrays.

        Needed by the solar-geometry and comfort calculations, which work in
        geographic coordinates regardless of the projected analysis grid.
        """
        from pyproj import Transformer

        xx, yy = self.coords()
        tf = Transformer.from_crs(self.crs, CRS.from_epsg(4326), always_xy=True)
        lon, lat = tf.transform(xx, yy)
        return np.asarray(lon), np.asarray(lat)

    def __repr__(self) -> str:  # pragma: no cover - display only
        w, s, e, n = self.bounds_wgs84
        return (
            f"Grid({self.width}x{self.height} @ {self.resolution:g} m, {self.crs.to_string()}, "
            f"wgs84=({w:.3f},{s:.3f},{e:.3f},{n:.3f}))"
        )


# ---------------------------------------------------------------------------
# Alignment helpers
# ---------------------------------------------------------------------------
def reproject_to_grid(
    source: np.ndarray,
    src_transform: Affine,
    src_crs: CRS | str,
    grid: Grid,
    resampling: str = "bilinear",
    src_nodata=None,
    dst_nodata=np.nan,
) -> np.ndarray:
    """Warp an array onto the analysis grid."""
    src = np.asarray(source)
    if src.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {src.shape}")

    # Integer inputs cannot hold NaN; carry categorical data as-is and let the
    # caller mask, rather than silently promoting classes to float.
    out_dtype = "float32" if np.issubdtype(src.dtype, np.floating) else src.dtype
    fill = dst_nodata if np.issubdtype(np.dtype(out_dtype), np.floating) else 0
    destination = np.full(grid.shape, fill, dtype=out_dtype)

    reproject(
        source=src,
        destination=destination,
        src_transform=src_transform,
        src_crs=CRS.from_user_input(src_crs),
        src_nodata=src_nodata,
        dst_transform=grid.transform,
        dst_crs=grid.crs,
        dst_nodata=fill,
        resampling=RESAMPLING[resampling],
    )
    return destination


def rasterize_to_grid(
    shapes: Iterable,
    grid: Grid,
    fill: float = 0.0,
    all_touched: bool = False,
    dtype: str = "float32",
) -> np.ndarray:
    """Burn ``(geometry, value)`` pairs onto the analysis grid.

    Used for OSM buildings, roads and water. ``all_touched=True`` matters for
    linear features: at 30 m a road narrower than a pixel would otherwise
    vanish entirely.
    """
    pairs = [(geom, val) for geom, val in shapes if geom is not None]
    if not pairs:
        return np.full(grid.shape, fill, dtype=dtype)
    return rasterize(
        pairs,
        out_shape=grid.shape,
        transform=grid.transform,
        fill=fill,
        all_touched=all_touched,
        dtype=dtype,
    )


def read_aligned(path, grid: Grid, band: int = 1, resampling: str = "bilinear") -> np.ndarray:
    """Read a raster file directly onto the analysis grid.

    Reads only the overlapping window, so pointing this at a full Landsat scene
    or a global LULC tile does not pull the whole thing into memory.
    """
    with rasterio.open(path) as src:
        data = src.read(band)
        return reproject_to_grid(
            data,
            src.transform,
            src.crs,
            grid,
            resampling=resampling,
            src_nodata=src.nodata,
        )


def write_raster(path, array: np.ndarray, grid: Grid, dtype: str | None = None, nodata=np.nan) -> None:
    """Write a single-band raster on the analysis grid."""
    arr = np.asarray(array)
    dt = dtype or ("float32" if np.issubdtype(arr.dtype, np.floating) else str(arr.dtype))
    profile = grid.profile(dtype=dt, count=1, nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(dt), 1)
