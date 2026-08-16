"""Geographic context features — coast, water, terrain, centrality.

Distance to coast is the most important feature in this file, and it exists
because Chennai is a coastal city. The sea breeze sets in through the late
morning and pushes a cool front progressively inland, so surface temperature
carries a strong east-west gradient that has nothing to do with land cover or
urban form.

Without an explicit coastal-distance term the model would attribute that
gradient to whatever happens to co-vary with it — and in Chennai the coastal
strip is also the oldest, densest urban fabric. The model would conclude that
dense development *cools* the city. Making distance to coast a first-class
feature is what keeps the driver attribution honest, and it is why the
attribution in ``models/`` is additionally reported stratified by coastal band.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, label, sobel

from ..config import Config
from ..grid import Grid


def sea_mask(water: np.ndarray, grid: Grid) -> np.ndarray:
    """Identify the Bay of Bengal, as distinct from inland tanks and rivers.

    Taking every water pixel as "coast" would make Chennai's many inland eris
    and the Buckingham Canal read as sea, collapsing the coastal gradient. The
    sea is instead the largest connected water body touching the eastern edge
    of the AOI.
    """
    binary = np.asarray(water, dtype=bool)
    if not binary.any():
        return np.zeros(grid.shape, dtype=bool)

    labels, count = label(binary)
    if count == 0:
        return np.zeros(grid.shape, dtype=bool)

    east_edge = labels[:, -1]
    touching = {int(v) for v in np.unique(east_edge) if v > 0}
    if not touching:
        # No water on the east edge — fall back to the largest body overall.
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        return labels == int(sizes.argmax())

    sizes = np.bincount(labels.ravel())
    biggest = max(touching, key=lambda v: sizes[v])
    return labels == biggest


def distance_to(mask: np.ndarray, grid: Grid) -> np.ndarray:
    """Euclidean distance in metres from every pixel to the nearest True cell."""
    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return np.full(grid.shape, np.nan, dtype="float32")
    return distance_transform_edt(~binary, sampling=grid.resolution).astype("float32")


def slope_degrees(elevation: np.ndarray, grid: Grid) -> np.ndarray:
    """Terrain slope. Near-zero across most of Chennai, but it separates the
    slightly elevated western fringe from the coastal plain."""
    dem = np.nan_to_num(np.asarray(elevation, dtype="float32"), nan=0.0)
    dz_dx = sobel(dem, axis=1) / (8.0 * grid.resolution)
    dz_dy = sobel(dem, axis=0) / (8.0 * grid.resolution)
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype("float32")


def distance_to_center(cfg: Config, grid: Grid) -> np.ndarray:
    """Distance from the historic city centre, in metres."""
    from pyproj import Transformer

    lon, lat = cfg.city.center_wgs84
    cx, cy = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True).transform(lon, lat)
    gx, gy = grid.coords()
    return np.hypot(gx - cx, gy - cy).astype("float32")


def compute_all(
    cfg: Config,
    grid: Grid,
    lulc: np.ndarray,
    elevation: np.ndarray,
    osm_water: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """All geographic context features."""
    from ..acquire.lulc import NAME_TO_CODE

    water = lulc == NAME_TO_CODE["water"]
    if osm_water is not None:
        water = water | (np.asarray(osm_water, dtype="float32") > 0.5)

    sea = sea_mask(water, grid)
    inland_water = water & ~sea

    out = {
        "distance_to_coast": distance_to(sea, grid),
        "distance_to_water": distance_to(inland_water, grid),
        "distance_to_center": distance_to_center(cfg, grid),
        "elevation": np.asarray(elevation, dtype="float32"),
        "slope": slope_degrees(elevation, grid),
        "is_sea": sea.astype("float32"),
    }

    # Log-distance to water: cooling from a water body decays sharply with
    # distance rather than linearly, so the log form is the one a linear
    # baseline can actually use.
    with np.errstate(divide="ignore", invalid="ignore"):
        out["log_distance_to_coast"] = np.log1p(out["distance_to_coast"]).astype("float32")
        out["log_distance_to_water"] = np.log1p(out["distance_to_water"]).astype("float32")

    return out
