"""Land use / land cover acquisition and harmonisation.

Two independent 10 m products are pulled: Impact Observatory's annual LULC and
ESA WorldCover. They use different class schemes and different training data, so
they are harmonised onto a common scheme here and their *disagreement* is kept
as an explicit layer.

That disagreement layer is not a nuisance. Classifier confusion is not random —
it concentrates on exactly the mixed, transitional surfaces that dominate
peri-urban Chennai, and those are where a cooling intervention is most likely to
be proposed and most likely to be mis-specified. Carrying the uncertainty
forward is more honest than picking one product and calling it truth.
"""

from __future__ import annotations

import numpy as np
import rasterio

from ..config import Config
from ..grid import Grid, write_raster
from . import _stac

#: Harmonised class scheme used throughout the pipeline.
CLASSES = {
    0: "nodata",
    1: "water",
    2: "trees",
    3: "grass",       # rangeland / shrubland / grassland
    4: "crops",
    5: "built",
    6: "bare",
    7: "wetland",     # flooded vegetation, herbaceous wetland, mangrove
}
NAME_TO_CODE = {v: k for k, v in CLASSES.items()}

#: Impact Observatory io-lulc-annual-v02 -> harmonised.
IO_MAP = {
    0: 0,   # no data
    1: 1,   # water
    2: 2,   # trees
    4: 7,   # flooded vegetation
    5: 4,   # crops
    7: 5,   # built area
    8: 6,   # bare ground
    9: 0,   # snow/ice — absent in Chennai
    10: 0,  # clouds
    11: 3,  # rangeland
}

#: ESA WorldCover v200 -> harmonised.
WORLDCOVER_MAP = {
    0: 0,
    10: 2,   # tree cover
    20: 3,   # shrubland
    30: 3,   # grassland
    40: 4,   # cropland
    50: 5,   # built-up
    60: 6,   # bare / sparse vegetation
    70: 0,   # snow and ice
    80: 1,   # permanent water
    90: 7,   # herbaceous wetland
    95: 7,   # mangroves
    100: 3,  # moss and lichen
}


def _remap(array: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """Apply an integer class remap via lookup table."""
    src = np.asarray(array)
    lut = np.zeros(int(max(mapping)) + 1, dtype="uint8")
    for old, new in mapping.items():
        lut[old] = new
    clipped = np.clip(src.astype("int32"), 0, len(lut) - 1)
    return lut[clipped].astype("uint8")


def fetch_impact_observatory(cfg: Config, grid: Grid, year: int) -> np.ndarray:
    """Impact Observatory annual LULC, harmonised.

    Items carry a full-year temporal interval, so a datetime query for 2023 also
    matches the 2022 item whose interval ends on 2023-01-01. Filtering on the
    item id is exact where the datetime filter is not — mosaicking two years
    together would quietly blend land cover across a change.
    """
    items = _stac.search(cfg, cfg.lulc.primary, datetime=f"{year}-01-01/{year}-12-31")
    items = [i for i in items if i.id.endswith(f"-{year}")]
    if not items:
        raise RuntimeError(f"no {cfg.lulc.primary} items for {year} over the AOI")
    raw = _stac.mosaic_to_grid(items, "data", grid, resampling="nearest", categorical=True)
    return _remap(raw, IO_MAP)


def fetch_worldcover(cfg: Config, grid: Grid) -> np.ndarray:
    """ESA WorldCover, harmonised. Used as an independent cross-check.

    Both v100 (2020) and v200 (2021) are published for this tile; v200 is
    preferred as the later and better-validated release.
    """
    items = _stac.search(cfg, cfg.lulc.crosscheck)
    if not items:
        raise RuntimeError(f"no {cfg.lulc.crosscheck} items over the AOI")
    latest = [i for i in items if "v200" in i.id]
    raw = _stac.mosaic_to_grid(
        latest or items, "map", grid, resampling="nearest", categorical=True
    )
    return _remap(raw, WORLDCOVER_MAP)


def agreement(primary: np.ndarray, crosscheck: np.ndarray) -> np.ndarray:
    """Boolean layer: do the two products assign the same harmonised class?"""
    valid = (primary > 0) & (crosscheck > 0)
    return np.where(valid, primary == crosscheck, False)


def class_masks(lulc: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean mask per harmonised class name."""
    return {name: (lulc == code) for code, name in CLASSES.items() if code != 0}


def summarise(lulc: np.ndarray) -> dict[str, float]:
    """Percentage of valid pixels in each class."""
    valid = lulc > 0
    total = int(valid.sum())
    if total == 0:
        return {}
    return {
        name: round(float((lulc == code).sum()) / total * 100, 2)
        for code, name in CLASSES.items()
        if code != 0
    }


def acquire(cfg: Config, grid: Grid, force: bool = False, log=print) -> dict[str, np.ndarray]:
    """Download, harmonise and cache both LULC products."""
    out_dir = cfg.path("raw", "lulc")
    layers: dict[str, np.ndarray] = {}

    for year in cfg.lulc.years:
        path = out_dir / f"io_{year}.tif"
        if path.exists() and not force:
            with rasterio.open(path) as src:
                layers[f"io_{year}"] = src.read(1)
            log(f"[lulc] io {year} cached")
        else:
            log(f"[lulc] io {year} downloading")
            arr = fetch_impact_observatory(cfg, grid, year)
            write_raster(path, arr, grid, dtype="uint8", nodata=0)
            layers[f"io_{year}"] = arr

    wc_path = out_dir / "worldcover.tif"
    if wc_path.exists() and not force:
        with rasterio.open(wc_path) as src:
            layers["worldcover"] = src.read(1)
        log("[lulc] worldcover cached")
    else:
        log("[lulc] worldcover downloading")
        arr = fetch_worldcover(cfg, grid)
        write_raster(wc_path, arr, grid, dtype="uint8", nodata=0)
        layers["worldcover"] = arr

    latest = f"io_{max(cfg.lulc.years)}"
    agree = agreement(layers[latest], layers["worldcover"])
    write_raster(out_dir / "agreement.tif", agree.astype("uint8"), grid, dtype="uint8", nodata=255)
    layers["agreement"] = agree

    pct = float(agree[layers[latest] > 0].mean()) * 100
    log(f"[lulc] products agree on {pct:.1f}% of valid pixels")
    log(f"[lulc] {latest} composition: {summarise(layers[latest])}")
    return layers
