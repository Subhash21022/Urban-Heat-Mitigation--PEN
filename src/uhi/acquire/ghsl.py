"""Global Human Settlement Layer — building height, built surface, population.

Three products, each solving a problem the other sources cannot:

``GHS-BUILT-H``  average net building height (100 m, epoch 2018)
    OpenStreetMap has excellent footprint coverage in Chennai but height is
    tagged on only a small minority of buildings. Imputing height from a handful
    of tagged examples would fabricate the single most important morphology
    variable. GHSL derives it globally from Sentinel-1 and Landsat instead.

``GHS-BUILT-S``  built-up surface fraction (100 m, epoch 2020)
    A continuous built fraction, which — per decision D2 — is what a 30 m mixed
    urban pixel actually needs, rather than a binary class label.

``GHS-POP``      residential population (100 m, epoch 2020)
    Turns cooling into *exposure* reduction. Without it the optimiser would
    cool the hottest pixels, which in Chennai are empty industrial land and
    airport aprons, rather than the pixels where people actually live.

Distributed by the EC Joint Research Centre as zipped GeoTIFFs on a 1,000 km
Mollweide (ESRI:54009) tile grid. The whole Chennai AOI falls in tile R8_C26.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import rasterio
import requests

from ..config import Config
from ..grid import Grid, reproject_to_grid, write_raster

BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"

#: product key -> (collection dir, dataset name)
PRODUCTS = {
    "built_height": (
        "GHS_BUILT_H_GLOBE_R2023A",
        "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100",
    ),
    "built_surface": (
        "GHS_BUILT_S_GLOBE_R2023A",
        "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100",
    ),
    "population": (
        "GHS_POP_GLOBE_R2023A",
        "GHS_POP_E2020_GLOBE_R2023A_54009_100",
    ),
}

#: Native cell area of the 100 m Mollweide products, in square metres.
GHSL_CELL_AREA_M2 = 100.0 * 100.0


def mollweide_tile(cfg: Config) -> str:
    """Which GHSL Mollweide tile covers the AOI centre.

    Tiles are 1,000 km square, indexed from the top-left of the global
    Mollweide extent (x from -18,041,000 m, y from +9,000,000 m).
    """
    from pyproj import Transformer

    lon, lat = cfg.city.center_wgs84
    x, y = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True).transform(lon, lat)
    col = int((x + 18_041_000) // 1_000_000) + 1
    row = int((9_000_000 - y) // 1_000_000) + 1
    return f"R{row}_C{col}"


def _tile_url(product: str, tile: str) -> str:
    collection, dataset = PRODUCTS[product]
    return f"{BASE}/{collection}/{dataset}/V1-0/tiles/{dataset}_V1_0_{tile}.zip"


def _download_tif(product: str, tile: str, dest: Path, log=print) -> Path:
    """Fetch and unzip one GHSL tile, returning the extracted GeoTIFF path."""
    tif_path = dest / f"{product}_{tile}.tif"
    if tif_path.exists():
        return tif_path

    url = _tile_url(product, tile)
    log(f"[ghsl] downloading {product} {tile}")
    response = requests.get(url, timeout=600, stream=True)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".tif")]
        if not names:
            raise RuntimeError(f"no GeoTIFF inside {url}")
        dest.mkdir(parents=True, exist_ok=True)
        with zf.open(names[0]) as src, tif_path.open("wb") as out:
            out.write(src.read())
    return tif_path


def _load_to_grid(
    tif_path: Path, grid: Grid, population: bool = False, to_fraction: bool = False
) -> np.ndarray:
    """Reproject a GHSL tile onto the analysis grid.

    Two unit traps are handled here, both of which produce plausible-looking but
    wrong numbers if ignored:

    *Population* is a count per cell. Resampling it straight from 100 m to 30 m
    would multiply the city's population by roughly eleven. It is converted to
    density, resampled, then re-multiplied by the target cell area, conserving
    the total.

    *Built surface* is an area in m^2 per 100 m cell. Carried through unchanged
    it would later read as an area per 30 m pixel and overstate built cover by
    the same factor. It is converted to a 0-1 fraction, which is intensive and
    therefore resamples safely.
    """
    with rasterio.open(tif_path) as src:
        data = src.read(1).astype("float32")
        nodata = src.nodata
        if nodata is not None:
            data = np.where(data == nodata, np.nan, data)
        # GHSL uses large negative sentinels for water/no-data in some products.
        data = np.where(data < -1000, np.nan, data)

        if population or to_fraction:
            data = data / GHSL_CELL_AREA_M2   # people/m^2, or built fraction

        out = reproject_to_grid(
            data, src.transform, src.crs, grid, resampling="bilinear"
        )

    if population:
        out = out * (grid.resolution ** 2)    # back to people per pixel
    if to_fraction:
        out = np.clip(out, 0.0, 1.0)
    return out.astype("float32")


def acquire(cfg: Config, grid: Grid, force: bool = False, log=print) -> dict[str, np.ndarray]:
    """Download, reproject and cache all three GHSL layers."""
    raw_dir = cfg.path("raw", "ghsl")
    tile = mollweide_tile(cfg)
    layers: dict[str, np.ndarray] = {}

    for product in PRODUCTS:
        out_path = raw_dir / f"{product}.tif"
        if out_path.exists() and not force:
            with rasterio.open(out_path) as src:
                layers[product] = src.read(1)
            log(f"[ghsl] {product} cached")
            continue

        tif = _download_tif(product, tile, raw_dir, log=log)
        arr = _load_to_grid(
            tif, grid,
            population=(product == "population"),
            to_fraction=(product == "built_surface"),
        )
        write_raster(out_path, arr, grid)
        layers[product] = arr

    h = layers["built_height"]
    s = layers["built_surface"]
    p = layers["population"]
    built = np.isfinite(h) & (h > 0)
    log(
        f"[ghsl] building height: median {np.nanmedian(h[built]):.1f} m, "
        f"p99 {np.nanpercentile(h[built], 99):.1f} m over {built.mean()*100:.1f}% of pixels"
    )
    log(f"[ghsl] built surface fraction: mean {np.nanmean(s)*100:.1f}% of AOI area")
    log(f"[ghsl] population in AOI: {np.nansum(p):,.0f}")
    return layers
