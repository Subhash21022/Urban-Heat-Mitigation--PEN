"""OpenStreetMap features: roads, water bodies, existing green space.

Scope note. An earlier design pulled OSM building footprints to derive urban
morphology, but GHSL supplies building height and built-surface fraction
globally and consistently, while OSM height tags in Chennai are sparse enough
that imputing from them would fabricate the most important morphology variable.
So GHSL owns morphology, and OSM is used for the three things it is genuinely
best at:

``water``  Chennai's tanks, eris, rivers and the Pallikaranai marsh. These are
           the targets for wetland restoration and they are mapped in OSM far
           more precisely than any 10 m classifier resolves them.
``green``  existing parks and tree cover, which the feasibility mask needs in
           order not to "plant trees" where trees already stand.
``roads``  the surface available for cool and permeable pavement, and the
           geometry behind street-canyon aspect ratio.

Overpass rejects very large single queries, so the AOI is tiled and results are
cached to GeoParquet — re-running is free.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from ..config import Config
from ..grid import Grid, rasterize_to_grid, write_raster

#: OSM tag selectors per logical layer.
TAGS = {
    "water": {
        "natural": ["water", "wetland"],
        "waterway": ["river", "canal", "stream", "riverbank"],
        "landuse": ["reservoir", "basin"],
    },
    "green": {
        "leisure": ["park", "garden", "nature_reserve", "pitch", "golf_course"],
        "landuse": ["grass", "forest", "meadow", "recreation_ground", "village_green"],
        "natural": ["wood", "scrub", "grassland", "tree_row"],
    },
    "roads": {"highway": True},
}

#: Typical carriageway width in metres by highway class. At 30 m resolution a
#: road is almost always narrower than a pixel, so width drives the fractional
#: cover estimate; treating every road as a hairline would erase the single
#: largest cool-pavement opportunity in the city.
ROAD_WIDTH_M = {
    "motorway": 20.0, "motorway_link": 12.0,
    "trunk": 16.0, "trunk_link": 10.0,
    "primary": 14.0, "primary_link": 9.0,
    "secondary": 11.0, "secondary_link": 8.0,
    "tertiary": 9.0, "tertiary_link": 7.0,
    "unclassified": 7.0, "residential": 7.0,
    "living_street": 6.0, "service": 4.0,
    "pedestrian": 5.0, "footway": 2.0, "path": 1.5, "cycleway": 2.5,
}
DEFAULT_ROAD_WIDTH_M = 6.0


def _tiles(cfg: Config) -> list[tuple[float, float, float, float]]:
    """Split the AOI into Overpass-sized tiles."""
    west, south, east, north = cfg.bbox
    step = float(cfg.osm.tile_deg)
    out = []
    y = south
    while y < north:
        x = west
        while x < east:
            out.append((x, y, min(x + step, east), min(y + step, north)))
            x += step
        y += step
    return out


def fetch_layer(cfg: Config, layer: str, force: bool = False, log=print) -> gpd.GeoDataFrame:
    """Download one logical OSM layer over the whole AOI, tile by tile."""
    import osmnx as ox

    cache = Path(cfg.path("raw", "osm")) / f"{layer}.parquet"
    if cache.exists() and not force:
        log(f"[osm] {layer} cached")
        return gpd.read_parquet(cache)

    tiles = _tiles(cfg)
    log(f"[osm] {layer}: querying {len(tiles)} tiles")
    frames = []
    for n, (w, s, e, nn) in enumerate(tiles, 1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gdf = ox.features.features_from_bbox(bbox=(w, s, e, nn), tags=TAGS[layer])
            if len(gdf):
                frames.append(gdf)
        except Exception as exc:                       # noqa: BLE001
            # An empty tile raises rather than returning empty; genuine network
            # failures look the same. Neither should abort a 35-tile run.
            msg = str(exc).split("\n")[0][:70]
            log(f"[osm] {layer}: tile {n}/{len(tiles)} skipped ({msg})")
        if n % 10 == 0:
            log(f"[osm] {layer}: {n}/{len(tiles)} tiles, {sum(len(f) for f in frames):,} features")

    if not frames:
        gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    else:
        gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
        gdf = gdf[gdf.geometry.notna()]
        # Keep only columns worth persisting; OSM returns hundreds of sparse tags.
        keep = [c for c in ("geometry", "highway", "natural", "landuse", "leisure",
                            "waterway", "name", "width", "lanes") if c in gdf.columns]
        gdf = gdf[keep]
        gdf = gdf.reset_index(drop=True)

    gdf.to_parquet(cache)
    log(f"[osm] {layer}: {len(gdf):,} features cached")
    return gdf


def _road_width(row) -> float:
    """Best available carriageway width for a road feature."""
    explicit = row.get("width")
    if explicit is not None and not isinstance(explicit, float):
        try:
            return float(str(explicit).split()[0])
        except (ValueError, IndexError):
            pass
    highway = row.get("highway")
    if isinstance(highway, list):
        highway = highway[0] if highway else None
    return ROAD_WIDTH_M.get(highway, DEFAULT_ROAD_WIDTH_M)


def rasterize_layer(gdf: gpd.GeoDataFrame, grid: Grid, layer: str) -> np.ndarray:
    """Burn an OSM layer onto the grid as a 0-1 areal fraction.

    Fractions are estimated by rasterising at a finer resolution and averaging
    down, rather than by an all-or-nothing burn — a 7 m residential street
    occupies about a quarter of a 30 m pixel, and rounding that to 0 or 1 would
    badly misstate how much surface is actually treatable.
    """
    if not len(gdf):
        return np.zeros(grid.shape, dtype="float32")

    projected = gdf.to_crs(grid.crs)
    geoms = []

    if layer == "roads":
        lines = projected[projected.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        for _, row in lines.iterrows():
            geoms.append(row.geometry.buffer(_road_width(row) / 2.0))
        polys = projected[projected.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        geoms.extend(polys.geometry.tolist())
    else:
        polys = projected[projected.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        geoms.extend(polys.geometry.tolist())
        # Rivers and canals are often mapped as centrelines only.
        lines = projected[projected.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        if layer == "water" and len(lines):
            geoms.extend(lines.geometry.buffer(5.0).tolist())

    if not geoms:
        return np.zeros(grid.shape, dtype="float32")

    return _fractional_rasterize(geoms, grid, oversample=3)


def _fractional_rasterize(geoms, grid: Grid, oversample: int = 3) -> np.ndarray:
    """Rasterise geometries at ``oversample``x resolution, then block-average."""
    from rasterio.transform import Affine
    from rasterio.features import rasterize

    fine_res = grid.resolution / oversample
    left, _, _, top = grid.bounds
    fine_transform = Affine(fine_res, 0, left, 0, -fine_res, top)
    fine_shape = (grid.height * oversample, grid.width * oversample)

    burned = rasterize(
        ((g, 1) for g in geoms if g is not None and not g.is_empty),
        out_shape=fine_shape,
        transform=fine_transform,
        fill=0,
        all_touched=False,
        dtype="uint8",
    )
    coarse = burned.reshape(grid.height, oversample, grid.width, oversample)
    return coarse.mean(axis=(1, 3)).astype("float32")


def acquire(cfg: Config, grid: Grid, force: bool = False, log=print) -> dict[str, np.ndarray]:
    """Fetch and rasterise all OSM layers."""
    out_dir = cfg.path("raw", "osm")
    layers: dict[str, np.ndarray] = {}

    for layer in TAGS:
        raster_path = out_dir / f"{layer}_frac.tif"
        if raster_path.exists() and not force:
            import rasterio
            with rasterio.open(raster_path) as src:
                layers[f"{layer}_frac"] = src.read(1)
            log(f"[osm] {layer} raster cached")
            continue

        gdf = fetch_layer(cfg, layer, force=force, log=log)
        arr = rasterize_layer(gdf, grid, layer)
        write_raster(raster_path, arr, grid)
        layers[f"{layer}_frac"] = arr
        log(f"[osm] {layer}: covers {float(arr.mean())*100:.2f}% of AOI area")

    return layers
