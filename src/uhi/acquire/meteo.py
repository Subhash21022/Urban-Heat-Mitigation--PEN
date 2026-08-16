"""Atmospheric conditions at each scene's overpass time.

Source is the Open-Meteo historical archive, which serves ECMWF **ERA5 / ERA5-Land
reanalysis** over a plain HTTP API with no registration. That matters practically:
the Copernicus CDS route to the same underlying data requires an account and
queues requests for minutes to hours, which would have blocked the physics for
no scientific gain.

These variables are not decoration. The surface energy balance cannot be
evaluated without them:

    air temperature   drives the sensible heat flux H = rho*cp*(Ts-Ta)/ra
    humidity          sets downwelling longwave via sky emissivity
    wind speed        sets aerodynamic resistance, and in Chennai carries the
                      sea breeze that produces the coastal temperature gradient
    shortwave down    the input term of the whole budget

ERA5 resolution is ~28 km, so roughly 2x3 native cells span the AOI. Rather than
treat the city as a single point, a grid of query points is interpolated across
it — the measured north-south spread on 2024-05-31 was about 3 K, which is far
too large to ignore when it enters H directly.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import requests

from ..config import Config
from ..grid import Grid

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

VARIABLES = [
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "shortwave_radiation",
]

#: Number of sample points across the AOI in each direction. 4x5 comfortably
#: over-samples ERA5's native ~0.25 degree grid.
N_POINTS_X = 4
N_POINTS_Y = 5


def _query_points(cfg: Config) -> list[tuple[float, float]]:
    west, south, east, north = cfg.bbox
    lons = np.linspace(west, east, N_POINTS_X)
    lats = np.linspace(south, north, N_POINTS_Y)
    return [(float(la), float(lo)) for la in lats for lo in lons]


def fetch_point_series(cfg: Config, date: str) -> list[dict]:
    """Fetch hourly series for every sample point on one date."""
    points = _query_points(cfg)
    params = {
        "latitude": ",".join(f"{la:.4f}" for la, _ in points),
        "longitude": ",".join(f"{lo:.4f}" for _, lo in points),
        "start_date": date,
        "end_date": date,
        "hourly": ",".join(VARIABLES),
        "timezone": "UTC",
    }
    response = requests.get(ARCHIVE_URL, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()
    return payload if isinstance(payload, list) else [payload]


def _hour_index(times: list[str], target_utc: str) -> int:
    """Index of the hourly step nearest the scene acquisition time."""
    target = datetime.fromisoformat(target_utc.replace("Z", "+00:00")).replace(tzinfo=None)
    parsed = [datetime.fromisoformat(t) for t in times]
    return int(np.argmin([abs((t - target).total_seconds()) for t in parsed]))


def fields_at_overpass(cfg: Config, grid: Grid, date: str, datetime_utc: str) -> dict[str, np.ndarray]:
    """Interpolate the meteorological fields onto the analysis grid.

    Returns air temperature in kelvin, vapour pressure in hPa, wind in m/s and
    shortwave in W/m^2 — the units the energy balance expects, converted once
    here rather than at each call site.
    """
    from scipy.interpolate import griddata

    series = fetch_point_series(cfg, date)
    idx = _hour_index(series[0]["hourly"]["time"], datetime_utc)

    lats = np.array([s["latitude"] for s in series], dtype="float64")
    lons = np.array([s["longitude"] for s in series], dtype="float64")
    raw = {v: np.array([s["hourly"][v][idx] for s in series], dtype="float64") for v in VARIABLES}

    lon_grid, lat_grid = grid.lonlat()
    points = np.column_stack([lons, lats])
    targets = np.column_stack([lon_grid.ravel(), lat_grid.ravel()])

    interpolated: dict[str, np.ndarray] = {}
    for name, values in raw.items():
        if np.all(~np.isfinite(values)):
            interpolated[name] = np.full(grid.shape, np.nan, dtype="float32")
            continue
        linear = griddata(points, values, targets, method="linear")
        # Linear interpolation is undefined outside the convex hull of the
        # sample points; nearest fills the margin rather than leaving NaN.
        nearest = griddata(points, values, targets, method="nearest")
        merged = np.where(np.isfinite(linear), linear, nearest)
        interpolated[name] = merged.reshape(grid.shape).astype("float32")

    air_temp_k = interpolated["temperature_2m"] + 273.15
    dew_point_k = interpolated["dew_point_2m"] + 273.15

    # Vapour pressure from dew point (Tetens), in hPa.
    dew_c = interpolated["dew_point_2m"]
    vapour_pressure = 6.112 * np.exp(17.67 * dew_c / (dew_c + 243.5))

    return {
        "air_temperature": air_temp_k.astype("float32"),
        "dew_point": dew_point_k.astype("float32"),
        "relative_humidity": interpolated["relative_humidity_2m"],
        "vapour_pressure": vapour_pressure.astype("float32"),
        "wind_speed": (interpolated["wind_speed_10m"] / 3.6).astype("float32"),  # km/h -> m/s
        "shortwave_down": interpolated["shortwave_radiation"],
    }


def acquire(
    cfg: Config, grid: Grid, date: str, datetime_utc: str, force: bool = False, log=print
) -> dict[str, np.ndarray]:
    """Fetch and cache meteorology for one scene date."""
    import rasterio

    from ..grid import write_raster

    out_dir = cfg.path("raw", "meteo", date)
    names = [
        "air_temperature", "dew_point", "relative_humidity",
        "vapour_pressure", "wind_speed", "shortwave_down",
    ]
    if not force and all((out_dir / f"{n}.tif").exists() for n in names):
        fields = {}
        for n in names:
            with rasterio.open(out_dir / f"{n}.tif") as src:
                fields[n] = src.read(1)
        log(f"[meteo] {date} cached")
        return fields

    log(f"[meteo] {date} fetching ERA5 via Open-Meteo")
    fields = fields_at_overpass(cfg, grid, date, datetime_utc)
    for name, array in fields.items():
        write_raster(out_dir / f"{name}.tif", array, grid)

    (out_dir / "meta.json").write_text(
        json.dumps({"date": date, "datetime_utc": datetime_utc}), encoding="utf-8"
    )
    log(
        f"[meteo] {date}: Ta {np.nanmean(fields['air_temperature'])-273.15:.1f} C "
        f"(spread {np.nanmax(fields['air_temperature'])-np.nanmin(fields['air_temperature']):.1f} K), "
        f"wind {np.nanmean(fields['wind_speed']):.1f} m/s, "
        f"SW {np.nanmean(fields['shortwave_down']):.0f} W/m2"
    )
    return fields
