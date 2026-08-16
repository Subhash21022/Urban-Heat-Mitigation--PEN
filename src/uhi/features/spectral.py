"""Spectral indices and broadband albedo from Landsat surface reflectance.

Albedo deserves particular attention. It is the only surface property that
several of the modelled interventions act on *directly* — a cool roof does
nothing except raise albedo — so if albedo is wrong, the entire cool-roof
scenario is wrong. It is therefore computed from a published narrowband-to-
broadband conversion rather than approximated from a vegetation index.
"""

from __future__ import annotations

import numpy as np

#: Liang (2001) narrowband-to-broadband shortwave albedo coefficients, in the
#: form commonly applied to Landsat 8/9 OLI surface reflectance.
ALBEDO_COEFFS = {
    "blue": 0.356,
    "red": 0.130,
    "nir08": 0.373,
    "swir16": 0.085,
    "swir22": 0.072,
}
ALBEDO_OFFSET = -0.0018
ALBEDO_NORM = sum(ALBEDO_COEFFS.values())   # 1.016


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``(a - b) / (a + b)`` guarded against a vanishing denominator."""
    a = np.asarray(a, dtype="float32")
    b = np.asarray(b, dtype="float32")
    denom = a + b
    out = np.full(denom.shape, np.nan, dtype="float32")
    ok = np.isfinite(denom) & (np.abs(denom) > 1e-6)
    out[ok] = (a[ok] - b[ok]) / denom[ok]
    return np.clip(out, -1.0, 1.0)


def albedo(bands: dict[str, np.ndarray]) -> np.ndarray:
    """Broadband shortwave albedo (0-1) from surface reflectance."""
    total = np.zeros_like(next(iter(bands.values())), dtype="float32")
    for name, weight in ALBEDO_COEFFS.items():
        total = total + weight * np.asarray(bands[name], dtype="float32")
    out = (total + ALBEDO_OFFSET) / ALBEDO_NORM
    # Natural terrestrial surfaces sit well inside this range; values outside
    # indicate bad reflectance (cloud edge, sun glint over water) rather than an
    # unusually bright roof.
    return np.clip(out, 0.0, 0.9).astype("float32")


def savi(nir: np.ndarray, red: np.ndarray, L: float = 0.5) -> np.ndarray:
    """Soil-adjusted vegetation index.

    Preferred over NDVI where canopy is sparse and soil background dominates,
    which describes much of peri-urban Chennai in the dry season.
    """
    nir = np.asarray(nir, dtype="float32")
    red = np.asarray(red, dtype="float32")
    denom = nir + red + L
    out = np.full(denom.shape, np.nan, dtype="float32")
    ok = np.isfinite(denom) & (np.abs(denom) > 1e-6)
    out[ok] = (1.0 + L) * (nir[ok] - red[ok]) / denom[ok]
    return np.clip(out, -1.0, 1.5).astype("float32")


def bare_soil_index(bands: dict[str, np.ndarray]) -> np.ndarray:
    """BSI — separates bare ground from built-up, which NDBI alone conflates."""
    swir, red = bands["swir16"], bands["red"]
    nir, blue = bands["nir08"], bands["blue"]
    return normalized_difference(swir + red, nir + blue)


def compute_all(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Every spectral feature the model consumes, from one scene's reflectance."""
    blue, green, red = bands["blue"], bands["green"], bands["red"]
    nir, swir1, swir2 = bands["nir08"], bands["swir16"], bands["swir22"]

    out = {
        "ndvi": normalized_difference(nir, red),
        "ndbi": normalized_difference(swir1, nir),      # built-up
        "ndwi": normalized_difference(green, nir),      # open water (McFeeters)
        "mndwi": normalized_difference(green, swir1),   # water, better in cities
        "ui": normalized_difference(swir2, nir),        # urban index
        "savi": savi(nir, red),
        "bsi": bare_soil_index(bands),
        "albedo": albedo(bands),
    }
    return out
