"""Surface emissivity from the NDVI threshold method.

Landsat Collection-2 ships an emissivity band derived from the ASTER Global
Emissivity Database. It is recomputed here from the scene's own NDVI instead,
for a reason specific to this project: ASTER-GED is a static climatology built
from 2000-2008 observations, so it cannot see the land-cover change that Chennai
has undergone since, and — more importantly — it cannot respond to the
*interventions* this project simulates. A green roof changes emissivity. A
static database does not know that.

Method (Sobrino et al. 2004, 2008), keyed on NDVI:

    NDVI < 0                bare water            eps = eps_water
    0 <= NDVI < NDVI_soil   bare soil / built     eps from red reflectance
    NDVI_soil..NDVI_veg     mixed pixel           linear mix + cavity term
    NDVI > NDVI_veg         full canopy           eps = eps_vegetation

The mixed case is where nearly every urban pixel lands, and the cavity term
matters there: a rough surface traps and re-emits radiation, raising effective
emissivity above the simple area-weighted mix.
"""

from __future__ import annotations

import numpy as np

from ..config import Config

#: Geometric factor for the cavity effect; 0.55 for randomly oriented surfaces
#: (Sobrino & Raissouni 2000).
CAVITY_F = 0.55


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Normalised difference vegetation index, safe against zero denominators."""
    nir = np.asarray(nir, dtype="float32")
    red = np.asarray(red, dtype="float32")
    denom = nir + red
    out = np.full(denom.shape, np.nan, dtype="float32")
    ok = np.isfinite(denom) & (np.abs(denom) > 1e-6)
    out[ok] = (nir[ok] - red[ok]) / denom[ok]
    return np.clip(out, -1.0, 1.0)


def fractional_vegetation_cover(
    ndvi_array: np.ndarray, ndvi_soil: float, ndvi_veg: float
) -> np.ndarray:
    """Fractional vegetation cover from NDVI.

    ``FVC = ((NDVI - NDVI_s) / (NDVI_v - NDVI_s))^2``

    The square is not decoration — it accounts for the non-linear relationship
    between NDVI and the area actually covered by canopy, and using the linear
    form measurably biases emissivity in sparse-vegetation pixels, which is most
    of urban Chennai.
    """
    arr = np.asarray(ndvi_array, dtype="float32")
    span = max(ndvi_veg - ndvi_soil, 1e-6)
    fvc = ((arr - ndvi_soil) / span) ** 2
    return np.clip(fvc, 0.0, 1.0).astype("float32")


def emissivity_from_ndvi(
    ndvi_array: np.ndarray,
    cfg: Config,
    red: np.ndarray | None = None,
    water_mask: np.ndarray | None = None,
    built_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-pixel emissivity via the NDVI threshold method.

    ``red`` (surface reflectance) refines the bare-soil branch using the
    empirical ``eps = 0.979 - 0.046 * rho_red`` relation; without it the
    configured constant is used instead.
    """
    e = cfg.physics.emissivity
    arr = np.asarray(ndvi_array, dtype="float32")
    fvc = fractional_vegetation_cover(arr, float(e.ndvi_soil), float(e.ndvi_veg))

    eps_v = float(e.eps_vegetation)
    eps_s = float(e.eps_soil)

    # Mixed-pixel branch, applied everywhere first, then overwritten by the
    # end-member branches below.
    cavity = (1.0 - eps_s) * eps_v * CAVITY_F * (1.0 - fvc)
    out = eps_v * fvc + eps_s * (1.0 - fvc) + cavity

    # Bare soil / non-vegetated: use red reflectance where available.
    bare = arr < float(e.ndvi_soil)
    if red is not None:
        soil_eps = 0.979 - 0.046 * np.asarray(red, dtype="float32")
        out = np.where(bare, soil_eps, out)
    else:
        out = np.where(bare, eps_s, out)

    # Full canopy.
    out = np.where(arr > float(e.ndvi_veg), eps_v, out)

    # Built surfaces override the soil branch: concrete and asphalt are not soil.
    if built_mask is not None:
        out = np.where(built_mask.astype(bool) & bare, float(e.eps_built), out)

    # Water last — it wins over everything, and negative NDVI is its signature.
    water = (arr < 0) if water_mask is None else water_mask.astype(bool)
    out = np.where(water, float(e.eps_water), out)

    out = np.where(np.isfinite(arr), out, np.nan)
    return np.clip(out, 0.9, 1.0).astype("float32")


def compare(derived: np.ndarray, shipped: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Summarise the difference between derived and ASTER-GED emissivity.

    The disagreement map is a result in its own right: it localises where the
    static climatology no longer describes the surface, which in a city growing
    as fast as Chennai is exactly where the land cover has changed.
    """
    a = np.asarray(derived, dtype="float64")
    b = np.asarray(shipped, dtype="float64")
    ok = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        ok &= mask.astype(bool)
    if not ok.any():
        return {"n": 0}
    d = a[ok] - b[ok]
    return {
        "n": int(ok.sum()),
        "mean_derived": float(a[ok].mean()),
        "mean_shipped": float(b[ok].mean()),
        "bias": float(d.mean()),
        "mae": float(np.abs(d).mean()),
        "p95_abs": float(np.percentile(np.abs(d), 95)),
    }
