"""Land surface temperature from the radiative transfer equation.

Rather than accept the shipped ``ST_B10`` product, LST is derived here from the
single-channel radiative transfer equation using the atmospheric terms that
Landsat Collection-2 Level-2 provides. Two reasons this is worth doing:

1.  It makes the physics explicit and auditable instead of black-box.
2.  It lets emissivity be recomputed independently (``emissivity.py``), so the
    sensitivity of LST to emissivity assumptions can be *measured* rather than
    assumed away — which matters most exactly where this project cares most,
    on industrial roofs and bare ground.

Agreement with the shipped product is then a built-in correctness check. On the
2024-05-31 Chennai scene the median pixel agrees to 0.24 K.

The forward model
-----------------
Radiance arriving at the sensor is the surface contribution attenuated by the
atmosphere, plus what the atmosphere itself emits upward::

    L_TOA = [ eps * B(Ts) + (1 - eps) * L_down ] * tau + L_up

Solving for the Planck radiance of the surface::

    B(Ts) = [ L_TOA - L_up - tau * (1 - eps) * L_down ] / ( tau * eps )

and inverting Planck's law with the band-specific calibration constants gives
the kinetic surface temperature.
"""

from __future__ import annotations

import numpy as np

from ..config import Config


def planck_radiance(temperature_k: np.ndarray | float, k1: float, k2: float) -> np.ndarray:
    """Forward Planck: brightness temperature (K) -> band radiance.

    Uses the Landsat two-constant approximation ``L = K1 / (exp(K2/T) - 1)``.
    """
    t = np.asarray(temperature_k, dtype="float64")
    with np.errstate(over="ignore", invalid="ignore"):
        return (k1 / (np.exp(k2 / t) - 1.0)).astype("float32")


def planck_inverse(radiance: np.ndarray | float, k1: float, k2: float) -> np.ndarray:
    """Inverse Planck: band radiance -> brightness temperature (K).

    ``T = K2 / ln(K1/L + 1)``. Non-positive radiances are physically impossible
    and become NaN rather than silently producing a complex or negative result.
    """
    L = np.asarray(radiance, dtype="float64")
    out = np.full(L.shape, np.nan, dtype="float64")
    ok = np.isfinite(L) & (L > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[ok] = k2 / np.log(k1 / L[ok] + 1.0)
    return out.astype("float32")


def surface_radiance(
    trad: np.ndarray,
    urad: np.ndarray,
    drad: np.ndarray,
    atran: np.ndarray,
    emissivity: np.ndarray,
) -> np.ndarray:
    """Invert the RTE for the Planck radiance emitted by the surface.

    All radiances in W m^-2 sr^-1 um^-1; ``atran`` and ``emissivity`` unitless.
    """
    tau = np.asarray(atran, dtype="float64")
    eps = np.asarray(emissivity, dtype="float64")
    denom = tau * eps

    out = np.full(np.broadcast(trad, urad, drad, tau, eps).shape, np.nan, dtype="float64")
    ok = np.isfinite(denom) & (denom > 1e-6)
    with np.errstate(invalid="ignore", divide="ignore"):
        numerator = trad - urad - tau * (1.0 - eps) * drad
        out[ok] = numerator[ok] / denom[ok]
    return out.astype("float32")


def retrieve_lst(
    trad: np.ndarray,
    urad: np.ndarray,
    drad: np.ndarray,
    atran: np.ndarray,
    emissivity: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """Full retrieval: RTE inversion followed by Planck inversion. Returns kelvin."""
    k1 = float(cfg.landsat.planck.K1)
    k2 = float(cfg.landsat.planck.K2)
    B = surface_radiance(trad, urad, drad, atran, emissivity)
    lst = planck_inverse(B, k1, k2)

    # Reject physically impossible surface temperatures. -50 C and +90 C bracket
    # anything Earth's land surface produces; values outside indicate a bad
    # atmospheric term or an undetected cloud edge, not a real observation.
    lst[(lst < 223.15) | (lst > 363.15)] = np.nan
    return lst


def emissivity_sensitivity(
    trad: np.ndarray,
    urad: np.ndarray,
    drad: np.ndarray,
    atran: np.ndarray,
    emissivity: np.ndarray,
    cfg: Config,
    delta: float = 0.01,
) -> np.ndarray:
    """Absolute LST change (K) produced by a +/- ``delta`` emissivity error.

    This is the dominant uncertainty in single-channel retrieval, and it is not
    uniform across the city: it is largest over bare soil and metal industrial
    roofs, which are precisely the surfaces a cooling programme would target.
    Reporting it as a map keeps that honest.
    """
    hi = retrieve_lst(trad, urad, drad, atran, np.clip(emissivity + delta, 0.0, 1.0), cfg)
    lo = retrieve_lst(trad, urad, drad, atran, np.clip(emissivity - delta, 0.0, 1.0), cfg)
    return np.abs(hi - lo) / 2.0


def validate_against_product(
    retrieved: np.ndarray, shipped: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, float]:
    """Compare the derived LST to the shipped ``ST_B10`` product.

    Acceptance gate for the project is MAE < 1.0 K. A larger error means the
    scaling factors, the atmospheric terms or the emissivity model are wrong —
    it is a bug signal, not a research finding.
    """
    a = np.asarray(retrieved, dtype="float64")
    b = np.asarray(shipped, dtype="float64")
    ok = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        ok &= mask.astype(bool)
    if not ok.any():
        return {"n": 0, "mae": float("nan"), "bias": float("nan"),
                "rmse": float("nan"), "r": float("nan"), "p95_abs": float("nan")}

    diff = a[ok] - b[ok]
    return {
        "n": int(ok.sum()),
        "mae": float(np.mean(np.abs(diff))),
        "bias": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "p95_abs": float(np.percentile(np.abs(diff), 95)),
        "r": float(np.corrcoef(a[ok], b[ok])[0, 1]),
    }
