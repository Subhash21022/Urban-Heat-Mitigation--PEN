"""Urban morphology from GHSL building height and built-surface fraction.

Urban form controls surface temperature through three distinct mechanisms, and
each needs its own variable rather than a single "density" proxy:

* **Radiation trapping.** Deep street canyons reflect and re-absorb shortwave
  between facades and see less cold sky, so they shed longwave poorly at night.
  Captured by sky view factor and canyon aspect ratio.
* **Turbulent exchange.** Rough surfaces mix heat away more efficiently. Captured
  by frontal area index and the derived roughness length.
* **Thermal mass.** More building volume stores more daytime radiation for
  nocturnal release. Captured by volume density.

These pull in opposite directions — a dense high-rise district traps radiation
*and* is aerodynamically rough — which is precisely why they must be separable
features rather than one composite, and why the model needs them to explain why
some dense areas run cool.

Metrics follow the standard urban-canopy parameterisation (Grimmond & Oke 1999;
Macdonald et al. 1998), computed from an idealised regular building array whose
plan fraction and height are known per pixel.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from ..config import Config
from ..grid import Grid

#: Typical building footprint dimension in Chennai, metres. Sets the canyon
#: width implied by a given plan-area fraction.
TYPICAL_BUILDING_SIDE_M = 12.0

# Macdonald et al. (1998) roughness parameters.
MACDONALD_A = 4.43
DRAG_COEFF = 1.2
VON_KARMAN = 0.4
BETA = 1.0


def neighborhood_mean(array: np.ndarray, radius_m: float, grid: Grid) -> np.ndarray:
    """Mean over a square window of the given radius, NaN-aware.

    Urban heat is a neighbourhood property: a single green pixel between two
    car parks is not a park. Every morphology metric is therefore offered to the
    model at several radii so it can find the scale that actually matters.
    """
    size = max(int(round(2 * radius_m / grid.resolution)), 1)
    data = np.asarray(array, dtype="float32")
    valid = np.isfinite(data).astype("float32")
    filled = np.where(np.isfinite(data), data, 0.0).astype("float32")

    total = uniform_filter(filled, size=size, mode="nearest")
    weight = uniform_filter(valid, size=size, mode="nearest")
    out = np.full(data.shape, np.nan, dtype="float32")
    ok = weight > 1e-6
    out[ok] = total[ok] / weight[ok]
    return out


def plan_area_index(built_fraction: np.ndarray) -> np.ndarray:
    """Lambda_p — fraction of ground covered by buildings."""
    return np.clip(np.asarray(built_fraction, dtype="float32"), 0.0, 0.95)


def canyon_width(lambda_p: np.ndarray, building_side: float = TYPICAL_BUILDING_SIDE_M) -> np.ndarray:
    """Street width implied by a plan-area fraction, for a regular array.

    For buildings of side ``b`` in a repeating cell of side ``D``,
    ``lambda_p = (b/D)^2``, so ``W = D - b = b * (1/sqrt(lambda_p) - 1)``.
    """
    lp = np.clip(np.asarray(lambda_p, dtype="float32"), 1e-4, 0.95)
    return (building_side * (1.0 / np.sqrt(lp) - 1.0)).astype("float32")


def aspect_ratio(height: np.ndarray, lambda_p: np.ndarray) -> np.ndarray:
    """Canyon aspect ratio H/W — the classic control on nocturnal heat island."""
    width = canyon_width(lambda_p)
    h = np.asarray(height, dtype="float32")
    out = np.full(h.shape, np.nan, dtype="float32")
    ok = np.isfinite(h) & np.isfinite(width) & (width > 0.1)
    out[ok] = h[ok] / width[ok]
    return np.clip(out, 0.0, 10.0)


def sky_view_factor(height: np.ndarray, lambda_p: np.ndarray) -> np.ndarray:
    """SVF at the floor of a symmetric infinite canyon: ``cos(arctan(2H/W))``.

    Sanity anchors: H/W = 0 gives SVF 1.0 (open sky); H/W = 1 gives 0.447,
    matching the ~0.45 reported for square canyons.

    This is a geometric idealisation, not a ray-traced SVF from a real DSM. It
    is the honest limit of what 100 m GHSL height supports, and it is stated as
    such rather than presented as measured.
    """
    hw = aspect_ratio(height, lambda_p)
    return np.cos(np.arctan(2.0 * hw)).astype("float32")


def frontal_area_index(
    height: np.ndarray, lambda_p: np.ndarray, building_side: float = TYPICAL_BUILDING_SIDE_M
) -> np.ndarray:
    """Lambda_f — windward facade area per unit ground area.

    For the same idealised array, ``lambda_f = lambda_p * H / b``.
    """
    lp = np.clip(np.asarray(lambda_p, dtype="float32"), 0.0, 0.95)
    h = np.asarray(height, dtype="float32")
    return np.clip(lp * h / building_side, 0.0, 5.0).astype("float32")


def roughness(height: np.ndarray, lambda_p: np.ndarray, lambda_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Displacement height and roughness length (Macdonald et al. 1998).

    These feed the aerodynamic resistance in the surface energy balance, so
    morphology enters the physics rather than only the statistics: a rough
    district ventilates heat faster, and the SEB residual should know that.
    """
    h = np.asarray(height, dtype="float32")
    lp = np.clip(np.asarray(lambda_p, dtype="float32"), 1e-4, 0.95)
    lf = np.clip(np.asarray(lambda_f, dtype="float32"), 1e-4, 5.0)

    d_over_h = 1.0 + MACDONALD_A ** (-lp) * (lp - 1.0)
    d_over_h = np.clip(d_over_h, 0.0, 0.95)

    with np.errstate(invalid="ignore", divide="ignore"):
        inner = 0.5 * BETA * (DRAG_COEFF / VON_KARMAN ** 2) * (1.0 - d_over_h) * lf
        z0_over_h = (1.0 - d_over_h) * np.exp(-np.power(np.maximum(inner, 1e-6), -0.5))

    displacement = (d_over_h * h).astype("float32")
    z0 = np.clip(z0_over_h * h, 0.01, 5.0).astype("float32")
    return displacement, z0


def compute_all(
    built_fraction: np.ndarray,
    building_height: np.ndarray,
    grid: Grid,
    cfg: Config,
) -> dict[str, np.ndarray]:
    """All morphology features, at every configured neighbourhood radius."""
    lp = plan_area_index(built_fraction)
    height = np.nan_to_num(np.asarray(building_height, dtype="float32"), nan=0.0)

    lf = frontal_area_index(height, lp)
    svf = sky_view_factor(height, lp)
    hw = aspect_ratio(height, lp)
    disp, z0 = roughness(height, lp, lf)

    out: dict[str, np.ndarray] = {
        "lambda_p": lp,
        "lambda_f": lf,
        "building_height": height,
        "svf": svf,
        "aspect_ratio": hw,
        "roughness_z0": z0,
        "displacement_height": disp,
        # Building volume per unit ground area — the thermal-mass proxy.
        "volume_density": (lp * height).astype("float32"),
    }

    for radius in cfg.morphology.radii_m:
        for name in ("lambda_p", "lambda_f", "building_height", "svf", "volume_density"):
            out[f"{name}_r{radius}"] = neighborhood_mean(out[name], radius, grid)

    return out
