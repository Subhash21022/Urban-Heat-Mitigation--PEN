"""Human heat stress, as distinct from surface temperature.

Land surface temperature is what a satellite measures; it is not what a person
experiences. Someone standing on a street feels air temperature and humidity,
and — usually dominant on a clear tropical afternoon — radiation arriving from
the sky and from every surface around them. That radiant load is summarised by
**mean radiant temperature**, and it is computable here because the two things
it depends on are already in the pipeline: surface temperature at 30 m, and sky
view factor from urban morphology.

This distinction has a direct consequence for the recommendations. High-albedo
pavement lowers surface temperature by reflecting shortwave — but a pedestrian
stands *in* the reflected beam. Several field studies find cool pavement lowers
LST while raising mean radiant temperature at body height. Reporting only LST
would rank it as a straightforward win. Computing MRT makes the trade-off
visible, which is why ``config/interventions.yaml`` carries a pedestrian caveat
on that intervention specifically.

Air temperature is taken from ERA5 rather than downscaled to 30 m. Downscaling
it would require ground stations to fit and validate against, which this build
does not integrate; asserting a downscaling coefficient without validation would
manufacture false precision in exactly the variable people care about most.
"""

from __future__ import annotations

import numpy as np

STEFAN_BOLTZMANN = 5.670374419e-8

#: Fraction of a standing person's body surface that is irradiated, projected
#: onto the horizontal. Standard value for a rotationally symmetric person.
BODY_PROJECTION = 0.22

#: Absorption coefficient of clothed skin for shortwave radiation.
SHORTWAVE_ABSORPTION = 0.7

#: Emissivity of clothed skin for longwave.
BODY_EMISSIVITY = 0.97


def heat_index(air_temp_k: np.ndarray, relative_humidity: np.ndarray) -> np.ndarray:
    """NOAA heat index ("feels like") in Celsius, from the Rothfusz regression.

    Valid above roughly 27 C; below that the simple average form is used, which
    is the standard convention.
    """
    t_f = (np.asarray(air_temp_k, dtype="float64") - 273.15) * 9.0 / 5.0 + 32.0
    rh = np.clip(np.asarray(relative_humidity, dtype="float64"), 0.0, 100.0)

    simple = 0.5 * (t_f + 61.0 + (t_f - 68.0) * 1.2 + rh * 0.094)

    full = (
        -42.379 + 2.04901523 * t_f + 10.14333127 * rh
        - 0.22475541 * t_f * rh - 6.83783e-3 * t_f ** 2
        - 5.481717e-2 * rh ** 2 + 1.22874e-3 * t_f ** 2 * rh
        + 8.5282e-4 * t_f * rh ** 2 - 1.99e-6 * t_f ** 2 * rh ** 2
    )

    # Rothfusz adjustments at the humidity extremes.
    dry = (rh < 13) & (t_f > 80) & (t_f < 112)
    full = np.where(dry, full - ((13 - rh) / 4) * np.sqrt((17 - np.abs(t_f - 95)) / 17), full)
    humid = (rh > 85) & (t_f > 80) & (t_f < 87)
    full = np.where(humid, full + ((rh - 85) / 10) * ((87 - t_f) / 5), full)

    result_f = np.where((simple + t_f) / 2 < 80, simple, full)
    return ((result_f - 32.0) * 5.0 / 9.0).astype("float32")


def sky_temperature(air_temp_k: np.ndarray, vapour_pressure_hpa: np.ndarray) -> np.ndarray:
    """Effective radiative sky temperature from clear-sky emissivity (Brutsaert)."""
    ta = np.asarray(air_temp_k, dtype="float64")
    e = np.maximum(np.asarray(vapour_pressure_hpa, dtype="float64"), 0.1)
    eps_sky = np.clip(1.24 * np.power(e / ta, 1.0 / 7.0), 0.5, 1.0)
    return (np.power(eps_sky, 0.25) * ta).astype("float32")


def mean_radiant_temperature(
    lst_k: np.ndarray,
    svf: np.ndarray,
    air_temp_k: np.ndarray,
    vapour_pressure_hpa: np.ndarray,
    shortwave_down: np.ndarray,
    surface_albedo: np.ndarray,
) -> np.ndarray:
    """Mean radiant temperature at pedestrian height, in kelvin.

    A person exchanges longwave with the sky through the visible sky fraction
    (``svf``) and with surrounding surfaces through the rest, while also
    absorbing direct and reflected shortwave::

        R_long  = SVF * sigma*Tsky^4 + (1-SVF) * sigma*Tsurf^4
        R_short = a_k * f_p * (S_down + albedo * S_down)
        Tmrt    = [ (R_long + R_short/eps_p) / sigma ]^(1/4)

    The reflected term is why raising albedo is not unambiguously good for
    people: it lowers ``Tsurf`` but raises the shortwave a pedestrian absorbs.
    """
    ts = np.asarray(lst_k, dtype="float64")
    f_sky = np.clip(np.asarray(svf, dtype="float64"), 0.0, 1.0)
    t_sky = sky_temperature(air_temp_k, vapour_pressure_hpa).astype("float64")
    sw = np.maximum(np.asarray(shortwave_down, dtype="float64"), 0.0)
    albedo = np.clip(np.asarray(surface_albedo, dtype="float64"), 0.0, 0.9)

    longwave = f_sky * STEFAN_BOLTZMANN * t_sky ** 4 + (1.0 - f_sky) * STEFAN_BOLTZMANN * ts ** 4
    # Direct beam plus the ground-reflected component the person intercepts.
    shortwave = SHORTWAVE_ABSORPTION * BODY_PROJECTION * sw * (1.0 + albedo)

    total = longwave + shortwave / BODY_EMISSIVITY
    return np.power(np.maximum(total, 1e-6) / STEFAN_BOLTZMANN, 0.25).astype("float32")


def utci_approx(
    air_temp_k: np.ndarray,
    mrt_k: np.ndarray,
    wind_speed: np.ndarray,
    vapour_pressure_hpa: np.ndarray,
) -> np.ndarray:
    """Universal Thermal Climate Index, polynomial approximation, in Celsius.

    A reduced form of the full UTCI polynomial retaining the leading terms in
    the radiant and wind offsets. Adequate for ranking places against each
    other; not a substitute for the reference implementation in absolute terms.
    """
    ta = np.asarray(air_temp_k, dtype="float64") - 273.15
    d_tmrt = np.asarray(mrt_k, dtype="float64") - 273.15 - ta
    va = np.clip(np.asarray(wind_speed, dtype="float64"), 0.5, 17.0)
    pa = np.asarray(vapour_pressure_hpa, dtype="float64") / 10.0   # kPa

    utci = (
        ta
        + 0.607562052
        - 0.0227712343 * ta
        + 8.06470249e-4 * ta ** 2
        - 0.154271372 * va
        - 0.00324651735 * va ** 2
        + 0.0633331843 * d_tmrt
        + 4.86620999e-4 * d_tmrt ** 2
        - 0.00522110399 * ta * d_tmrt
        + 0.000978692 * va * d_tmrt
        + 1.16755815 * pa
        - 0.0286950993 * ta * pa
    )
    return utci.astype("float32")


def thermal_stress_category(utci_c: np.ndarray) -> np.ndarray:
    """UTCI stress bands: 0 no stress … 4 extreme heat stress."""
    values = np.asarray(utci_c, dtype="float32")
    edges = [26.0, 32.0, 38.0, 46.0]
    return np.digitize(values, edges).astype("uint8")


def summarise(
    mrt_k: np.ndarray, lst_k: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, float]:
    """Compare the radiant load a person feels with the surface temperature."""
    ok = np.isfinite(mrt_k) & np.isfinite(lst_k)
    if mask is not None:
        ok &= mask.astype(bool)
    if not ok.any():
        return {}
    return {
        "median_mrt_c": round(float(np.median(mrt_k[ok])) - 273.15, 2),
        "median_lst_c": round(float(np.median(lst_k[ok])) - 273.15, 2),
        "mrt_minus_lst_k": round(float(np.median(mrt_k[ok] - lst_k[ok])), 2),
        "p95_mrt_c": round(float(np.percentile(mrt_k[ok], 95)) - 273.15, 2),
    }
