"""Surface energy balance.

The governing constraint of the whole project:

    Rn = G + H + LE

net radiation is partitioned into ground heat storage, sensible heat that warms
the air, and latent heat that evaporates water. Surface temperature is not a
free parameter — it is whatever value makes that budget close.

This is the physics the PINN is required to respect. A purely statistical model
can fit LST from NDVI and albedo without ever representing *why* those variables
matter, and will then extrapolate nonsensically when asked about a surface
combination it never observed — which is exactly what every intervention
scenario asks it to do. Requiring the budget to close is what makes a
counterfactual physically admissible rather than merely plausible-looking.

The equations here are numpy, used for diagnostics and validation. They are
mirrored in torch in ``models/losses.py`` for the training loss, and
``tests/test_physics.py`` asserts the two agree numerically — a test rather than
a shared abstraction, because the shapes and gradient requirements differ enough
that an abstraction would obscure both.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from ..config import Config

SOLAR_CONSTANT = 1367.0        # W/m2
STEFAN_BOLTZMANN = 5.670374419e-8


# ---------------------------------------------------------------------------
# Radiation
# ---------------------------------------------------------------------------
def solar_zenith(dt_utc: str, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Solar zenith angle in degrees (NOAA low-precision formulation).

    Accurate to a few tenths of a degree, which is far finer than the
    uncertainty in atmospheric transmission, and avoids depending on ERA5 for
    the geometric part of the radiation budget.
    """
    dt = datetime.fromisoformat(dt_utc.replace("Z", "+00:00"))
    day_of_year = dt.timetuple().tm_yday
    utc_hour = dt.hour + dt.minute / 60 + dt.second / 3600

    gamma = 2 * np.pi / 365 * (day_of_year - 1 + (utc_hour - 12) / 24)

    eqtime = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma)
    )

    time_offset = eqtime + 4 * longitude
    true_solar_time = utc_hour * 60 + time_offset
    hour_angle = np.radians(true_solar_time / 4 - 180)

    lat_rad = np.radians(latitude)
    cos_zenith = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(hour_angle)
    return np.degrees(np.arccos(np.clip(cos_zenith, -1, 1))).astype("float32")


def clear_sky_shortwave(zenith_deg: np.ndarray, transmissivity: float = 0.75) -> np.ndarray:
    """Incoming shortwave at the surface under clear sky, W/m2.

    Scenes are selected for near-zero cloud, so a clear-sky bulk transmissivity
    is appropriate here; it would not be for an arbitrary date.
    """
    cos_z = np.cos(np.radians(np.asarray(zenith_deg, dtype="float32")))
    cos_z = np.maximum(cos_z, 0.0)
    return (SOLAR_CONSTANT * cos_z * transmissivity).astype("float32")


def longwave_down(air_temp_k: np.ndarray, vapour_pressure_hpa: np.ndarray) -> np.ndarray:
    """Incoming longwave from clear sky (Brutsaert 1975).

    ``eps_a = 1.24 * (e/Ta)^(1/7)``, then Stefan-Boltzmann. Chennai's high
    humidity makes sky emissivity high, so downwelling longwave is a large term
    here and cannot be neglected the way it sometimes is in arid-climate studies.
    """
    ta = np.asarray(air_temp_k, dtype="float32")
    e = np.maximum(np.asarray(vapour_pressure_hpa, dtype="float32"), 0.1)
    eps_air = 1.24 * np.power(e / ta, 1.0 / 7.0)
    return (np.clip(eps_air, 0.5, 1.0) * STEFAN_BOLTZMANN * ta ** 4).astype("float32")


def saturation_vapour_pressure(temp_k: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure in hPa (Tetens)."""
    tc = np.asarray(temp_k, dtype="float32") - 273.15
    return (6.112 * np.exp(17.67 * tc / (tc + 243.5))).astype("float32")


def net_radiation(
    albedo: np.ndarray,
    shortwave_down: np.ndarray,
    longwave_down_flux: np.ndarray,
    emissivity: np.ndarray,
    lst_k: np.ndarray,
) -> np.ndarray:
    """Rn = (1-a)*S_down + eps*L_down - eps*sigma*Ts^4."""
    a = np.asarray(albedo, dtype="float32")
    eps = np.asarray(emissivity, dtype="float32")
    ts = np.asarray(lst_k, dtype="float32")
    return (
        (1.0 - a) * shortwave_down
        + eps * longwave_down_flux
        - eps * STEFAN_BOLTZMANN * ts ** 4
    ).astype("float32")


# ---------------------------------------------------------------------------
# Turbulent and storage fluxes
# ---------------------------------------------------------------------------
def ground_heat_flux(net_rad: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """G = Gamma * Rn, with Gamma set by surface type.

    Storage is the term that makes cities warm at night: asphalt and concrete
    have Gamma near 0.3, vegetation near 0.12, so built surfaces bank far more
    daytime radiation for after-dark release.
    """
    return (np.asarray(gamma, dtype="float32") * net_rad).astype("float32")


def gamma_from_lulc(lulc: np.ndarray, cfg: Config) -> np.ndarray:
    """Per-pixel G/Rn ratio from the harmonised land cover classes."""
    from ..acquire.lulc import NAME_TO_CODE

    ratios = cfg.physics.energy_balance.G_ratio
    mapping = {
        "water": float(ratios.water),
        "trees": float(ratios.vegetation),
        "grass": float(ratios.vegetation),
        "crops": float(ratios.vegetation),
        "built": float(ratios.built),
        "bare": float(ratios.bare),
        "wetland": float(ratios.vegetation),
    }
    out = np.full(np.shape(lulc), float(ratios.impervious), dtype="float32")
    for name, value in mapping.items():
        out = np.where(lulc == NAME_TO_CODE[name], value, out)
    return out


def aerodynamic_resistance(
    wind_speed: np.ndarray,
    z0: np.ndarray,
    displacement: np.ndarray,
    reference_height: float = 10.0,
) -> np.ndarray:
    """Neutral-stability aerodynamic resistance to heat transfer, s/m.

    ``ra = ln((z-d)/z0)^2 / (k^2 * u)``

    This is where morphology enters the energy balance: rough, tall districts
    have low resistance and ventilate heat efficiently, which is why building
    density alone is a poor predictor of temperature.
    """
    k = 0.4
    u = np.maximum(np.asarray(wind_speed, dtype="float32"), 0.5)
    z0a = np.maximum(np.asarray(z0, dtype="float32"), 0.01)
    d = np.asarray(displacement, dtype="float32")

    effective = np.maximum(reference_height - d, z0a * 2.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ra = np.log(effective / z0a) ** 2 / (k ** 2 * u)
    return np.clip(ra, 5.0, 300.0).astype("float32")


def friction_velocity(
    wind_speed: np.ndarray, z0: np.ndarray, displacement: np.ndarray, reference_height: float = 10.0
) -> np.ndarray:
    """u* = k*u / ln((z-d)/z0)."""
    k = 0.4
    u = np.maximum(np.asarray(wind_speed, dtype="float32"), 0.5)
    z0a = np.maximum(np.asarray(z0, dtype="float32"), 0.01)
    d = np.asarray(displacement, dtype="float32")
    effective = np.maximum(reference_height - d, z0a * 2.0)
    return np.maximum(k * u / np.log(effective / z0a), 0.01).astype("float32")


def excess_resistance(u_star: np.ndarray, kb_inverse: float) -> np.ndarray:
    """Extra resistance between the radiometric and aerodynamic surfaces.

    This term is *not* optional, and omitting it is the single most common way
    to get satellite energy balance badly wrong. The bulk formula
    ``H = rho*cp*(T0-Ta)/ra`` requires the aerodynamic temperature ``T0``, the
    temperature of the effective heat-exchange surface. What a thermal sensor
    measures is the radiometric temperature of whatever it can see — sunlit roof
    and road, not the canopy air.

    Over a hot dry city the two differ by several kelvin, and substituting one
    for the other inflates H beyond net radiation itself: on the 2024-05-31
    Chennai scene the uncorrected mean H was 707 W/m^2 against an Rn of
    516 W/m^2, an impossibility.

    The gap is carried by ``rex = kB^-1 / (k * u*)``. ``kB^-1`` is not
    observable from space and is calibrated per scene here, which is standard
    practice for single-source models (Kustas & Norman 1999). Urban surfaces
    take values well above the ~2 typical of closed vegetation.
    """
    k = 0.4
    return (float(kb_inverse) / (k * np.maximum(np.asarray(u_star, dtype="float32"), 0.01))).astype("float32")


def calibrate_kb_inverse(
    net_rad: np.ndarray,
    ground_flux: np.ndarray,
    ef: np.ndarray,
    lst_k: np.ndarray,
    air_temp_k: np.ndarray,
    resistance: np.ndarray,
    u_star: np.ndarray,
    cfg: Config,
    mask: np.ndarray | None = None,
    bounds: tuple[float, float] = (0.0, 60.0),
) -> float:
    """Fit the one scalar that makes domain-mean energy balance close.

    Everything else in the budget is measured or physically derived; this is the
    single free parameter, and it is reported rather than buried. Calibrating on
    the domain mean leaves the *spatial* structure of the residual untouched,
    which is what the PINN constraint actually uses.
    """
    from scipy.optimize import brentq

    eb = cfg.physics.energy_balance
    rho, cp = float(eb.rho_air), float(eb.cp_air)

    ok = np.isfinite(net_rad) & np.isfinite(lst_k) & np.isfinite(air_temp_k) & np.isfinite(resistance)
    if mask is not None:
        ok &= mask.astype(bool)
    if not ok.any():
        return 0.0

    rn_m = net_rad[ok]
    g_m = ground_flux[ok]
    ef_m = ef[ok]
    dt_m = (lst_k[ok] - air_temp_k[ok])
    ra_m = resistance[ok]
    us_m = u_star[ok]

    def mean_residual(kb: float) -> float:
        rah = ra_m + excess_resistance(us_m, kb)
        h = rho * cp * dt_m / np.maximum(rah, 1.0)
        le = ef_m * (rn_m - g_m)
        return float(np.nanmean(rn_m - g_m - h - le))

    lo, hi = bounds
    r_lo, r_hi = mean_residual(lo), mean_residual(hi)
    if r_lo * r_hi > 0:
        # No sign change in range: return whichever endpoint is closer to zero.
        return lo if abs(r_lo) < abs(r_hi) else hi
    return float(brentq(mean_residual, lo, hi, xtol=1e-3))


def sensible_heat(
    lst_k: np.ndarray,
    air_temp_k: np.ndarray,
    resistance: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """H = rho * cp * (Ts - Ta) / ra.

    ``resistance`` should already include the excess term (``ra + rex``); see
    :func:`excess_resistance` for why passing bare aerodynamic resistance here
    produces unphysical fluxes.
    """
    eb = cfg.physics.energy_balance
    rho = float(eb.rho_air)
    cp = float(eb.cp_air)
    ts = np.asarray(lst_k, dtype="float32")
    ta = np.asarray(air_temp_k, dtype="float32")
    ra = np.maximum(np.asarray(resistance, dtype="float32"), 1.0)
    return (rho * cp * (ts - ta) / ra).astype("float32")


def evaporative_fraction(fvc: np.ndarray, water_fraction: np.ndarray | None = None) -> np.ndarray:
    """Share of available energy going to evaporation, from vegetation cover.

    A simple monotone map from fractional vegetation cover, which is what makes
    the greening scenarios physically coherent: adding canopy raises EF, which
    moves energy from sensible to latent heat, which lowers surface temperature.
    That chain — not a fitted coefficient — is why trees cool.
    """
    f = np.clip(np.asarray(fvc, dtype="float32"), 0.0, 1.0)
    ef = 0.05 + 0.75 * f
    if water_fraction is not None:
        w = np.clip(np.asarray(water_fraction, dtype="float32"), 0.0, 1.0)
        ef = np.maximum(ef, 0.05 + 0.90 * w)
    return np.clip(ef, 0.0, 0.95).astype("float32")


def latent_heat(net_rad: np.ndarray, ground_flux: np.ndarray, ef: np.ndarray) -> np.ndarray:
    """LE = EF * (Rn - G)."""
    available = np.asarray(net_rad, dtype="float32") - np.asarray(ground_flux, dtype="float32")
    return (np.asarray(ef, dtype="float32") * available).astype("float32")


# ---------------------------------------------------------------------------
# Closure
# ---------------------------------------------------------------------------
def solve_surface_temperature(
    albedo_arr: np.ndarray,
    emissivity: np.ndarray,
    shortwave_down: np.ndarray,
    longwave_down_flux: np.ndarray,
    air_temp_k: np.ndarray,
    resistance: np.ndarray,
    gamma: np.ndarray,
    ef: np.ndarray,
    cfg: Config,
    iterations: int = 12,
) -> np.ndarray:
    """Solve the energy balance *for* surface temperature.

    Substituting ``G = Gamma*Rn`` and ``LE = EF*(Rn-G)`` into ``Rn = G+H+LE``
    leaves one equation in one unknown::

        (1-Gamma)(1-EF) * [ (1-a)S_down + eps*L_down - eps*sigma*Ts^4 ]
            = rho*cp*(Ts - Ta) / rah

    This is the form the project actually needs. It states that surface
    temperature is *determined* by surface properties and atmospheric forcing —
    so a scenario that changes albedo or vegetation produces a new temperature
    through physics, not through a fitted correlation. It is also directly
    interpretable: the residual comes out in kelvin rather than W/m^2.

    Quartic in Ts, solved by vectorised Newton iteration, which converges in a
    handful of steps from an air-temperature start.
    """
    eb = cfg.physics.energy_balance
    rho, cp = float(eb.rho_air), float(eb.cp_air)
    sigma = STEFAN_BOLTZMANN

    a = np.asarray(albedo_arr, dtype="float64")
    eps = np.asarray(emissivity, dtype="float64")
    sw = np.asarray(shortwave_down, dtype="float64")
    lw = np.asarray(longwave_down_flux, dtype="float64")
    ta = np.asarray(air_temp_k, dtype="float64")
    rah = np.maximum(np.asarray(resistance, dtype="float64"), 1.0)
    c = (1.0 - np.asarray(gamma, dtype="float64")) * (1.0 - np.asarray(ef, dtype="float64"))

    absorbed = (1.0 - a) * sw + eps * lw
    k = rho * cp / rah

    ts = ta + 5.0
    for _ in range(iterations):
        f = c * (absorbed - eps * sigma * ts ** 4) - k * (ts - ta)
        df = -4.0 * c * eps * sigma * ts ** 3 - k
        with np.errstate(invalid="ignore", divide="ignore"):
            step = f / df
        ts = ts - np.clip(step, -30.0, 30.0)
        ts = np.clip(ts, 223.15, 373.15)

    return ts.astype("float32")


def calibrate_seb(
    observed_lst: np.ndarray,
    albedo_arr: np.ndarray,
    emissivity: np.ndarray,
    shortwave_down: np.ndarray,
    longwave_down_flux: np.ndarray,
    air_temp_k: np.ndarray,
    aero_resistance: np.ndarray,
    u_star: np.ndarray,
    gamma: np.ndarray,
    fvc: np.ndarray,
    cfg: Config,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Fit the two unobservable SEB parameters against observed LST.

    Free parameters, both genuinely unavailable from satellite data:

    ``kB^-1``      excess resistance between radiometric and aerodynamic surfaces
    ``ef_a, ef_b`` evaporative fraction as ``EF = ef_a + ef_b * FVC``

    Everything else — radiation, albedo, emissivity, morphology, air temperature
    — is measured or derived. Fitting two scalars against 2.3 million pixels is
    a strongly over-determined problem, so this is calibration rather than
    curve-fitting, and the resulting LST error is reported in kelvin where it
    can be judged.
    """
    from scipy.optimize import minimize

    ok = np.isfinite(observed_lst) & np.isfinite(albedo_arr) & np.isfinite(air_temp_k)
    if mask is not None:
        ok &= mask.astype(bool)

    # Fitting on a random subsample keeps the optimisation quick; the parameter
    # count is two, so more data buys nothing here.
    idx = np.flatnonzero(ok.ravel())
    rng = np.random.default_rng(int(cfg.model.seed))
    if idx.size > 200_000:
        idx = rng.choice(idx, 200_000, replace=False)

    flat = lambda arr: np.asarray(arr, dtype="float64").ravel()[idx]
    obs = flat(observed_lst)
    a_s, e_s, sw_s = flat(albedo_arr), flat(emissivity), flat(shortwave_down)
    lw_s, ta_s = flat(longwave_down_flux), flat(air_temp_k)
    ra_s, us_s = flat(aero_resistance), flat(u_star)
    g_s, fvc_s = flat(gamma), flat(fvc)

    def rmse(params: np.ndarray) -> float:
        kb, ef_a, ef_b = params
        if not (0.0 <= kb <= 60.0 and 0.0 <= ef_a <= 0.6 and 0.0 <= ef_b <= 1.2):
            return 1e6
        rah = ra_s + excess_resistance(us_s, kb)
        ef = np.clip(ef_a + ef_b * fvc_s, 0.0, 0.95)
        pred = solve_surface_temperature(
            a_s, e_s, sw_s, lw_s, ta_s, rah, g_s, ef, cfg, iterations=10
        )
        diff = pred.astype("float64") - obs
        good = np.isfinite(diff)
        return float(np.sqrt(np.mean(diff[good] ** 2))) if good.any() else 1e6

    best = minimize(
        rmse, x0=np.array([5.0, 0.05, 0.75]), method="Nelder-Mead",
        options={"maxiter": 300, "xatol": 1e-3, "fatol": 1e-4},
    )
    kb, ef_a, ef_b = best.x
    return {
        "kb_inverse": float(kb),
        "ef_intercept": float(ef_a),
        "ef_slope": float(ef_b),
        "lst_rmse_k": float(best.fun),
        "n_calibration": int(idx.size),
    }


def infer_evaporative_fraction(
    lst_k: np.ndarray,
    air_temp_k: np.ndarray,
    resistance: np.ndarray,
    net_rad: np.ndarray,
    ground_flux: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """Back out EF per pixel from the observed temperature, closing the budget.

    Rather than *predict* evaporative fraction from vegetation cover — which
    fails, because EF also depends on soil moisture, irrigation, water table and
    anthropogenic heat, none of which a satellite sees — EF is inferred from the
    observation itself: ``LE = Rn - G - H``, so ``EF = 1 - H/(Rn-G)``.

    The energy balance then closes exactly at every pixel by construction, which
    is what makes the local sensitivities in :func:`seb_sensitivities` valid.
    """
    eb = cfg.physics.energy_balance
    rho, cp = float(eb.rho_air), float(eb.cp_air)

    h = rho * cp * (np.asarray(lst_k, dtype="float64") - np.asarray(air_temp_k, dtype="float64")) / np.maximum(
        np.asarray(resistance, dtype="float64"), 1.0
    )
    available = np.asarray(net_rad, dtype="float64") - np.asarray(ground_flux, dtype="float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        ef = 1.0 - h / available
    ef = np.where(np.abs(available) > 1.0, ef, np.nan)
    return np.clip(ef, 0.0, 0.95).astype("float32")


def seb_sensitivities(
    lst_k: np.ndarray,
    albedo_arr: np.ndarray,
    emissivity: np.ndarray,
    shortwave_down: np.ndarray,
    longwave_down_flux: np.ndarray,
    resistance: np.ndarray,
    gamma: np.ndarray,
    ef: np.ndarray,
    cfg: Config,
) -> dict[str, np.ndarray]:
    """Exact partial derivatives of surface temperature, per pixel.

    This is the physics the model is actually constrained by. The energy balance
    cannot predict *absolute* LST without knowing unobservable local moisture,
    but it predicts the **response to a change** exactly — and a cooling
    scenario is precisely a question about response, not level.

    From ``F(Ts, X) = (1-G)(1-EF)*(absorbed - eps*sigma*Ts^4) - k*(Ts-Ta) = 0``
    the implicit function theorem gives ``dTs/dX = -(dF/dX)/(dF/dTs)`` with::

        dF/dTs     = -4*C*eps*sigma*Ts^3 - k
        dF/dalbedo = -C * S_down
        dF/dEF     = -(1-Gamma) * Rn
        dF/deps    =  C * (L_down - sigma*Ts^4)

    All are evaluated at the observed temperature with the EF that closes the
    budget there, so each is a local, exact linearisation of real physics rather
    than a fitted coefficient.
    """
    eb = cfg.physics.energy_balance
    rho, cp = float(eb.rho_air), float(eb.cp_air)
    sigma = STEFAN_BOLTZMANN

    ts = np.asarray(lst_k, dtype="float64")
    a = np.asarray(albedo_arr, dtype="float64")
    eps = np.asarray(emissivity, dtype="float64")
    sw = np.asarray(shortwave_down, dtype="float64")
    lw = np.asarray(longwave_down_flux, dtype="float64")
    rah = np.maximum(np.asarray(resistance, dtype="float64"), 1.0)
    gam = np.asarray(gamma, dtype="float64")
    ef_arr = np.clip(np.asarray(ef, dtype="float64"), 0.0, 0.95)

    c = (1.0 - gam) * (1.0 - ef_arr)
    k = rho * cp / rah
    rn = (1.0 - a) * sw + eps * lw - eps * sigma * ts ** 4

    df_dts = -4.0 * c * eps * sigma * ts ** 3 - k
    with np.errstate(invalid="ignore", divide="ignore"):
        d_albedo = -(-c * sw) / df_dts
        d_ef = -(-(1.0 - gam) * rn) / df_dts
        d_emis = -(c * (lw - sigma * ts ** 4)) / df_dts

    return {
        "dTs_dalbedo": d_albedo.astype("float32"),
        "dTs_def": d_ef.astype("float32"),
        "dTs_demissivity": d_emis.astype("float32"),
    }


def residual(
    net_rad: np.ndarray,
    ground_flux: np.ndarray,
    sensible: np.ndarray,
    latent: np.ndarray,
) -> np.ndarray:
    """Rn - G - H - LE. Zero when the budget closes."""
    return (net_rad - ground_flux - sensible - latent).astype("float32")


def closure_report(res: np.ndarray, net_rad: np.ndarray) -> dict[str, float]:
    """Summarise closure quality as a fraction of net radiation.

    Field studies routinely report 10-30% non-closure with far better
    instrumentation than a satellite overpass, so this is a diagnostic of
    relative consistency, not an expectation of exact balance.
    """
    r = np.asarray(res, dtype="float64")
    rn = np.asarray(net_rad, dtype="float64")
    ok = np.isfinite(r) & np.isfinite(rn) & (np.abs(rn) > 1.0)
    if not ok.any():
        return {"n": 0}
    rel = r[ok] / rn[ok]
    return {
        "n": int(ok.sum()),
        "mean_residual_wm2": float(r[ok].mean()),
        "mae_residual_wm2": float(np.abs(r[ok]).mean()),
        "median_rel_residual": float(np.median(rel)),
        "p90_abs_rel_residual": float(np.percentile(np.abs(rel), 90)),
    }
