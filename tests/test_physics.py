"""Tests that pin the physics.

These are the tests that matter most in this project. A bug in the modelling
code produces a bad number that someone will eventually notice; a bug in the
physics produces a *plausible* number that nobody notices, and every downstream
result inherits it silently. Each test below fixes a quantity that can be
checked against theory or an independent computation rather than against a
previous run of this same code.
"""

from __future__ import annotations

import numpy as np
import pytest

from uhi.config import load_config
from uhi.grid import Grid
from uhi.physics import emissivity as em
from uhi.physics import energy_balance as eb
from uhi.physics import rte


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def grid(cfg):
    return Grid.from_config(cfg)


# ---------------------------------------------------------------------------
# Planck
# ---------------------------------------------------------------------------
def test_planck_round_trip(cfg):
    """Forward then inverse Planck must return the original temperature."""
    k1 = float(cfg.landsat.planck.K1)
    k2 = float(cfg.landsat.planck.K2)
    temperatures = np.array([273.15, 300.0, 320.0, 345.0, 360.0])

    radiance = rte.planck_radiance(temperatures, k1, k2)
    recovered = rte.planck_inverse(radiance, k1, k2)

    np.testing.assert_allclose(recovered, temperatures, rtol=1e-4)


def test_planck_is_monotonic(cfg):
    """Hotter surfaces must radiate more. Guards against a sign or constant slip."""
    k1, k2 = float(cfg.landsat.planck.K1), float(cfg.landsat.planck.K2)
    temps = np.linspace(280, 350, 40)
    radiance = rte.planck_radiance(temps, k1, k2)
    assert np.all(np.diff(radiance) > 0)


def test_planck_inverse_rejects_nonphysical():
    """Zero or negative radiance is impossible and must yield NaN, not a number."""
    out = rte.planck_inverse(np.array([-1.0, 0.0, 5.0]), 774.8853, 1321.0789)
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert np.isfinite(out[2])


# ---------------------------------------------------------------------------
# Radiative transfer
# ---------------------------------------------------------------------------
def test_rte_against_hand_computed_pixel(cfg):
    """Reproduce a pixel computed independently by hand.

    Values are the median of the 2024-05-31 Chennai scene. The expected result
    was derived analytically, outside this code path, so the test cannot pass by
    agreeing with its own bug.
    """
    trad, urad, drad = 10.1050, 5.1840, 2.2410
    atran, emis = 0.3989, 0.9735

    expected_radiance = (trad - urad - atran * (1 - emis) * drad) / (atran * emis)
    assert expected_radiance == pytest.approx(12.6112, abs=1e-3)

    lst = rte.retrieve_lst(
        *[np.array([v]) for v in (trad, urad, drad, atran, emis)], cfg
    )
    assert float(lst[0]) == pytest.approx(319.543, abs=0.01)


def test_rte_agrees_with_shipped_product_on_synthetic_data(cfg):
    """Invert a synthetic scene and recover the temperature it was built from."""
    k1, k2 = float(cfg.landsat.planck.K1), float(cfg.landsat.planck.K2)
    ts_true = np.array([300.0, 315.0, 330.0, 345.0])
    emis = np.array([0.96, 0.97, 0.98, 0.94])
    atran = np.full(4, 0.42)
    urad = np.full(4, 5.18)
    drad = np.full(4, 2.24)

    # Forward model, then invert.
    b_surface = rte.planck_radiance(ts_true, k1, k2)
    trad = (emis * b_surface + (1 - emis) * drad) * atran + urad

    recovered = rte.retrieve_lst(trad, urad, drad, atran, emis, cfg)
    np.testing.assert_allclose(recovered, ts_true, atol=0.05)


def test_emissivity_sensitivity_is_positive(cfg):
    """A wrong emissivity must change LST; the magnitude is a reported uncertainty."""
    args = [np.array([10.105]), np.array([5.184]), np.array([2.241]), np.array([0.3989])]
    sensitivity = rte.emissivity_sensitivity(*args, np.array([0.97]), cfg, delta=0.01)
    assert 0.1 < float(sensitivity[0]) < 3.0


# ---------------------------------------------------------------------------
# Emissivity
# ---------------------------------------------------------------------------
def test_fvc_endpoints(cfg):
    """FVC must be 0 at bare-soil NDVI and 1 at full-canopy NDVI."""
    e = cfg.physics.emissivity
    soil, veg = float(e.ndvi_soil), float(e.ndvi_veg)
    fvc = em.fractional_vegetation_cover(np.array([soil, veg, (soil + veg) / 2]), soil, veg)
    assert fvc[0] == pytest.approx(0.0, abs=1e-6)
    assert fvc[1] == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < fvc[2] < 1.0


def test_emissivity_ordering(cfg):
    """Vegetation must be more emissive than bare soil, water most of all."""
    ndvi = np.array([-0.3, 0.10, 0.45, 0.80])
    eps = em.emissivity_from_ndvi(ndvi, cfg)
    assert eps[0] > eps[1]        # water beats bare soil
    assert eps[3] > eps[1]        # canopy beats bare soil
    assert np.all((eps >= 0.9) & (eps <= 1.0))


def test_ndvi_bounds():
    nir = np.array([0.3, 0.0, 0.5])
    red = np.array([0.1, 0.4, 0.0])
    out = em.ndvi(nir, red)
    assert np.all((out >= -1.0) & (out <= 1.0))


# ---------------------------------------------------------------------------
# Energy balance
# ---------------------------------------------------------------------------
def test_seb_solver_round_trip(cfg):
    """Build a closed budget, then check the solver recovers its temperature."""
    sigma = eb.STEFAN_BOLTZMANN
    rho, cp = float(cfg.physics.energy_balance.rho_air), float(cfg.physics.energy_balance.cp_air)

    ts_true = np.array([320.0])
    ta = np.array([309.0])
    albedo = np.array([0.18])
    emis = np.array([0.96])
    sw, lw = np.array([760.0]), np.array([464.0])
    rah, gamma = np.array([80.0]), np.array([0.30])

    rn = (1 - albedo) * sw + emis * lw - emis * sigma * ts_true ** 4
    g = gamma * rn
    h = rho * cp * (ts_true - ta) / rah
    ef = (rn - g - h) / (rn - g)

    recovered = eb.solve_surface_temperature(albedo, emis, sw, lw, ta, rah, gamma, ef, cfg)
    assert float(recovered[0]) == pytest.approx(320.0, abs=1e-3)


def test_seb_sensitivities_match_finite_difference(cfg):
    """The analytic partials must agree with a numerical derivative.

    This is the load-bearing test for decision D5: these derivatives are the
    physics the network is trained against, so an error here would propagate
    into every intervention estimate while still looking entirely reasonable.
    """
    albedo = np.array([0.20])
    emis = np.array([0.96])
    sw, lw = np.array([760.0]), np.array([464.0])
    ta, rah, gamma = np.array([309.0]), np.array([80.0]), np.array([0.30])
    ef = np.array([0.40])

    ts = eb.solve_surface_temperature(albedo, emis, sw, lw, ta, rah, gamma, ef, cfg)
    analytic = eb.seb_sensitivities(ts, albedo, emis, sw, lw, rah, gamma, ef, cfg)

    step = 1e-4
    ts_hi = eb.solve_surface_temperature(albedo + step, emis, sw, lw, ta, rah, gamma, ef, cfg)
    ts_lo = eb.solve_surface_temperature(albedo - step, emis, sw, lw, ta, rah, gamma, ef, cfg)
    numeric_albedo = float((ts_hi - ts_lo)[0] / (2 * step))
    assert float(analytic["dTs_dalbedo"][0]) == pytest.approx(numeric_albedo, rel=0.02)

    ts_hi = eb.solve_surface_temperature(albedo, emis, sw, lw, ta, rah, gamma, ef + step, cfg)
    ts_lo = eb.solve_surface_temperature(albedo, emis, sw, lw, ta, rah, gamma, ef - step, cfg)
    numeric_ef = float((ts_hi - ts_lo)[0] / (2 * step))
    assert float(analytic["dTs_def"][0]) == pytest.approx(numeric_ef, rel=0.02)


def test_cooling_levers_have_correct_sign(cfg):
    """Raising albedo or evaporative fraction must cool the surface."""
    args = (np.array([0.96]), np.array([760.0]), np.array([464.0]),
            np.array([309.0]), np.array([80.0]), np.array([0.30]))
    base = eb.solve_surface_temperature(np.array([0.20]), *args, np.array([0.40]), cfg)
    brighter = eb.solve_surface_temperature(np.array([0.60]), *args, np.array([0.40]), cfg)
    wetter = eb.solve_surface_temperature(np.array([0.20]), *args, np.array([0.70]), cfg)

    assert float(brighter[0]) < float(base[0]) - 1.0
    assert float(wetter[0]) < float(base[0]) - 1.0


def test_aerodynamic_resistance_decreases_with_wind(cfg):
    """Windier conditions must ventilate heat more efficiently."""
    z0 = np.array([0.5, 0.5])
    d = np.array([2.0, 2.0])
    ra = eb.aerodynamic_resistance(np.array([1.0, 8.0]), z0, d)
    assert ra[0] > ra[1]


def test_excess_resistance_reduces_sensible_heat(cfg):
    """The kB^-1 correction must lower H — the bug it was introduced to fix."""
    u_star = np.array([0.3])
    ra = np.array([50.0])
    rah = ra + eb.excess_resistance(u_star, 4.19)
    lst, ta = np.array([320.0]), np.array([309.0])
    h_uncorrected = eb.sensible_heat(lst, ta, ra, cfg)
    h_corrected = eb.sensible_heat(lst, ta, rah, cfg)
    assert float(h_corrected[0]) < float(h_uncorrected[0])


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------
def test_grid_is_square_and_aligned(grid):
    """Pixels must be square and the origin snapped to the resolution."""
    assert grid.resolution == pytest.approx(30.0)
    left, bottom, right, top = grid.bounds
    assert (right - left) == pytest.approx(grid.width * 30.0)
    assert (top - bottom) == pytest.approx(grid.height * 30.0)
    assert left % 30 == pytest.approx(0.0)
    assert top % 30 == pytest.approx(0.0)


def test_grid_covers_configured_aoi(cfg, grid):
    """The projected grid must contain the requested WGS84 bounds."""
    west, south, east, north = cfg.bbox
    gw, gs, ge, gn = grid.bounds_wgs84
    assert gw <= west + 1e-6 and gs <= south + 1e-6
    assert ge >= east - 1e-6 and gn >= north - 1e-6


def test_lonlat_matches_grid_shape(grid):
    lon, lat = grid.lonlat()
    assert lon.shape == grid.shape and lat.shape == grid.shape
    assert 79.0 < float(np.nanmean(lon)) < 81.5
    assert 12.0 < float(np.nanmean(lat)) < 14.0
