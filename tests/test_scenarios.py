"""Tests for intervention application and allocation.

The scenario engine is where a silent bug is most dangerous: it produces a
number in degrees Celsius that looks entirely reasonable and that someone might
spend money on. These tests fix the behaviours that a plausible-looking result
would not reveal — coverage mixing, feasibility masking, and the co-variation
that makes tree planting physically coherent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uhi.acquire.lulc import NAME_TO_CODE
from uhi.config import load_config
from uhi.scenarios import interventions as iv
from uhi.scenarios import optimize as opt


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture
def frame():
    """A small synthetic feature table spanning several land-cover classes."""
    n = 400
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "lulc_class": np.repeat(
            [NAME_TO_CODE["built"], NAME_TO_CODE["trees"],
             NAME_TO_CODE["grass"], NAME_TO_CODE["water"]], n // 4
        ).astype("float32"),
        "built_frac": np.repeat([0.6, 0.02, 0.05, 0.0], n // 4).astype("float32"),
        "albedo": np.full(n, 0.18, dtype="float32"),
        "emissivity": np.full(n, 0.95, dtype="float32"),
        "ndvi": np.repeat([0.20, 0.70, 0.40, -0.2], n // 4).astype("float32"),
        "fvc": np.repeat([0.05, 0.85, 0.30, 0.0], n // 4).astype("float32"),
        "ndwi": np.full(n, -0.2, dtype="float32"),
        "svf": np.full(n, 0.75, dtype="float32"),
        "tree_frac": np.repeat([0.05, 0.80, 0.10, 0.0], n // 4).astype("float32"),
        "grass_frac": np.full(n, 0.1, dtype="float32"),
        "water_frac": np.repeat([0.0, 0.0, 0.0, 1.0], n // 4).astype("float32"),
        "impervious_frac": np.repeat([0.6, 0.02, 0.05, 0.0], n // 4).astype("float32"),
        "population": rng.uniform(0, 200, n).astype("float32"),
        "building_height": np.repeat([9.0, 0.0, 0.0, 0.0], n // 4).astype("float32"),
        "lst": rng.uniform(315, 325, n).astype("float32"),
        "row": np.arange(n, dtype="int32"),
        "col": np.arange(n, dtype="int32"),
        "x": rng.uniform(400000, 430000, n),
        "y": rng.uniform(1420000, 1470000, n),
    })


# ---------------------------------------------------------------------------
# Feature perturbation
# ---------------------------------------------------------------------------
def test_cool_roof_only_touches_built_land(cfg, frame):
    """Feasibility masking must keep roofs off water and vegetation."""
    result = iv.apply(frame, "cool_roof", cfg)
    treated_classes = set(frame.loc[result.treated, "lulc_class"].unique())
    assert treated_classes <= {float(NAME_TO_CODE["built"])}
    assert result.treated.sum() > 0


def test_cool_roof_raises_albedo_by_coverage_not_fully(cfg, frame):
    """A cool roof covers ~70% of roof area, so the pixel mean must reflect that.

    Applying the full property change to the whole pixel is the single easiest
    way to inflate every downstream cooling estimate.
    """
    spec = cfg.interventions["cool_roof"]
    coverage = float(spec.coverage)
    target = float(spec.feature_deltas.albedo["value"])

    result = iv.apply(frame, "cool_roof", cfg)
    treated = result.treated
    before = float(frame.loc[treated, "albedo"].iloc[0])
    after = float(result.features.loc[treated, "albedo"].iloc[0])

    expected = before * (1 - coverage) + max(before, target) * coverage
    assert after == pytest.approx(expected, rel=1e-5)
    assert before < after < target


def test_street_trees_lower_albedo(cfg, frame):
    """Canopy is darker than the pavement it shades.

    This is the co-variation a single-feature model gets backwards: cooling comes
    from transpiration and shade *in spite of* a reduced albedo.
    """
    result = iv.apply(frame, "street_trees", cfg)
    treated = result.treated
    assert treated.sum() > 0
    delta_albedo = (result.features.loc[treated, "albedo"]
                    - frame.loc[treated, "albedo"]).mean()
    delta_ndvi = (result.features.loc[treated, "ndvi"]
                  - frame.loc[treated, "ndvi"]).mean()
    assert delta_albedo < 0
    assert delta_ndvi > 0


def test_street_trees_lower_sky_view_factor(cfg, frame):
    result = iv.apply(frame, "street_trees", cfg)
    treated = result.treated
    delta_svf = (result.features.loc[treated, "svf"] - frame.loc[treated, "svf"]).mean()
    assert delta_svf < 0


def test_fvc_stays_consistent_with_ndvi(cfg, frame):
    """Derived features must not drift out of step with what changed."""
    from uhi.physics import emissivity as em

    result = iv.apply(frame, "urban_park", cfg)
    e = cfg.physics.emissivity
    expected = em.fractional_vegetation_cover(
        result.features["ndvi"].to_numpy("float32"),
        float(e.ndvi_soil), float(e.ndvi_veg),
    )
    np.testing.assert_allclose(result.features["fvc"].to_numpy(), expected, atol=1e-5)


def test_uncertainty_endpoints_differ(cfg, frame):
    """Low and high brackets must actually propagate, or the bounds are theatre."""
    low = iv.apply(frame, "cool_roof", cfg, uncertainty="low")
    high = iv.apply(frame, "cool_roof", cfg, uncertainty="high")
    treated = low.treated
    assert (low.features.loc[treated, "albedo"] < high.features.loc[treated, "albedo"]).all()


def test_unknown_feature_fails_loudly(cfg, frame):
    """A typo in the catalogue must raise, not silently do nothing."""
    broken = dict(cfg.interventions["cool_roof"])
    broken["feature_deltas"] = {"nonexistent_feature": {"mode": "set", "value": 1.0}}
    cfg_copy = load_config()
    cfg_copy["interventions"]["_test"] = broken
    with pytest.raises(KeyError):
        iv.apply(frame, "_test", cfg_copy)


def test_features_stay_in_physical_bounds(cfg, frame):
    for name in cfg.get("interventions", {}):
        result = iv.apply(frame, name, cfg)
        out = result.features
        assert out["albedo"].between(0.0, 0.9).all(), name
        assert out["fvc"].between(0.0, 1.0).all(), name
        assert out["svf"].between(0.0, 1.0).all(), name
        assert out["emissivity"].between(0.9, 1.0).all(), name


def test_bundle_applies_every_component(cfg, frame):
    result = iv.apply_bundle(frame, "cool_city_lite", cfg)
    assert result.treated.sum() > 0
    assert result.cost_inr > 0


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------
def _candidates(frame, rng_seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(rng_seed)
    n = 200
    return pd.DataFrame({
        "zone": np.arange(n),
        "intervention": "cool_roof",
        "n_pixels": 100,
        "mean_delta_lst_c": -rng.uniform(0.5, 4.0, n),
        "benefit": rng.uniform(1, 100, n),
        "cost_inr": rng.uniform(1e6, 5e6, n),
        "population": rng.uniform(0, 5000, n),
        "x": rng.uniform(400000, 430000, n),
        "y": rng.uniform(1420000, 1470000, n),
        "mean_lst": rng.uniform(315, 325, n),
        "area_km2": 0.09,
        "person_degrees": rng.uniform(1, 5000, n),
    }).assign(benefit_per_rupee=lambda d: d["benefit"] / d["cost_inr"])


def test_greedy_respects_budget(cfg, frame):
    candidates = _candidates(frame)
    budget = 2e7
    allocation = opt.greedy_allocate(candidates, budget, cfg)
    assert allocation.total_cost_inr <= budget


def test_greedy_beats_random(cfg, frame):
    """Acceptance gate 5, on synthetic data where the answer is known."""
    candidates = _candidates(frame)
    budget = 3e7
    greedy = opt.greedy_allocate(candidates, budget, cfg)
    random = opt.random_allocate(candidates, budget, seed=1)
    greedy_benefit = greedy.selection["benefit"].sum()
    random_benefit = random.selection["benefit"].sum()
    assert greedy_benefit > random_benefit


def test_one_intervention_per_zone(cfg, frame):
    candidates = _candidates(frame)
    allocation = opt.greedy_allocate(candidates, 5e7, cfg)
    assert allocation.selection["zone"].is_unique


def test_equity_weight_favours_dense_low_green(cfg, frame):
    """The weight must rise with population and fall with vegetation."""
    weights = opt.equity_weight(frame)
    assert np.all(np.isfinite(weights))
    dense = frame["population"] > frame["population"].median()
    assert weights[dense.to_numpy()].mean() > weights[(~dense).to_numpy()].mean()


def test_zone_assignment_is_spatial(frame):
    zones = opt.assign_zones(frame, zone_size_m=1000.0)
    assert len(np.unique(zones)) > 1
    assert len(zones) == len(frame)
