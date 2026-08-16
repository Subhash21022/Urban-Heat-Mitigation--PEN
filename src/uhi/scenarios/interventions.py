"""Apply cooling interventions as physically coherent feature perturbations.

The governing principle, and the reason this module exists rather than a few
lines inline: an intervention changes *several* surface properties at once, and
the ones it changes are not always the ones intuition suggests.

Planting street trees raises NDVI and fractional vegetation cover, raises
evapotranspiration, lowers sky view factor — and *lowers* albedo, because a
canopy is darker than the pavement it shades. A model handed only "NDVI went up"
would miss that the surface also got darker, and would overstate the cooling. A
model handed only "albedo went down" would predict warming. Only the coupled
change is meaningful, so the co-variation is declared explicitly in
``config/interventions.yaml`` and applied atomically here.

Areal mixing matters too. A cool roof covers perhaps 70% of the roof area of a
built pixel, and roofs are only part of that pixel. Applying the full property
change to the whole pixel would inflate every result, so each change is mixed
by its coverage fraction:

    new = old * (1 - coverage) + target * coverage
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..acquire.lulc import NAME_TO_CODE
from ..config import Config
from ..physics import emissivity as em

#: Which uncertainty endpoint to use when applying a delta.
UNCERTAINTY_MODES = ("low", "mid", "high")


@dataclass
class InterventionResult:
    """A counterfactual feature table plus the mask of what was treated."""

    name: str
    features: pd.DataFrame
    treated: np.ndarray
    treated_area_m2: float
    cost_inr: float


def _resolve_value(spec: dict, uncertainty: str) -> float:
    """Pick the point value or an uncertainty endpoint for one feature delta."""
    value = float(spec["value"])
    if uncertainty == "mid" or "uncertainty" not in spec:
        return value
    low, high = spec["uncertainty"]
    return float(low if uncertainty == "low" else high)


def _apply_mode(current: np.ndarray, mode: str, value: float, coverage: float) -> np.ndarray:
    """Apply one feature change, mixed by the treated area fraction."""
    old = np.asarray(current, dtype="float32")
    cov = float(np.clip(coverage, 0.0, 1.0))

    if mode == "set":
        target = np.full_like(old, value)
    elif mode == "set_min":
        target = np.maximum(old, value)
    elif mode == "set_max":
        target = np.minimum(old, value)
    elif mode == "delta":
        # A delta is already an increment, so scale it directly rather than
        # mixing towards an absolute target.
        return (old + value * cov).astype("float32")
    elif mode == "scale":
        target = old * value
    else:
        raise ValueError(f"unknown intervention mode {mode!r}")

    return (old * (1.0 - cov) + target * cov).astype("float32")


def applicable_mask(df: pd.DataFrame, spec, cfg: Config) -> np.ndarray:
    """Rows where an intervention is physically possible.

    Feasibility is enforced before anything else so the optimiser can never
    propose trees on open water or a cool roof on a vacant plot — constraints
    that would otherwise surface only as an implausible result.
    """
    mask = np.ones(len(df), dtype=bool)

    if "lulc_class" in df.columns:
        allowed = {NAME_TO_CODE[n] for n in spec.get("applicable_to", []) if n in NAME_TO_CODE}
        if allowed:
            mask &= df["lulc_class"].isin(allowed).to_numpy()

        excluded = {NAME_TO_CODE[n] for n in spec.get("excludes", []) if n in NAME_TO_CODE}
        if excluded:
            mask &= ~df["lulc_class"].isin(excluded).to_numpy()

    requires = spec.get("requires", {}) or {}
    if "min_built_frac" in requires and "built_frac" in df.columns:
        mask &= df["built_frac"].to_numpy() >= float(requires["min_built_frac"])
    if "max_built_frac" in requires and "built_frac" in df.columns:
        mask &= df["built_frac"].to_numpy() <= float(requires["max_built_frac"])

    # Never "improve" an asset the city already has — that would double-count
    # cooling that already exists.
    protected = cfg.get("feasibility", {}).get("protected_classes", []) or []
    for rule in protected:
        blocked = rule.get("block", [])
        if spec.get("_key") in blocked and "lulc_class" in df.columns:
            code = NAME_TO_CODE.get(rule.get("class"))
            if code is not None:
                mask &= df["lulc_class"].to_numpy() != code

    return mask


def _enforce_consistency(df: pd.DataFrame, cfg: Config, changed: set[str]) -> None:
    """Keep deterministically derived features in step with what changed.

    Fractional vegetation cover is a fixed function of NDVI, so letting the two
    disagree would feed the model a surface that cannot exist.
    """
    if "ndvi" in changed and "fvc" in df.columns:
        e = cfg.physics.emissivity
        df["fvc"] = em.fractional_vegetation_cover(
            df["ndvi"].to_numpy("float32"), float(e.ndvi_soil), float(e.ndvi_veg)
        )

    for column, lower, upper in (
        ("albedo", 0.0, 0.9), ("emissivity", 0.9, 1.0), ("ndvi", -1.0, 1.0),
        ("fvc", 0.0, 1.0), ("svf", 0.0, 1.0), ("ndwi", -1.0, 1.0),
        ("tree_frac", 0.0, 1.0), ("grass_frac", 0.0, 1.0), ("water_frac", 0.0, 1.0),
        ("built_frac", 0.0, 1.0), ("impervious_frac", 0.0, 1.0),
    ):
        if column in df.columns:
            df[column] = df[column].clip(lower, upper)


def apply(
    df: pd.DataFrame,
    name: str,
    cfg: Config,
    uncertainty: str = "mid",
    mask: np.ndarray | None = None,
    pixel_area_m2: float = 900.0,
) -> InterventionResult:
    """Return a counterfactual feature table with one intervention applied."""
    catalogue = cfg.get("interventions", {})
    if name not in catalogue:
        raise KeyError(f"unknown intervention {name!r}; have {sorted(catalogue)}")
    spec = dict(catalogue[name])
    spec["_key"] = name

    feasible = applicable_mask(df, spec, cfg)
    if mask is not None:
        feasible &= np.asarray(mask, dtype=bool)

    out = df.copy()
    coverage = float(spec.get("coverage", 1.0))
    changed: set[str] = set()

    for feature, delta_spec in (spec.get("feature_deltas", {}) or {}).items():
        if feature not in out.columns:
            # Loud rather than silent: a typo here would otherwise produce a
            # scenario that quietly does nothing.
            raise KeyError(
                f"intervention {name!r} targets unknown feature {feature!r}; "
                f"available: {sorted(c for c in out.columns if c.endswith('_frac')) [:6]}..."
            )
        value = _resolve_value(dict(delta_spec), uncertainty)
        current = out.loc[feasible, feature].to_numpy("float32")
        out.loc[feasible, feature] = _apply_mode(
            current, str(delta_spec["mode"]), value, coverage
        )
        changed.add(feature)

    _enforce_consistency(out, cfg, changed)

    treated_area = float(feasible.sum()) * pixel_area_m2 * coverage
    cost = treated_area * float(spec.get("cost_per_m2_inr", 0.0))

    return InterventionResult(
        name=name,
        features=out,
        treated=feasible,
        treated_area_m2=treated_area,
        cost_inr=cost,
    )


def apply_bundle(
    df: pd.DataFrame, bundle: str, cfg: Config, uncertainty: str = "mid"
) -> InterventionResult:
    """Apply every component of a named bundle in sequence.

    Components are applied to the running result, so a pixel that receives both
    a cool roof and street trees carries both changes — which is the realistic
    case, since real programmes deploy several measures together.
    """
    bundles = cfg.get("bundles", {})
    if bundle not in bundles:
        raise KeyError(f"unknown bundle {bundle!r}; have {sorted(bundles)}")

    components = list(bundles[bundle]["components"])
    current = df
    treated = np.zeros(len(df), dtype=bool)
    total_area = 0.0
    total_cost = 0.0

    for component in components:
        result = apply(current, component, cfg, uncertainty=uncertainty)
        current = result.features
        treated |= result.treated
        total_area += result.treated_area_m2
        total_cost += result.cost_inr

    return InterventionResult(
        name=bundle,
        features=current,
        treated=treated,
        treated_area_m2=total_area,
        cost_inr=total_cost,
    )


def catalogue_summary(cfg: Config) -> pd.DataFrame:
    """Tabulate the intervention catalogue for the report."""
    rows = []
    for key, spec in cfg.get("interventions", {}).items():
        expected = spec.get("expected_delta_lst_c", [np.nan, np.nan])
        rows.append({
            "intervention": key,
            "name": spec.get("name", key),
            "cost_inr_per_m2": spec.get("cost_per_m2_inr"),
            "coverage": spec.get("coverage"),
            "lifetime_years": spec.get("lifetime_years"),
            "literature_delta_lst_c": f"{expected[0]} to {expected[1]}",
            "features_changed": ", ".join(sorted((spec.get("feature_deltas") or {}).keys())),
        })
    return pd.DataFrame(rows)
