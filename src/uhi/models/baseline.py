"""Gradient-boosted baseline and SHAP driver attribution.

Two jobs.

**A baseline the PINN must beat.** Physics-informed machinery is only worth its
complexity if it earns its place, so LightGBM is trained on the identical
features and validated identically. If the constrained model cannot match it on
spatial-block CV, the constraints are costing more than they deliver and that
should be visible rather than hidden.

**Driver attribution.** SHAP values answer the second objective of the brief —
quantifying which factors drive urban heating. They are reported globally *and
stratified*, because a single global ranking is misleading in Chennai: the sea
breeze imposes a strong coastal gradient (see ``features/geography.py``), so a
driver that dominates 2 km from the shore may be irrelevant 20 km inland.
Reporting one number per driver would average those into something true of
nowhere.

Note on interpretation: SHAP explains *the model*, not the world. It measures
association in observational data and cannot license causal claims about
interventions. Causal statements in this project rest on the physics-constrained
counterfactuals in ``scenarios/``, never on these values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .pinn import feature_columns

DEFAULT_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 0,
}


def train(
    df: pd.DataFrame,
    cfg,
    columns: list[str] | None = None,
    num_round: int = 600,
    valid_df: pd.DataFrame | None = None,
    log=print,
):
    """Fit a LightGBM regressor on the LST target."""
    import lightgbm as lgb

    columns = columns or feature_columns(df)
    params = {**DEFAULT_PARAMS, "seed": int(cfg.model.seed)}

    train_set = lgb.Dataset(df[columns].to_numpy("float32"), label=df["lst"].to_numpy("float32"))
    valid_sets = [train_set]
    if valid_df is not None and len(valid_df):
        valid_sets.append(
            lgb.Dataset(valid_df[columns].to_numpy("float32"),
                        label=valid_df["lst"].to_numpy("float32"), reference=train_set)
        )

    booster = lgb.train(params, train_set, num_boost_round=num_round, valid_sets=valid_sets)
    log(f"[baseline] trained on {len(df):,} rows, {len(columns)} features")
    return booster, columns


def predict(booster, df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return booster.predict(df[columns].to_numpy("float32")).astype("float32")


def shap_values(
    booster, df: pd.DataFrame, columns: list[str], sample: int = 50_000, seed: int = 42
) -> tuple[np.ndarray, pd.DataFrame]:
    """SHAP values on a subsample, returned with the rows they explain."""
    import shap

    subset = df.sample(min(len(df), sample), random_state=seed)
    explainer = shap.TreeExplainer(booster)
    values = explainer.shap_values(subset[columns].to_numpy("float32"))
    return np.asarray(values), subset


def importance(values: np.ndarray, columns: list[str], top: int | None = None) -> pd.DataFrame:
    """Mean absolute SHAP per feature, in kelvin."""
    mean_abs = np.abs(values).mean(axis=0)
    frame = pd.DataFrame({"feature": columns, "mean_abs_shap_k": mean_abs})
    frame = frame.sort_values("mean_abs_shap_k", ascending=False).reset_index(drop=True)
    return frame.head(top) if top else frame


def grouped_importance(values: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Aggregate SHAP into interpretable driver families.

    Individual features are heavily collinear — ``lambda_p``, ``built_frac`` and
    ``volume_density`` all describe building density — so per-feature importance
    splits one physical driver across several rows and understates it. Grouping
    restores the comparison the brief actually asks for.
    """
    families = {
        "vegetation": ("ndvi", "fvc", "savi", "tree_frac", "grass_frac", "crops_frac", "wetland_frac"),
        "albedo_radiative": ("albedo", "emissivity"),
        "built_surface": ("ndbi", "ui", "bsi", "built_frac", "impervious_frac", "road_frac", "bare_frac"),
        "urban_morphology": ("lambda_p", "lambda_f", "building_height", "svf", "aspect_ratio",
                             "roughness_z0", "displacement_height", "volume_density"),
        "water_proximity": ("ndwi", "mndwi", "water_frac", "distance_to_water", "log_distance_to_water"),
        "coastal_gradient": ("distance_to_coast", "log_distance_to_coast"),
        "meteorology": ("air_temperature", "vapour_pressure", "relative_humidity", "wind_speed",
                        "shortwave_down", "longwave_down", "dew_point", "aero_resistance"),
        "terrain_location": ("elevation", "slope", "distance_to_center", "gamma", "lulc_agreement"),
    }

    mean_abs = np.abs(values).mean(axis=0)
    lookup = dict(zip(columns, mean_abs))
    rows = []
    claimed: set[str] = set()
    for family, prefixes in families.items():
        total = 0.0
        for name, value in lookup.items():
            base = name.split("_r")[0] if "_r" in name else name
            if name in prefixes or base in prefixes:
                total += value
                claimed.add(name)
        rows.append({"driver_family": family, "mean_abs_shap_k": total})

    leftover = sum(v for k, v in lookup.items() if k not in claimed)
    if leftover > 0:
        rows.append({"driver_family": "other", "mean_abs_shap_k": leftover})

    frame = pd.DataFrame(rows).sort_values("mean_abs_shap_k", ascending=False).reset_index(drop=True)
    frame["share_pct"] = (frame["mean_abs_shap_k"] / frame["mean_abs_shap_k"].sum() * 100).round(1)
    return frame


def stratified_importance(
    values: np.ndarray, subset: pd.DataFrame, columns: list[str], by: str, bins: list[float],
    labels: list[str],
) -> pd.DataFrame:
    """Driver-family importance within strata of a covariate.

    Used with ``distance_to_coast`` to expose how the ranking of drivers changes
    between the sea-breeze-cooled shoreline and the inland interior.
    """
    strata = pd.cut(subset[by], bins=bins, labels=labels, include_lowest=True)
    frames = []
    for label in labels:
        sel = (strata == label).to_numpy()
        if sel.sum() < 500:
            continue
        grouped = grouped_importance(values[sel], columns)
        grouped[by] = label
        grouped["n"] = int(sel.sum())
        frames.append(grouped)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
