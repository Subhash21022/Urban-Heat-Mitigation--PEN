"""Validation strategies.

The default in most geospatial ML is a random train/test split, and on gridded
data it is close to meaningless. Neighbouring 30 m pixels are strongly
autocorrelated — they share buildings, trees and shadows — so a random split
places near-duplicates of nearly every test pixel in the training set. The model
is scored on interpolation between points it has already seen, and the resulting
R² is an artefact of pixel size rather than a measure of skill.

Spatial block cross-validation holds out contiguous tiles instead, forcing
genuine spatial extrapolation. Both are computed and reported side by side,
because the *gap* between them is the honest statement of how much of the
apparent performance was autocorrelation.

Leave-one-date-out answers the separate question of whether the model transfers
across atmospheric conditions, which is what a scenario run on a future hot day
implicitly assumes.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd


def spatial_blocks(df: pd.DataFrame, block_size_m: float) -> np.ndarray:
    """Assign every row to a square spatial block, returning integer block ids."""
    bx = np.floor(df["x"].to_numpy() / block_size_m).astype("int64")
    by = np.floor(df["y"].to_numpy() / block_size_m).astype("int64")
    # Cantor-style pairing into a single id.
    return (bx - bx.min()) * (by.max() - by.min() + 1) + (by - by.min())


def spatial_block_folds(
    df: pd.DataFrame, block_size_m: float = 3000.0, n_folds: int = 5, seed: int = 42
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train_mask, test_mask)`` with whole blocks held out."""
    blocks = spatial_blocks(df, block_size_m)
    unique = np.unique(blocks)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    chunks = np.array_split(unique, n_folds)

    for held in chunks:
        test = np.isin(blocks, held)
        yield ~test, test


def random_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train_mask, test_mask)`` with rows assigned at random."""
    rng = np.random.default_rng(seed)
    assignment = rng.integers(0, n_folds, size=len(df))
    for fold in range(n_folds):
        test = assignment == fold
        yield ~test, test


def date_folds(df: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray, str]]:
    """Leave-one-date-out: tests transfer to unseen atmospheric conditions."""
    dates = df["date"].to_numpy()
    for date in sorted(pd.unique(dates)):
        test = dates == date
        yield ~test, test, str(date)


def block_summary(df: pd.DataFrame, block_size_m: float = 3000.0) -> dict:
    """Describe the blocking, so the split can be sanity-checked."""
    blocks = spatial_blocks(df, block_size_m)
    counts = pd.Series(blocks).value_counts()
    return {
        "n_blocks": int(counts.size),
        "block_size_m": block_size_m,
        "median_rows_per_block": int(counts.median()),
        "min_rows_per_block": int(counts.min()),
        "max_rows_per_block": int(counts.max()),
    }


def compare_strategies(
    df: pd.DataFrame,
    fit_predict,
    cfg,
    log=print,
) -> dict:
    """Run random and spatial-block CV with the same estimator and compare.

    ``fit_predict(train_df, test_df) -> predictions`` keeps this agnostic to the
    model, so the LightGBM baseline and the PINN are judged identically.
    """
    validation = cfg.model.validation
    block_size = float(validation.spatial_block_size_m)
    n_folds = int(validation.n_folds)
    seed = int(cfg.model.seed)
    results: dict[str, dict] = {}

    for name, folds in (
        ("random", random_folds(df, n_folds, seed)),
        ("spatial_block", spatial_block_folds(df, block_size, n_folds, seed)),
    ):
        scores = []
        for train_mask, test_mask in folds:
            if test_mask.sum() < 100 or train_mask.sum() < 1000:
                continue
            train_df = df.loc[train_mask]
            test_df = df.loc[test_mask]
            prediction = fit_predict(train_df, test_df)
            truth = test_df["lst"].to_numpy("float32")
            ok = np.isfinite(prediction) & np.isfinite(truth)
            diff = prediction[ok] - truth[ok]
            ss_tot = float(np.sum((truth[ok] - truth[ok].mean()) ** 2))
            scores.append({
                "rmse": float(np.sqrt(np.mean(diff ** 2))),
                "mae": float(np.mean(np.abs(diff))),
                "r2": float(1 - np.sum(diff ** 2) / ss_tot) if ss_tot > 0 else np.nan,
            })

        results[name] = {
            metric: float(np.mean([s[metric] for s in scores]))
            for metric in ("rmse", "mae", "r2")
        }
        results[name]["n_folds"] = len(scores)
        log(
            f"[validate] {name:13s} RMSE {results[name]['rmse']:.3f} K  "
            f"MAE {results[name]['mae']:.3f} K  R2 {results[name]['r2']:.4f}"
        )

    if "random" in results and "spatial_block" in results:
        inflation = results["random"]["r2"] - results["spatial_block"]["r2"]
        results["autocorrelation_inflation_r2"] = float(inflation)
        log(
            f"[validate] random CV overstates R2 by {inflation:+.4f} "
            "— spatial-block is the honest figure"
        )
    return results
