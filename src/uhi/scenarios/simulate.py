"""Counterfactual simulation of cooling interventions.

Every estimate here is a *difference* between two model evaluations — the
observed surface and the same surface with an intervention applied — rather than
an absolute prediction. That is deliberate, and it is what decision D5 was
about: the network's absolute level absorbs unobservable local moisture and
anthropogenic heat, but its *response* to a change in albedo or vegetation is
constrained to match the energy balance. Differencing cancels the part that is
fitted and keeps the part that is physics.

Results are reported as ranges, not points. Each intervention's feature deltas
carry a literature-derived uncertainty bracket, and the low/high ends are
propagated through the model to bound the cooling estimate. A single confident
number would misrepresent what this can actually support.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..models import pinn
from . import interventions as iv


def simulate(
    df: pd.DataFrame,
    name: str,
    model,
    scaler,
    cfg: Config,
    mask: np.ndarray | None = None,
    with_uncertainty: bool = True,
    device=None,
) -> dict:
    """Simulate one intervention and summarise the cooling it delivers."""
    baseline = pinn.predict(model, scaler, df, device=device)

    results: dict[str, np.ndarray] = {}
    modes = ("low", "mid", "high") if with_uncertainty else ("mid",)
    treated = None
    cost = 0.0
    area = 0.0

    for mode in modes:
        applied = iv.apply(df, name, cfg, uncertainty=mode, mask=mask)
        counterfactual = pinn.predict(model, scaler, applied.features, device=device)
        results[mode] = counterfactual - baseline
        if mode == "mid":
            treated = applied.treated
            cost = applied.cost_inr
            area = applied.treated_area_m2

    delta_mid = results["mid"]
    on_treated = delta_mid[treated] if treated is not None and treated.any() else np.array([])

    # low/high refer to the *feature* uncertainty bracket, which does not map
    # monotonically onto cooling for every intervention; take the envelope.
    if with_uncertainty and treated is not None and treated.any():
        stacked = np.stack([results["low"][treated], results["high"][treated]])
        lower = float(np.mean(np.min(stacked, axis=0)))
        upper = float(np.mean(np.max(stacked, axis=0)))
    else:
        lower = upper = float("nan")

    spec = cfg.interventions[name]
    literature = spec.get("expected_delta_lst_c", [np.nan, np.nan])

    return {
        "intervention": name,
        "name": spec.get("name", name),
        "delta_lst": delta_mid,
        "treated": treated,
        "n_treated": int(treated.sum()) if treated is not None else 0,
        "share_treatable_pct": round(float(treated.mean()) * 100, 1) if treated is not None else 0.0,
        "mean_delta_lst_c": round(float(on_treated.mean()), 3) if on_treated.size else float("nan"),
        "median_delta_lst_c": round(float(np.median(on_treated)), 3) if on_treated.size else float("nan"),
        "p10_delta_lst_c": round(float(np.percentile(on_treated, 10)), 3) if on_treated.size else float("nan"),
        "uncertainty_range_c": (round(lower, 3), round(upper, 3)),
        "literature_range_c": (literature[0], literature[1]),
        "treated_area_km2": round(area / 1e6, 2),
        "cost_inr_crore": round(cost / 1e7, 1),
        "cost_per_degree_per_km2_inr": (
            round(cost / max(abs(float(on_treated.mean())) * area / 1e6, 1e-6), 0)
            if on_treated.size else float("nan")
        ),
    }


def simulate_all(
    df: pd.DataFrame, model, scaler, cfg: Config, device=None, log=print
) -> pd.DataFrame:
    """Simulate every intervention in the catalogue and rank them."""
    rows = []
    for name in cfg.get("interventions", {}):
        try:
            result = simulate(df, name, model, scaler, cfg, device=device)
        except (KeyError, ValueError) as exc:
            log(f"[simulate] {name}: skipped ({exc})")
            continue
        rows.append({k: v for k, v in result.items() if k not in ("delta_lst", "treated")})
        log(
            f"[simulate] {name:22s} dLST {result['mean_delta_lst_c']:+.2f} C "
            f"on {result['share_treatable_pct']:5.1f}% of pixels, "
            f"{result['cost_inr_crore']:.0f} crore"
        )
    frame = pd.DataFrame(rows)
    return frame.sort_values("mean_delta_lst_c") if len(frame) else frame


def check_against_literature(results: pd.DataFrame) -> pd.DataFrame:
    """Flag simulated cooling that falls outside published ranges.

    This is acceptance gate 4. An estimate outside the literature envelope is
    treated as a defect to investigate, not a discovery — the physics
    constraints should keep the model inside the range that field studies
    report, and a departure means something upstream is wrong.
    """
    if not len(results):
        return results

    out = results.copy()
    lit = out["literature_range_c"].apply(pd.Series)
    lit.columns = ["lit_low", "lit_high"]
    out = pd.concat([out, lit], axis=1)

    # Literature ranges are negative (cooling); allow 25% slack for the
    # difference between pixel-mean and site-scale reporting.
    out["within_literature"] = (
        (out["mean_delta_lst_c"] <= 0)
        & (out["mean_delta_lst_c"] >= out["lit_low"] * 1.25)
    )
    out["verdict"] = np.where(out["within_literature"], "ok", "REVIEW")
    return out[[
        "intervention", "mean_delta_lst_c", "uncertainty_range_c",
        "lit_low", "lit_high", "share_treatable_pct", "cost_inr_crore", "verdict",
    ]]


def marginal_cooling_map(
    df: pd.DataFrame, name: str, model, scaler, cfg: Config, device=None
) -> pd.DataFrame:
    """Per-pixel cooling and cost for one intervention.

    This is the table the optimiser consumes: for every feasible pixel, how much
    cooling it would gain, how much that costs, and how many people benefit.
    """
    result = simulate(df, name, model, scaler, cfg, with_uncertainty=False, device=device)
    spec = cfg.interventions[name]
    coverage = float(spec.get("coverage", 1.0))
    cost_per_pixel = 900.0 * coverage * float(spec.get("cost_per_m2_inr", 0.0))

    treated = result["treated"]
    frame = pd.DataFrame({
        "row": df["row"].to_numpy(),
        "col": df["col"].to_numpy(),
        "x": df["x"].to_numpy(),
        "y": df["y"].to_numpy(),
        "intervention": name,
        "delta_lst_c": result["delta_lst"],
        "feasible": treated,
        "cost_inr": np.where(treated, cost_per_pixel, np.nan),
        "population": df["population"].to_numpy() if "population" in df.columns else 0.0,
        "lst": df["lst"].to_numpy(),
    })
    return frame.loc[frame["feasible"]].reset_index(drop=True)
