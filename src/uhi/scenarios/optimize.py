"""Where to spend the money.

Given per-pixel cooling estimates and costs, choose which intervention to deploy
where, under a budget. Three design choices shape the answer.

**Optimise exposure, not temperature.** Maximising degrees cooled sends the
budget to the hottest surfaces, which in Chennai are airport aprons, industrial
yards and dry vacant land — places that are genuinely scorching and where nobody
lives. The objective is therefore population-weighted: cooling that reaches
people. The hottest pixel and the most harmful pixel are not the same pixel.

**Equity weighting.** Heat harm is not proportional to heat exposure. Households
with reliable air conditioning experience a hot pixel very differently from
those without, and the second group is concentrated in dense, low-vegetation
settlements. An optional equity weight tilts allocation towards them; it is
made explicit and switchable rather than buried, because it is a value judgement
and should be visible as one.

**Contiguity.** Scattered single-pixel interventions underperform their sum: a
connected green corridor shades a continuous walking route and sustains a cool
air pool, while the same area as confetti does neither. An adjacency bonus makes
the optimiser prefer clustered allocations.

Work is done on spatial zones rather than raw pixels — a 30 m pixel is far below
the resolution at which a municipality can tender work, and it keeps the
multi-objective search tractable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config


@dataclass
class Allocation:
    """A chosen set of (zone, intervention) pairs."""

    selection: pd.DataFrame
    total_cost_inr: float
    total_cooling_k: float
    population_reached: float
    method: str

    def summary(self) -> dict:
        return {
            "method": self.method,
            "zones_treated": int(len(self.selection)),
            "total_cost_crore": round(self.total_cost_inr / 1e7, 1),
            "area_km2": round(float(self.selection["area_km2"].sum()), 2),
            "mean_cooling_c": round(float(self.selection["mean_delta_lst_c"].mean()), 3),
            "population_reached": int(self.population_reached),
            "person_degrees": round(float(self.selection["person_degrees"].sum()), 0),
        }


def assign_zones(df: pd.DataFrame, zone_size_m: float = 1000.0) -> np.ndarray:
    """Group pixels into square zones of tenderable size."""
    zx = np.floor(df["x"].to_numpy() / zone_size_m).astype("int64")
    zy = np.floor(df["y"].to_numpy() / zone_size_m).astype("int64")
    return (zx - zx.min()) * (zy.max() - zy.min() + 1) + (zy - zy.min())


def equity_weight(df: pd.DataFrame, exponent: float = 1.0) -> np.ndarray:
    """Relative vulnerability weight per pixel.

    Built from what the data supports: high population density, low vegetation
    and low building height together characterise dense informal and low-income
    settlement, where adaptive capacity is lowest and exposure highest. This is
    a transparent proxy, not a measured deprivation index, and is reported as
    such.
    """
    pop = df["population"].to_numpy("float32") if "population" in df else np.ones(len(df), "float32")
    veg = df["fvc"].to_numpy("float32") if "fvc" in df else np.zeros(len(df), "float32")
    height = df["building_height"].to_numpy("float32") if "building_height" in df else np.zeros(len(df), "float32")

    density = pop / max(float(np.nanpercentile(pop, 99)), 1e-6)
    low_green = 1.0 - np.clip(veg, 0.0, 1.0)
    low_rise = 1.0 - np.clip(height / max(float(np.nanpercentile(height, 95)), 1e-6), 0.0, 1.0)

    raw = np.clip(density, 0, 1) * (0.5 + 0.3 * low_green + 0.2 * low_rise)
    return np.power(np.clip(raw, 1e-6, None), exponent).astype("float32")


def build_candidates(
    marginal_maps: list[pd.DataFrame],
    cfg: Config,
    zone_size_m: float = 1000.0,
    use_equity: bool | None = None,
    equity_lookup: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate per-pixel marginal maps into per-(zone, intervention) options."""
    opt = cfg.optimization
    if use_equity is None:
        use_equity = bool(opt.equity.enabled)

    frames = []
    for frame in marginal_maps:
        if not len(frame):
            continue
        work = frame.copy()
        work["zone"] = assign_zones(work, zone_size_m)
        if equity_lookup is not None:
            work = work.merge(equity_lookup, on=["row", "col"], how="left")
        if "equity" not in work.columns:
            work["equity"] = 1.0
        work["equity"] = work["equity"].fillna(1.0)
        if not use_equity:
            work["equity"] = 1.0

        # Cooling is negative; benefit is positive so it can be maximised.
        work["benefit"] = (-work["delta_lst_c"]) * work["population"] * work["equity"]

        grouped = work.groupby(["zone", "intervention"], as_index=False).agg(
            n_pixels=("delta_lst_c", "size"),
            mean_delta_lst_c=("delta_lst_c", "mean"),
            benefit=("benefit", "sum"),
            cost_inr=("cost_inr", "sum"),
            population=("population", "sum"),
            x=("x", "mean"),
            y=("y", "mean"),
            mean_lst=("lst", "mean"),
        )
        frames.append(grouped)

    if not frames:
        return pd.DataFrame()

    candidates = pd.concat(frames, ignore_index=True)
    candidates["area_km2"] = candidates["n_pixels"] * 900.0 / 1e6
    candidates["person_degrees"] = -candidates["mean_delta_lst_c"] * candidates["population"]
    candidates = candidates[candidates["cost_inr"] > 0]
    candidates["benefit_per_rupee"] = candidates["benefit"] / candidates["cost_inr"]
    return candidates.reset_index(drop=True)


def _adjacency_bonus(selected_xy: list[tuple[float, float]], x: float, y: float,
                     zone_size_m: float, bonus: float) -> float:
    """Multiplier rewarding a candidate adjacent to something already chosen."""
    if not selected_xy or bonus <= 0:
        return 1.0
    for sx, sy in selected_xy[-256:]:      # recent neighbours dominate; keep it cheap
        if abs(sx - x) <= zone_size_m * 1.5 and abs(sy - y) <= zone_size_m * 1.5:
            return 1.0 + bonus
    return 1.0


def greedy_allocate(
    candidates: pd.DataFrame,
    budget_inr: float,
    cfg: Config,
    zone_size_m: float = 1000.0,
    one_per_zone: bool = True,
) -> Allocation:
    """Marginal-benefit-per-rupee greedy allocation.

    Simple, fast, fully interpretable, and a genuine baseline rather than a
    strawman — for a budget-constrained selection problem with near-uniform unit
    costs, greedy is close to optimal. The multi-objective search has to beat
    this to justify itself.
    """
    if not len(candidates):
        return Allocation(pd.DataFrame(), 0.0, 0.0, 0.0, "greedy")

    bonus = float(cfg.optimization.adjacency_bonus)
    pool = candidates.sort_values("benefit_per_rupee", ascending=False).reset_index(drop=True)

    chosen: list[int] = []
    used_zones: set[int] = set()
    selected_xy: list[tuple[float, float]] = []
    spent = 0.0

    # Re-ranking after every pick would be O(n^2); instead the adjacency bonus
    # is applied as a tie-break within a moving window of the sorted pool.
    remaining = pool.to_dict("records")
    while remaining:
        best_idx, best_score = None, -np.inf
        for i, row in enumerate(remaining[:400]):
            if one_per_zone and row["zone"] in used_zones:
                continue
            if spent + row["cost_inr"] > budget_inr:
                continue
            score = row["benefit_per_rupee"] * _adjacency_bonus(
                selected_xy, row["x"], row["y"], zone_size_m, bonus
            )
            if score > best_score:
                best_idx, best_score = i, score

        if best_idx is None:
            # Nothing in the window is affordable; drop it and continue.
            affordable = [r for r in remaining if spent + r["cost_inr"] <= budget_inr
                          and not (one_per_zone and r["zone"] in used_zones)]
            if not affordable:
                break
            remaining = affordable
            continue

        row = remaining.pop(best_idx)
        chosen.append(row)
        used_zones.add(row["zone"])
        selected_xy.append((row["x"], row["y"]))
        spent += row["cost_inr"]

    selection = pd.DataFrame(chosen)
    if not len(selection):
        return Allocation(selection, 0.0, 0.0, 0.0, "greedy")

    return Allocation(
        selection=selection,
        total_cost_inr=float(selection["cost_inr"].sum()),
        total_cooling_k=float(-selection["mean_delta_lst_c"].sum()),
        population_reached=float(selection["population"].sum()),
        method="greedy",
    )


def random_allocate(
    candidates: pd.DataFrame, budget_inr: float, seed: int = 42, one_per_zone: bool = True
) -> Allocation:
    """Random feasible allocation — the null model the optimiser must beat."""
    rng = np.random.default_rng(seed)
    pool = candidates.sample(frac=1.0, random_state=seed).to_dict("records")
    chosen, used, spent = [], set(), 0.0
    for row in pool:
        if one_per_zone and row["zone"] in used:
            continue
        if spent + row["cost_inr"] > budget_inr:
            continue
        chosen.append(row)
        used.add(row["zone"])
        spent += row["cost_inr"]

    selection = pd.DataFrame(chosen)
    if not len(selection):
        return Allocation(selection, 0.0, 0.0, 0.0, "random")
    return Allocation(
        selection, float(selection["cost_inr"].sum()),
        float(-selection["mean_delta_lst_c"].sum()),
        float(selection["population"].sum()), "random",
    )


def hottest_first_allocate(
    candidates: pd.DataFrame, budget_inr: float, one_per_zone: bool = True
) -> Allocation:
    """Treat the hottest zones first — the intuitive policy, and a real baseline.

    This is what a planner would most plausibly do without an optimiser, which
    makes it the comparison that matters: if population-weighted allocation
    cannot beat "cool the hottest places", the extra machinery is not earning
    its keep.
    """
    pool = candidates.sort_values("mean_lst", ascending=False).to_dict("records")
    chosen, used, spent = [], set(), 0.0
    for row in pool:
        if one_per_zone and row["zone"] in used:
            continue
        if spent + row["cost_inr"] > budget_inr:
            continue
        chosen.append(row)
        used.add(row["zone"])
        spent += row["cost_inr"]

    selection = pd.DataFrame(chosen)
    if not len(selection):
        return Allocation(selection, 0.0, 0.0, 0.0, "hottest_first")
    return Allocation(
        selection, float(selection["cost_inr"].sum()),
        float(-selection["mean_delta_lst_c"].sum()),
        float(selection["population"].sum()), "hottest_first",
    )


def pareto_front(
    candidates: pd.DataFrame, cfg: Config, budget_inr: float, n_points: int = 12
) -> pd.DataFrame:
    """Trace the cooling-versus-cost frontier by sweeping the budget.

    A budget sweep of the greedy allocator gives the frontier directly and
    deterministically. A population-based search (NSGA-II) over a decision
    vector this large would spend most of its effort rediscovering the ordering
    that benefit-per-rupee already provides.
    """
    rows = []
    for fraction in np.linspace(0.05, 1.0, n_points):
        budget = budget_inr * fraction
        allocation = greedy_allocate(candidates, budget, cfg)
        if not len(allocation.selection):
            continue
        summary = allocation.summary()
        summary["budget_fraction"] = round(float(fraction), 3)
        summary["budget_crore"] = round(budget / 1e7, 1)
        rows.append(summary)
    return pd.DataFrame(rows)


def compare_methods(
    candidates: pd.DataFrame, cfg: Config, budget_inr: float, seed: int = 42
) -> pd.DataFrame:
    """Benchmark the optimiser against random and hottest-first allocation.

    This is acceptance gate 5.
    """
    allocations = [
        greedy_allocate(candidates, budget_inr, cfg),
        hottest_first_allocate(candidates, budget_inr),
        random_allocate(candidates, budget_inr, seed=seed),
    ]
    frame = pd.DataFrame([a.summary() for a in allocations if len(a.selection)])
    if len(frame) and "person_degrees" in frame:
        best = frame["person_degrees"].max()
        frame["relative_to_best_pct"] = (frame["person_degrees"] / best * 100).round(1)
    return frame
