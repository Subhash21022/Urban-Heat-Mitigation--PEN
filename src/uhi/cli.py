"""Command line interface.

Each stage is separately runnable and caches its output, so a failure in
scenario simulation never means re-downloading imagery. Run them in order:

    python -m uhi.cli acquire
    python -m uhi.cli physics
    python -m uhi.cli features
    python -m uhi.cli train
    python -m uhi.cli scenario
    python -m uhi.cli optimize
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .config import load_config
from .grid import Grid

app = typer.Typer(add_completion=False, help="Urban heat mitigation for Chennai.")
console = Console()


def _setup(config: str | None):
    cfg = load_config(config)
    grid = Grid.from_config(cfg)
    console.print(f"[dim]{cfg.city.name} · {grid}[/dim]")
    return cfg, grid


def _log(message: str) -> None:
    console.print(message)


def _table(title: str, frame, max_rows: int = 25) -> None:
    """Render a dataframe as a rich table."""
    table = Table(title=title, show_lines=False, header_style="bold")
    for column in frame.columns:
        table.add_column(str(column), overflow="fold")
    for _, row in frame.head(max_rows).iterrows():
        table.add_row(*[
            f"{v:.3f}" if isinstance(v, float) else str(v) for v in row.tolist()
        ])
    console.print(table)


# ---------------------------------------------------------------------------
@app.command()
def acquire(
    config: str = typer.Option(None, help="Path to the city config."),
    scene_set: str = typer.Option("primary", help="primary | hot_season | all"),
    skip_osm: bool = typer.Option(True, help="Skip the slow Overpass fetch."),
    force: bool = typer.Option(False, help="Re-download even if cached."),
):
    """Download every input dataset onto the analysis grid."""
    from .acquire import dem, ghsl, landsat, lulc, sentinel3

    cfg, grid = _setup(config)
    lulc.acquire(cfg, grid, force=force, log=_log)
    dem.acquire(cfg, grid, force=force, log=_log)
    ghsl.acquire(cfg, grid, force=force, log=_log)
    landsat.acquire(cfg, grid, scene_set=scene_set, force=force, log=_log)
    sentinel3.acquire(cfg, grid, force=force, log=_log)

    if not skip_osm:
        from .acquire import osm
        osm.acquire(cfg, grid, force=force, log=_log)

    console.print("[green]acquire complete[/green]")


@app.command()
def physics(
    config: str = typer.Option(None),
    date: str = typer.Option(None, help="Scene date; defaults to the headline scene."),
):
    """Retrieve LST from the RTE, validate it, and map hotspots."""
    import numpy as np
    import rasterio

    from .acquire import landsat
    from .grid import write_raster
    from .physics import emissivity as em
    from .physics import rte, suhi

    cfg, grid = _setup(config)
    target = date or cfg.landsat.headline_scene
    item = next(i for i in landsat.select_scenes(cfg, "primary")
                if i.properties["datetime"][:10] == target)
    scene = landsat.load_cached_scene(cfg, item.id, grid)
    bands = scene.bands

    read = lambda p: rasterio.open(Path(cfg.path("raw")) / p).read(1)
    lulc_arr = read(f"lulc/io_{max(cfg.lulc.years)}.tif")
    built = read("ghsl/built_surface.tif")
    elevation = read("dem/elevation.tif")
    population = read("ghsl/population.tif")

    ndvi = em.ndvi(bands["nir08"], bands["red"])
    emis = em.emissivity_from_ndvi(ndvi, cfg, red=bands["red"])
    lst = rte.retrieve_lst(bands["trad"], bands["urad"], bands["drad"],
                           bands["atran"], emis, cfg)

    metrics = rte.validate_against_product(lst, bands["lwir11"], scene.valid)
    console.print(
        f"[bold]RTE validation[/bold] vs shipped ST_B10: "
        f"MAE {metrics['mae']:.3f} K, bias {metrics['bias']:+.3f} K, r {metrics['r']:.4f} "
        f"({'PASS' if metrics['mae'] < 1.0 else 'FAIL'}, gate < 1.0 K)"
    )

    valid = scene.valid & np.isfinite(lst)
    urban = (built > 0.15) & valid
    rural = suhi.rural_reference_mask(lulc_arr, elevation, built, cfg, grid)
    inversion = suhi.detect_inversion(lst, urban, rural)
    console.print(f"[bold]SUHI[/bold] {inversion}")

    _, baseline = suhi.urban_anomaly(lst, urban)
    land = valid & (lulc_arr != 1)
    spots = suhi.hotspots(lst, grid, mask=land, baseline=baseline, min_anomaly_k=2.0)
    summary = suhi.summarise(lst, spots["hotspot"].astype(bool), grid, population)
    console.print(f"[bold]Hotspots[/bold] {summary}")

    out = Path(cfg.path("processed"))
    write_raster(out / f"lst_{target}.tif", lst, grid)
    write_raster(out / f"hotspot_{target}.tif", spots["hotspot"], grid, dtype="uint8", nodata=255)
    write_raster(out / f"gi_star_{target}.tif", spots["gi_star_z"], grid)
    console.print(f"[green]wrote rasters to {out}[/green]")


@app.command()
def features(
    config: str = typer.Option(None),
    scene_set: str = typer.Option("primary"),
    rows_per_scene: int = typer.Option(200_000),
    force: bool = typer.Option(False),
):
    """Build the analysis-ready Parquet feature matrix."""
    from .features import stack

    cfg, grid = _setup(config)
    frame = stack.build(cfg, grid, scene_set=scene_set,
                        max_rows_per_scene=rows_per_scene, force=force, log=_log)
    console.print(f"[green]{len(frame):,} rows x {frame.shape[1]} columns[/green]")


@app.command()
def train(
    config: str = typer.Option(None),
    scene_set: str = typer.Option("primary"),
    model: str = typer.Option("pinn", help="pinn | baseline | both"),
    cv: str = typer.Option("spatial-block", help="spatial-block | random | none"),
):
    """Train the model and validate it."""
    import pandas as pd

    from .models import baseline as base_model
    from .models import pinn as pinn_model
    from .models import validate as val

    cfg, grid = _setup(config)
    path = Path(cfg.path("processed")) / f"features_{scene_set}.parquet"
    frame = pd.read_parquet(path)
    console.print(f"loaded {len(frame):,} rows from {path.name}")

    out_dir = Path(cfg.path("outputs")) / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    if model in ("baseline", "both"):
        booster, columns = base_model.train(frame, cfg, log=_log)
        values, subset = base_model.shap_values(booster, frame, columns,
                                                seed=int(cfg.model.seed))
        grouped = base_model.grouped_importance(values, columns)
        _table("Driver attribution (grouped SHAP)", grouped)
        grouped.to_csv(out_dir / "driver_attribution.csv", index=False)

    if model in ("pinn", "both"):
        if cv == "spatial-block":
            folds = list(val.spatial_block_folds(
                frame, float(cfg.model.validation.spatial_block_size_m),
                int(cfg.model.validation.n_folds), int(cfg.model.seed)))
            train_mask, test_mask = folds[0]
        else:
            train_mask = test_mask = None

        result = pinn_model.train(frame, cfg, train_mask=train_mask,
                                  valid_mask=test_mask, log=_log)
        console.print(f"[bold]PINN metrics[/bold] {result.metrics}")
        pinn_model.save(result, out_dir / "pinn.pt", cfg)
        console.print(f"[green]saved {out_dir / 'pinn.pt'}[/green]")


@app.command()
def scenario(
    config: str = typer.Option(None),
    scene_set: str = typer.Option("primary"),
    intervention: str = typer.Option(None, help="Single intervention; default all."),
):
    """Simulate cooling interventions as physics-constrained counterfactuals."""
    import pandas as pd

    from .models import pinn as pinn_model
    from .scenarios import simulate

    cfg, grid = _setup(config)
    frame = pd.read_parquet(Path(cfg.path("processed")) / f"features_{scene_set}.parquet")
    model, scaler = pinn_model.load(Path(cfg.path("outputs")) / "models" / "pinn.pt")

    if intervention:
        result = simulate.simulate(frame, intervention, model, scaler, cfg)
        console.print({k: v for k, v in result.items() if k not in ("delta_lst", "treated")})
        return

    results = simulate.simulate_all(frame, model, scaler, cfg, log=_log)
    checked = simulate.check_against_literature(results)
    _table("Intervention effectiveness", checked)
    out = Path(cfg.path("outputs")) / "scenario_results.csv"
    checked.to_csv(out, index=False)
    console.print(f"[green]wrote {out}[/green]")


@app.command()
def optimize(
    config: str = typer.Option(None),
    scene_set: str = typer.Option("primary"),
    budget: float = typer.Option(None, help="Budget in INR; defaults to config."),
    zone_size: float = typer.Option(1000.0, help="Allocation zone size in metres."),
):
    """Allocate a budget across space and intervention type."""
    import pandas as pd

    from .models import pinn as pinn_model
    from .scenarios import optimize as opt
    from .scenarios import simulate

    cfg, grid = _setup(config)
    frame = pd.read_parquet(Path(cfg.path("processed")) / f"features_{scene_set}.parquet")
    model, scaler = pinn_model.load(Path(cfg.path("outputs")) / "models" / "pinn.pt")
    budget_inr = budget or float(cfg.optimization.default_budget_inr)

    maps = []
    for name in cfg.get("interventions", {}):
        marginal = simulate.marginal_cooling_map(frame, name, model, scaler, cfg)
        if len(marginal):
            maps.append(marginal)
        _log(f"[optimize] {name}: {len(marginal):,} feasible pixels")

    equity = pd.DataFrame({
        "row": frame["row"], "col": frame["col"],
        "equity": opt.equity_weight(frame, float(cfg.optimization.equity.weight_exponent)),
    })
    candidates = opt.build_candidates(maps, cfg, zone_size_m=zone_size, equity_lookup=equity)
    console.print(f"{len(candidates):,} (zone, intervention) candidates")

    comparison = opt.compare_methods(candidates, cfg, budget_inr, seed=int(cfg.model.seed))
    _table(f"Allocation methods at {budget_inr/1e7:.0f} crore", comparison)

    allocation = opt.greedy_allocate(candidates, budget_inr, cfg, zone_size_m=zone_size)
    out_dir = Path(cfg.path("outputs"))
    allocation.selection.to_csv(out_dir / "optimal_allocation.csv", index=False)
    opt.pareto_front(candidates, cfg, budget_inr).to_csv(out_dir / "pareto_front.csv", index=False)
    console.print(f"[green]wrote allocation and Pareto front to {out_dir}[/green]")


if __name__ == "__main__":
    app()
