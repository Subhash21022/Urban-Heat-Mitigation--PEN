"""The physics-informed network.

Deliberately free of rasterio, GDAL and any filesystem convention: it consumes
the Parquet feature matrix and emits weights, so the identical module trains on
this laptop's GPU, on Kaggle or on Colab with no changes.

Architecture is a small MLP over per-pixel tabular features. Depth is not the
point here — the physics is carried by the loss, not by capacity — and a compact
model keeps the input-gradient computation (which needs a second backward pass
per step) affordable.

``SiLU`` activations rather than ``ReLU``: the whole approach depends on input
gradients being meaningful, and ReLU networks are piecewise linear with
discontinuous derivatives at every knot. A smooth activation gives smooth
sensitivities, which is what both the physics constraint and the scenario
engine consume.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import losses

#: Columns that must never be model inputs because they are computed from the
#: target. ``ef_inferred``, ``net_radiation`` and ``ground_flux`` all contain
#: LST by construction (D5), so admitting them would leak the answer and produce
#: a model that looks excellent and predicts nothing.
LEAKING_COLUMNS = frozenset({
    "lst", "ef_inferred", "net_radiation", "ground_flux",
    "dTs_dalbedo", "dTs_def", "dTs_demissivity",
})

#: Bookkeeping and context columns, excluded from the feature set.
NON_FEATURE_COLUMNS = frozenset({
    "row", "col", "x", "y", "date", "scene_id",
    "valid_mask", "is_sea", "population", "lulc_class",
})

#: Physics partials used as gradient-matching targets, keyed by the input
#: feature each differentiates against.
PHYSICS_TARGETS = {"albedo": "dTs_dalbedo", "emissivity": "dTs_demissivity"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model input columns: everything numeric that neither leaks nor is context."""
    return [
        c for c in df.columns
        if c not in LEAKING_COLUMNS
        and c not in NON_FEATURE_COLUMNS
        and pd.api.types.is_numeric_dtype(df[c])
    ]


@dataclass
class Scaler:
    """Feature standardisation, persisted with the model."""

    columns: list[str]
    mean: np.ndarray
    std: np.ndarray
    target_mean: float = 0.0
    target_std: float = 1.0

    @classmethod
    def fit(cls, df: pd.DataFrame, columns: list[str], target: str = "lst") -> "Scaler":
        values = df[columns].to_numpy("float32")
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
        std[~np.isfinite(std) | (std < 1e-6)] = 1.0
        y = df[target].to_numpy("float32")
        return cls(
            columns=list(columns),
            mean=np.nan_to_num(mean).astype("float32"),
            std=std.astype("float32"),
            target_mean=float(np.nanmean(y)),
            target_std=float(max(np.nanstd(y), 1e-6)),
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        values = df[self.columns].to_numpy("float32")
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        return (values - self.mean) / self.std

    def to_dict(self) -> dict:
        return {
            "columns": self.columns,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "target_mean": self.target_mean,
            "target_std": self.target_std,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Scaler":
        return cls(
            columns=payload["columns"],
            mean=np.asarray(payload["mean"], dtype="float32"),
            std=np.asarray(payload["std"], dtype="float32"),
            target_mean=payload["target_mean"],
            target_std=payload["target_std"],
        )


class PINN(nn.Module):
    """MLP predicting land surface temperature in kelvin.

    The target is de-standardised *inside* ``forward`` rather than outside it.
    That matters twice over. Optimisation-wise, a freshly initialised network
    outputs values near zero, and asking it to reach 313 K by growing the final
    layer's bias is a needless and badly conditioned climb — the smoke test
    with an external offset sat 287 K from the target after six epochs.
    Physics-wise, the whole approach depends on ``d(output)/d(input)`` being a
    real temperature sensitivity, so the affine rescaling has to be inside the
    graph the autograd gradients are taken through.
    """

    def __init__(
        self,
        n_features: int,
        hidden: list[int],
        dropout: float = 0.1,
        target_mean: float = 0.0,
        target_std: float = 1.0,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_features
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.SiLU(), nn.Dropout(dropout)]
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("target_mean", torch.tensor(float(target_mean)))
        self.register_buffer("target_std", torch.tensor(float(target_std)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) * self.target_std + self.target_mean


def resolve_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


@dataclass
class TrainResult:
    model: PINN
    scaler: Scaler
    history: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def train(
    df: pd.DataFrame,
    cfg,
    train_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    log=print,
) -> TrainResult:
    """Train the network with the composite physics-informed objective."""
    pinn_cfg = cfg.model.pinn
    weights = pinn_cfg.loss_weights
    device = resolve_device(str(cfg.model.device))
    torch.manual_seed(int(cfg.model.seed))

    columns = feature_columns(df)
    if train_mask is None:
        rng = np.random.default_rng(int(cfg.model.seed))
        shuffled = rng.permutation(len(df))
        cut = int(len(df) * (1 - float(cfg.model.validation.test_fraction)))
        train_mask = np.zeros(len(df), dtype=bool)
        train_mask[shuffled[:cut]] = True
        valid_mask = ~train_mask

    train_df = df.loc[train_mask].reset_index(drop=True)
    valid_df = df.loc[valid_mask].reset_index(drop=True) if valid_mask is not None else None

    scaler = Scaler.fit(train_df, columns)
    column_index = {name: i for i, name in enumerate(columns)}
    feature_std = {name: float(scaler.std[i]) for name, i in column_index.items()}

    x_train = torch.tensor(scaler.transform(train_df), dtype=torch.float32)
    y_train = torch.tensor(train_df["lst"].to_numpy("float32"), dtype=torch.float32)

    physics_train = {
        feature: torch.tensor(
            np.nan_to_num(train_df[col].to_numpy("float32"), nan=0.0), dtype=torch.float32
        )
        for feature, col in PHYSICS_TARGETS.items()
        if col in train_df.columns and feature in column_index
    }

    model = PINN(
        len(columns), list(pinn_cfg.hidden), float(pinn_cfg.dropout),
        target_mean=scaler.target_mean, target_std=scaler.target_std,
    ).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=float(pinn_cfg.lr), weight_decay=float(pinn_cfg.weight_decay)
    )
    epochs = int(pinn_cfg.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    batch_size = int(pinn_cfg.batch_size)
    n = len(train_df)
    constraints = dict(pinn_cfg.monotonic)
    history: list[dict] = []

    log(f"[pinn] {n:,} train rows, {len(columns)} features, device={device}")
    log(f"[pinn] gradient-matched physics targets: {sorted(physics_train)}")

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n)
        totals = {"data": 0.0, "phys": 0.0, "mono": 0.0, "smooth": 0.0}
        batches = 0

        for start in range(0, n, batch_size):
            sel = order[start:start + batch_size]
            xb = x_train[sel].to(device).requires_grad_(True)
            yb = y_train[sel].to(device)

            prediction = model(xb)
            grads = losses.input_gradients(prediction, xb, create_graph=True)

            l_data = losses.data_loss(prediction, yb)
            l_phys = losses.physics_gradient_loss(
                grads,
                {k: v[sel].to(device) for k, v in physics_train.items()},
                column_index,
                feature_std,
            )
            l_mono = losses.monotonicity_loss(grads, constraints, column_index)
            l_smooth = losses.smoothness_loss(grads)

            loss = (
                float(weights.data) * l_data
                + float(weights.seb) * l_phys
                + float(weights.mono) * l_mono
                + float(weights.smooth) * l_smooth
            )

            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()

            totals["data"] += float(l_data.item())
            totals["phys"] += float(l_phys.item())
            totals["mono"] += float(l_mono.item())
            totals["smooth"] += float(l_smooth.item())
            batches += 1

        scheduler.step()
        record = {k: v / max(batches, 1) for k, v in totals.items()}
        record["epoch"] = epoch
        history.append(record)

        if epoch % 20 == 0 or epoch == epochs - 1:
            msg = (
                f"[pinn] epoch {epoch:3d}  data {record['data']:.3f}  "
                f"phys {record['phys']:.3f}  mono {record['mono']:.5f}"
            )
            if valid_df is not None and len(valid_df):
                val = evaluate(model, scaler, valid_df, cfg, device=device)
                msg += f"  | val RMSE {val['rmse']:.3f} K  R2 {val['r2']:.3f}"
            log(msg)

    result = TrainResult(model=model, scaler=scaler, history=history)
    if valid_df is not None and len(valid_df):
        result.metrics = evaluate(model, scaler, valid_df, cfg, device=device, with_violations=True)
    return result


@torch.no_grad()
def predict(model: PINN, scaler: Scaler, df: pd.DataFrame, device=None, batch_size: int = 65536) -> np.ndarray:
    """Predict LST (kelvin) for a feature table."""
    device = device or next(model.parameters()).device
    model.eval()
    x = torch.tensor(scaler.transform(df), dtype=torch.float32)
    out = np.empty(len(df), dtype="float32")
    for start in range(0, len(df), batch_size):
        chunk = x[start:start + batch_size].to(device)
        out[start:start + batch_size] = model(chunk).squeeze(-1).cpu().numpy()
    return out


def sensitivities(
    model: PINN, scaler: Scaler, df: pd.DataFrame, features: list[str], device=None,
    batch_size: int = 32768,
) -> dict[str, np.ndarray]:
    """d(LST)/d(feature) in physical units, from the trained network.

    This is what the scenario engine uses for fast marginal estimates, and what
    the monotonicity audit inspects.
    """
    device = device or next(model.parameters()).device
    model.eval()
    column_index = {name: i for i, name in enumerate(scaler.columns)}
    wanted = [f for f in features if f in column_index]
    out = {f: np.empty(len(df), dtype="float32") for f in wanted}

    x = torch.tensor(scaler.transform(df), dtype=torch.float32)
    for start in range(0, len(df), batch_size):
        chunk = x[start:start + batch_size].to(device).requires_grad_(True)
        prediction = model(chunk)
        grads = losses.input_gradients(prediction, chunk, create_graph=False)
        for f in wanted:
            col = column_index[f]
            out[f][start:start + batch_size] = (
                grads[:, col] / max(float(scaler.std[col]), 1e-8)
            ).detach().cpu().numpy()
    return out


def evaluate(
    model: PINN, scaler: Scaler, df: pd.DataFrame, cfg, device=None, with_violations: bool = False
) -> dict:
    """RMSE / MAE / R2, plus the monotonicity audit when requested."""
    prediction = predict(model, scaler, df, device=device)
    truth = df["lst"].to_numpy("float32")
    ok = np.isfinite(prediction) & np.isfinite(truth)
    diff = prediction[ok] - truth[ok]
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((truth[ok] - truth[ok].mean()) ** 2))

    metrics = {
        "n": int(ok.sum()),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
        "bias": float(np.mean(diff)),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }

    if with_violations:
        constraints = dict(cfg.model.pinn.monotonic)
        sample = df.sample(min(len(df), 20_000), random_state=int(cfg.model.seed))
        grads = sensitivities(model, scaler, sample, list(constraints), device=device)
        violations = {}
        for name, direction in constraints.items():
            if name not in grads:
                continue
            want = losses.SIGN[str(direction).lower()]
            violations[name] = float(np.mean((-want * grads[name]) > 0))
        metrics["monotonicity_violations"] = violations
        metrics["max_violation_rate"] = max(violations.values()) if violations else 0.0

    return metrics


def save(result: TrainResult, path: str | Path, cfg=None) -> None:
    """Persist weights, scaler and metrics together."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": result.model.state_dict(),
            "scaler": result.scaler.to_dict(),
            "hidden": [m.out_features for m in result.model.net if isinstance(m, nn.Linear)][:-1],
            "metrics": result.metrics,
        },
        path,
    )
    path.with_suffix(".json").write_text(
        json.dumps({"metrics": result.metrics, "history": result.history[-10:]}, indent=2),
        encoding="utf-8",
    )


def load(path: str | Path, device=None) -> tuple[PINN, Scaler]:
    payload = torch.load(Path(path), map_location=device or "cpu", weights_only=False)
    scaler = Scaler.from_dict(payload["scaler"])
    model = PINN(
        len(scaler.columns), payload["hidden"],
        target_mean=scaler.target_mean, target_std=scaler.target_std,
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    if device:
        model.to(device)
    return model, scaler
