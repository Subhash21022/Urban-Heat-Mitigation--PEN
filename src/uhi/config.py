"""Configuration loading.

The whole pipeline is config-driven: the AOI, scene selection, physical
constants and intervention costs all live in ``config/*.yaml`` so that
retargeting to another city is an editing job, not a porting job.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import yaml

# src/uhi/config.py -> src/uhi -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "chennai.yaml"
DEFAULT_INTERVENTIONS = PROJECT_ROOT / "config" / "interventions.yaml"


class AttrDict(dict):
    """Dict with attribute access, so ``cfg.grid.resolution_m`` reads naturally.

    The config is deeply nested and heterogeneous; a schema of dataclasses would
    be more ceremony than it earns here, and would need editing every time a
    tuning knob is added to the YAML.
    """

    def __init__(self, mapping: dict | None = None):
        super().__init__()
        for key, value in (mapping or {}).items():
            self[key] = _wrap(value)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - surfaced to the caller
            raise AttributeError(
                f"config has no key {name!r}; available: {sorted(self.keys())}"
            ) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = _wrap(value)

    def get_path(self, dotted: str, default: Any = None) -> Any:
        """Fetch a nested value by dotted path, e.g. ``"model.pinn.epochs"``."""
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return AttrDict(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


class Config(AttrDict):
    """Top-level config with resolved filesystem paths."""

    @property
    def root(self) -> Path:
        return PROJECT_ROOT

    def path(self, kind: str, *parts: str) -> Path:
        """Resolve a configured directory (``raw``/``interim``/``processed``/
        ``outputs``) plus optional sub-parts, creating parents on demand."""
        base = PROJECT_ROOT / self.paths[kind]
        out = base.joinpath(*parts) if parts else base
        target = out if not out.suffix else out.parent
        target.mkdir(parents=True, exist_ok=True)
        return out

    # -- convenience accessors used across the pipeline -------------------
    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """AOI bounds in WGS84 as ``(west, south, east, north)``."""
        return tuple(self.city.bbox_wgs84)  # type: ignore[return-value]

    @property
    def core_bbox(self) -> tuple[float, float, float, float]:
        return tuple(self.city.core_bbox_wgs84)  # type: ignore[return-value]

    @property
    def crs(self) -> str:
        return self.grid.crs

    @property
    def resolution(self) -> float:
        return float(self.grid.resolution_m)


def load_config(
    path: str | Path | None = None,
    interventions: str | Path | None = None,
) -> Config:
    """Load the city config, with the intervention catalogue merged in.

    The two files are kept separate on disk because they change for different
    reasons — one describes a place, the other describes a policy menu — but
    downstream code only ever wants one object.
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"config not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    int_path = Path(interventions) if interventions else DEFAULT_INTERVENTIONS
    if not int_path.is_absolute():
        int_path = PROJECT_ROOT / int_path
    if int_path.exists():
        with int_path.open("r", encoding="utf-8") as fh:
            data.update(yaml.safe_load(fh) or {})

    cfg = Config(data)
    cfg["_source"] = str(cfg_path)
    return cfg


def iter_interventions(cfg: Config) -> Iterator[tuple[str, AttrDict]]:
    """Yield ``(key, spec)`` for every intervention in the catalogue."""
    for key, spec in cfg.get("interventions", {}).items():
        yield key, spec
