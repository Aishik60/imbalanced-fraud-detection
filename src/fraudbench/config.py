"""Typed experiment configuration.

Everything that changes a result lives here and is loaded from YAML
(``configs/``). Any value can be overridden on the command line with
``--set section.key=value``, e.g. ``--set cv.n_splits=3 data.max_rows=50000``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_STRATEGIES = [
    "none",
    "class_weight",
    "random_over",
    "smote",
    "borderline_smote",
    "adasyn",
    "random_under",
    "near_miss",
    "tomek",
    "enn",
    "one_sided_selection",
    "smote_tomek",
    "smote_enn",
]
DEFAULT_MODELS = ["logreg", "random_forest", "xgboost", "mlp"]
DEFAULT_ENSEMBLES = ["balanced_rf", "easy_ensemble", "rusboost", "balanced_bagging"]
DEFAULT_SPECIAL = ["focal_mlp", "isolation_forest", "autoencoder_anomaly", "v1_dae_pipeline"]


@dataclass
class DataConfig:
    # Local copy of the Kaggle / ULB "creditcard.csv" (284,807 rows).
    path: str = "data/creditcard.csv"
    # Official TensorFlow mirror of the same file, used by `fraudbench download`.
    url: str = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
    # The raw file contains ~1,000 exact duplicate rows; copies could otherwise
    # land in both train and test.
    drop_duplicates: bool = True
    # Hold-out test fraction (never used for training, tuning or threshold choice).
    test_size: float = 0.2
    # "stratified" (random, class-balanced) or "temporal" (train on earlier
    # transactions, test on later ones - closer to deployment).
    split: str = "stratified"
    # Optional stratified subsample for quick runs (None = all rows).
    max_rows: int | None = None


@dataclass
class CVConfig:
    n_splits: int = 5


@dataclass
class CostConfig:
    # Cost of investigating one alert (true or false), in the same currency as
    # Amount (EUR). A missed fraud costs its transaction Amount.
    admin_cost: float = 5.0


@dataclass
class BenchmarkConfig:
    # Grid part: every strategy is crossed with every model.
    strategies: list[str] = field(default_factory=lambda: list(DEFAULT_STRATEGIES))
    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    # Stand-alone imbalance-aware ensembles from imbalanced-learn.
    ensembles: list[str] = field(default_factory=lambda: list(DEFAULT_ENSEMBLES))
    # Focal-loss MLP, unsupervised / semi-supervised anomaly detectors and the
    # (fixed) v1 pipeline: SMOTE -> denoising autoencoder -> MLP.
    special: list[str] = field(default_factory=lambda: list(DEFAULT_SPECIAL))
    # Target minority/majority ratio after over- or under-sampling (1.0 = fully balanced).
    sampling_ratio: float = 1.0
    # How the decision threshold is chosen from out-of-fold predictions:
    # "f1", "f2" (recall-weighted) or "cost" (minimum expected cost).
    threshold_objective: str = "f1"
    # Recall levels at which precision is reported, and vice versa.
    recall_targets: list[float] = field(default_factory=lambda: [0.8, 0.9])


@dataclass
class ExperimentsConfig:
    # Sensitivity of resampling to the target minority/majority ratio.
    ratio_grid: list[float] = field(default_factory=lambda: [0.01, 0.05, 0.1, 0.25, 0.5, 1.0])
    ratio_strategies: list[str] = field(default_factory=lambda: ["smote", "random_under"])
    ratio_models: list[str] = field(default_factory=lambda: ["logreg", "xgboost"])
    # Methods re-evaluated on a temporal split (train early, test late).
    temporal_methods: list[str] = field(
        default_factory=lambda: [
            "none+xgboost",
            "class_weight+xgboost",
            "smote+xgboost",
            "random_under+xgboost",
            "none+logreg",
            "smote+logreg",
            "balanced_rf",
            "isolation_forest",
        ]
    )


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    experiments: ExperimentsConfig = field(default_factory=ExperimentsConfig)
    # Per-model hyper-parameter overrides, e.g. {"xgboost": {"n_estimators": 500}}.
    model_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    output_dir: str = "results"
    reports_dir: str = "reports"
    seed: int = 42
    n_jobs: int = -1

    @property
    def out(self) -> Path:
        return Path(self.output_dir)

    @property
    def reports(self) -> Path:
        return Path(self.reports_dir)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


_SECTIONS = {
    "data": DataConfig,
    "cv": CVConfig,
    "cost": CostConfig,
    "benchmark": BenchmarkConfig,
    "experiments": ExperimentsConfig,
}


def _build(cls, values: dict[str, Any]):
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def config_from_dict(values: dict[str, Any]) -> Config:
    values = dict(values or {})
    kwargs: dict[str, Any] = {
        name: _build(cls, values.pop(name, None) or {}) for name, cls in _SECTIONS.items()
    }
    top = {f.name for f in dataclasses.fields(Config)} - set(_SECTIONS)
    unknown = set(values) - top
    if unknown:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")
    kwargs.update(values)
    return Config(**kwargs)


def apply_overrides(cfg: Config, overrides: list[str] | None) -> Config:
    """Apply ``section.key=value`` overrides (values parsed as YAML)."""
    if not overrides:
        return cfg
    values = cfg.to_dict()
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        parts = dotted.strip().split(".")
        target = values
        for p in parts[:-1]:
            if p not in target or not isinstance(target[p], dict):
                if parts[0] == "model_params":  # free-form section
                    target = target.setdefault(p, {})
                    continue
                raise ValueError(f"Unknown config section in override {item!r}")
            target = target[p]
        if parts[0] != "model_params" and parts[-1] not in target:
            raise ValueError(f"Unknown config key in override {item!r}")
        target[parts[-1]] = yaml.safe_load(raw)
    return config_from_dict(values)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    if path is None:
        cfg = Config()
    else:
        with open(path) as f:
            cfg = config_from_dict(yaml.safe_load(f) or {})
    return apply_overrides(cfg, overrides)
