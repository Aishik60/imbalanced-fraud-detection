"""Classifiers, imbalance-aware ensembles and anomaly detectors.

Every estimator built here exposes the same scoring call,
:func:`predict_scores`, which returns one number per transaction where higher
means "more likely fraud". For classifiers that is ``P(fraud)``; for anomaly
detectors it is an anomaly score (not a probability).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from .deep import AutoencoderAnomalyDetector, TorchMLPClassifier, V1DAEPipeline

BASE_MODELS = {
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "mlp": "MLP (PyTorch)",
}
ENSEMBLES = {
    "balanced_rf": "Balanced Random Forest",
    "easy_ensemble": "EasyEnsemble",
    "rusboost": "RUSBoost",
    "balanced_bagging": "Balanced Bagging",
}
SPECIAL = {
    "focal_mlp": "MLP + focal loss",
    "isolation_forest": "Isolation Forest (unsupervised)",
    "autoencoder_anomaly": "Autoencoder anomaly detector",
    "v1_dae_pipeline": "v1: SMOTE -> DAE -> MLP (fixed)",
}
# Methods whose output is an anomaly score rather than a probability.
SCORE_ONLY = {"isolation_forest", "autoencoder_anomaly"}


def _params(defaults: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    return {**defaults, **(overrides or {})}


def make_model(
    name: str,
    weighted: bool = False,
    y: np.ndarray | None = None,
    seed: int = 42,
    n_jobs: int = -1,
    params: dict[str, Any] | None = None,
):
    """Base classifier. ``weighted=True`` turns on cost-sensitive class weights."""
    if name == "logreg":
        p = _params({"C": 1.0, "max_iter": 2000}, params)
        return LogisticRegression(
            class_weight="balanced" if weighted else None, random_state=seed, **p
        )
    if name == "random_forest":
        # 100 trees on 50% bootstrap samples: about 5x faster than 200 full-sample trees on
        # 200k-450k rows in a full-size rehearsal (random forest dominated the run time).
        p = _params(
            {
                "n_estimators": 100,
                "min_samples_leaf": 2,
                "max_features": "sqrt",
                "max_samples": 0.5,
            },
            params,
        )
        return RandomForestClassifier(
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=n_jobs,
            random_state=seed,
            **p,
        )
    if name == "xgboost":
        from xgboost import XGBClassifier

        p = _params(
            {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "max_depth": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 1,
                "tree_method": "hist",
            },
            params,
        )
        spw = 1.0
        if weighted and y is not None:
            spw = float(np.sum(y == 0) / max(np.sum(y == 1), 1))
        return XGBClassifier(
            scale_pos_weight=spw, eval_metric="aucpr", n_jobs=n_jobs, random_state=seed, **p
        )
    if name == "mlp":
        p = _params({}, params)
        return TorchMLPClassifier(loss="weighted" if weighted else "bce", random_state=seed, **p)
    raise KeyError(f"Unknown model {name!r}; choose from {sorted(BASE_MODELS)}")


def make_ensemble(
    name: str, seed: int = 42, n_jobs: int = -1, params: dict[str, Any] | None = None
):
    """Ensembles from imbalanced-learn that balance each member's training sample."""
    from imblearn.ensemble import (
        BalancedBaggingClassifier,
        BalancedRandomForestClassifier,
        EasyEnsembleClassifier,
        RUSBoostClassifier,
    )

    if name == "balanced_rf":
        p = _params(
            {
                "n_estimators": 300,
                "sampling_strategy": "all",
                "replacement": True,
                "bootstrap": False,
            },
            params,
        )
        return BalancedRandomForestClassifier(n_jobs=n_jobs, random_state=seed, **p)
    if name == "easy_ensemble":
        p = _params({"n_estimators": 20}, params)
        return EasyEnsembleClassifier(n_jobs=n_jobs, random_state=seed, **p)
    if name == "rusboost":
        p = _params({"n_estimators": 200, "learning_rate": 0.5}, params)
        return RUSBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3), random_state=seed, **p
        )
    if name == "balanced_bagging":
        p = _params({"n_estimators": 50}, params)
        return BalancedBaggingClassifier(
            estimator=DecisionTreeClassifier(), n_jobs=n_jobs, random_state=seed, **p
        )
    raise KeyError(f"Unknown ensemble {name!r}; choose from {sorted(ENSEMBLES)}")


class IsolationForestScorer(BaseEstimator):
    """Isolation Forest fit on all training rows without labels (unsupervised).

    Anomalies are isolated by fewer random splits; ``-score_samples`` turns
    sklearn's "higher = more normal" score into "higher = more suspicious".
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_samples: int | str = "auto",
        random_state: int = 0,
        n_jobs: int = -1,
    ):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        ).fit(X)
        return self

    def score_samples(self, X) -> np.ndarray:
        return -self.model_.score_samples(X)


def make_special(name: str, seed: int = 42, n_jobs: int = -1, params: dict[str, Any] | None = None):
    if name == "focal_mlp":
        return TorchMLPClassifier(loss="focal", random_state=seed, **_params({}, params))
    if name == "isolation_forest":
        return IsolationForestScorer(random_state=seed, n_jobs=n_jobs, **_params({}, params))
    if name == "autoencoder_anomaly":
        return AutoencoderAnomalyDetector(random_state=seed, **_params({}, params))
    if name == "v1_dae_pipeline":
        return V1DAEPipeline(random_state=seed, **_params({}, params))
    raise KeyError(f"Unknown special method {name!r}; choose from {sorted(SPECIAL)}")


def predict_scores(estimator, X) -> np.ndarray:
    """Fraud score per row (higher = more likely fraud)."""
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X))[:, 1].astype(np.float64)
    if hasattr(estimator, "score_samples"):
        return np.asarray(estimator.score_samples(X), dtype=np.float64)
    raise TypeError(f"{type(estimator).__name__} has neither predict_proba nor score_samples")
