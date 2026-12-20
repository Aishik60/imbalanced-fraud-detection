"""Benchmark runner and evaluation.

Protocol (the same for every method, so comparisons are fair):

1. Split the data once into **train (80%)** and **test (20%)** - stratified
   by class, or by time for the temporal experiment.
2. Inside train, run **stratified 5-fold cross-validation**. In each fold the
   scaler is fit on the training part only, the imbalance strategy is applied
   to the training part only, the model is fit, and the held-out part is
   scored. The out-of-fold (OOF) scores give CV metrics and are where the
   **decision threshold** is chosen.
3. Refit on the whole train split and score the untouched **test** split.
   Test metrics use the threshold chosen in step 2: the test set is never
   used to make any choice.

Engineering:

* Resampled training sets are computed once per (fold, strategy) and reused
  by all models, which saves most of the cost of slow samplers.
* Every (method, fold) prediction is written to ``results/raw/`` as soon as
  it is computed. Re-running skips finished work, so a long run can be
  interrupted and resumed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from . import metrics as M
from .config import Config
from .data import Dataset
from .models import (
    BASE_MODELS,
    ENSEMBLES,
    SCORE_ONLY,
    SPECIAL,
    make_ensemble,
    make_model,
    make_special,
    predict_scores,
)
from .strategies import STRATEGIES, get_strategy, resample
from .utils import Timer, get_logger, set_seed

log = get_logger()


# ----------------------------------------------------------------- methods
@dataclass(frozen=True)
class Method:
    name: str
    kind: str  # "grid" | "ensemble" | "special"
    family: str
    label: str
    strategy: str | None = None
    model: str | None = None
    ratio: float = 1.0

    @property
    def probabilistic(self) -> bool:
        return self.name not in SCORE_ONLY


def grid_method(strategy: str, model: str, ratio: float = 1.0) -> Method:
    s = get_strategy(strategy)
    if model not in BASE_MODELS:
        raise KeyError(f"Unknown model {model!r}")
    tag = f"{strategy}@{ratio:g}" if (s.uses_ratio and ratio < 1.0) else strategy
    label = f"{s.label} + {BASE_MODELS[model]}" + (f" (ratio {ratio:g})" if tag != strategy else "")
    return Method(f"{tag}+{model}", "grid", s.family, label, strategy, model, ratio)


def parse_method(name: str) -> Method:
    """``"smote+xgboost"``, ``"smote@0.1+logreg"``, ``"balanced_rf"``, ``"isolation_forest"``..."""
    if name in ENSEMBLES:
        return Method(name, "ensemble", "ensemble", ENSEMBLES[name])
    if name in SPECIAL:
        family = {"focal_mlp": "cost-sensitive", "v1_dae_pipeline": "v1 pipeline"}.get(
            name, "anomaly detection"
        )
        return Method(name, "special", family, SPECIAL[name])
    if "+" not in name:
        raise KeyError(f"Cannot parse method {name!r}")
    strat, model = name.split("+", 1)
    ratio = 1.0
    if "@" in strat:
        strat, r = strat.split("@", 1)
        ratio = float(r)
    return grid_method(strat, model, ratio)


def main_methods(cfg: Config) -> list[Method]:
    b = cfg.benchmark
    out = [grid_method(s, m, b.sampling_ratio) for s in b.strategies for m in b.models]
    out += [parse_method(e) for e in b.ensembles]
    out += [parse_method(s) for s in b.special]
    return out


def ratio_methods(cfg: Config) -> list[Method]:
    e = cfg.experiments
    return [
        grid_method(s, m, r)
        for s in e.ratio_strategies
        for m in e.ratio_models
        for r in e.ratio_grid
    ]


# ------------------------------------------------------------- prediction store
class PredictionStore:
    """One ``.npz`` per (experiment, method, part) under ``results/raw/``."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, tag: str, method: str, part: str) -> Path:
        return self.root / tag / method.replace("/", "_") / f"{part}.npz"

    def exists(self, tag: str, method: str, part: str) -> bool:
        return self.path(tag, method, part).exists()

    def save(self, tag: str, method: str, part: str, **arrays) -> None:
        p = self.path(tag, method, part)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(p)

    def load(self, tag: str, method: str, part: str) -> dict[str, np.ndarray]:
        with np.load(self.path(tag, method, part)) as d:
            return {k: d[k] for k in d.files}


# ----------------------------------------------------------------- running
def make_parts(
    cfg: Config,
    ds: Dataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    include_cv: bool = True,
    include_test: bool = True,
):
    """List of (part_name, fit_idx, eval_idx) - CV folds inside train, then train -> test."""
    parts = []
    if include_cv:
        skf = StratifiedKFold(n_splits=cfg.cv.n_splits, shuffle=True, random_state=cfg.seed)
        for k, (tr, va) in enumerate(skf.split(train_idx, ds.y[train_idx])):
            parts.append((f"fold{k}", train_idx[tr], train_idx[va]))
    if include_test:
        parts.append(("test", train_idx, test_idx))
    return parts


def _fit_score(method: Method, cfg: Config, X_fit, y_fit, X_eval):
    seed, n_jobs = cfg.seed, cfg.n_jobs
    if method.kind == "grid":
        est = make_model(
            method.model,
            weighted=get_strategy(method.strategy).weighted,
            y=y_fit,
            seed=seed,
            n_jobs=n_jobs,
            params=cfg.model_params.get(method.model),
        )
    elif method.kind == "ensemble":
        est = make_ensemble(method.name, seed, n_jobs, cfg.model_params.get(method.name))
    else:
        est = make_special(method.name, seed, n_jobs, cfg.model_params.get(method.name))
    with Timer() as t:
        est.fit(X_fit, y_fit)
    return predict_scores(est, X_eval), t.seconds


def run(
    cfg: Config,
    ds: Dataset,
    methods: list[Method],
    tag: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    include_cv: bool = True,
    include_test: bool = True,
) -> None:
    """Fit and score every method on every part, skipping work already on disk."""
    store = PredictionStore(cfg.out / "raw")
    parts = make_parts(cfg, ds, train_idx, test_idx, include_cv, include_test)
    total = len(parts) * len(methods)
    done = sum(store.exists(tag, m.name, p) for p, _, _ in parts for m in methods)
    log.info(
        "[%s] %d methods x %d parts = %d fits (%d already done)",
        tag,
        len(methods),
        len(parts),
        total,
        done,
    )

    for part, fit_idx, eval_idx in parts:
        set_seed(cfg.seed)
        scaler = StandardScaler().fit(ds.X[fit_idx])
        # float32: less memory and slightly faster nearest-neighbour samplers; trees use float32 internally anyway
        X_fit = scaler.transform(ds.X[fit_idx]).astype(np.float32)
        X_eval = scaler.transform(ds.X[eval_idx]).astype(np.float32)
        y_fit = ds.y[fit_idx]

        groups: dict[tuple[str, float], list[Method]] = defaultdict(list)
        others = []
        for m in methods:
            if store.exists(tag, m.name, part):
                continue
            if m.kind == "grid":
                groups[(m.strategy, m.ratio)].append(m)
            else:
                others.append(m)

        for (strategy, ratio), ms in groups.items():
            with Timer() as t_res:
                X_res, y_res = resample(strategy, X_fit, y_fit, ratio, cfg.seed, cfg.n_jobs)
            log.info(
                "[%s/%s] %s ratio=%g: %d -> %d rows (%d frauds) in %.1fs",
                tag,
                part,
                strategy,
                ratio,
                len(y_fit),
                len(y_res),
                int(y_res.sum()),
                t_res.seconds,
            )
            for m in ms:
                scores, fit_s = _fit_score(m, cfg, X_res, y_res, X_eval)
                store.save(
                    tag,
                    m.name,
                    part,
                    idx=eval_idx,
                    scores=scores,
                    fit_seconds=fit_s,
                    resample_seconds=t_res.seconds,
                    n_fit=len(y_res),
                    n_fit_pos=int(y_res.sum()),
                )
                done += 1
                log.info(
                    "[%s/%s] (%d/%d) %-34s fit %.1fs  PR-AUC %.3f",
                    tag,
                    part,
                    done,
                    total,
                    m.name,
                    fit_s,
                    M.pr_auc(ds.y[eval_idx], scores),
                )
        for m in others:
            scores, fit_s = _fit_score(m, cfg, X_fit, y_fit, X_eval)
            store.save(
                tag,
                m.name,
                part,
                idx=eval_idx,
                scores=scores,
                fit_seconds=fit_s,
                resample_seconds=0.0,
                n_fit=len(y_fit),
                n_fit_pos=int(y_fit.sum()),
            )
            done += 1
            log.info(
                "[%s/%s] (%d/%d) %-34s fit %.1fs  PR-AUC %.3f",
                tag,
                part,
                done,
                total,
                m.name,
                fit_s,
                M.pr_auc(ds.y[eval_idx], scores),
            )


# --------------------------------------------------------------- evaluation
def collect(cfg: Config, ds: Dataset, method: Method, tag: str, parts: list[str]):
    store = PredictionStore(cfg.out / "raw")
    return {p: store.load(tag, method.name, p) for p in parts if store.exists(tag, method.name, p)}


def evaluate(
    cfg: Config, ds: Dataset, methods: list[Method], tag: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(fold_metrics, summary)`` for one experiment and save them as CSV."""
    b, admin = cfg.benchmark, cfg.cost.admin_cost
    fold_parts = [f"fold{k}" for k in range(cfg.cv.n_splits)]
    fold_rows, rows = [], []
    for m in methods:
        preds = collect(cfg, ds, m, tag, [*fold_parts, "test"])
        folds = [preds[p] for p in fold_parts if p in preds]
        base = {
            "method": m.name,
            "label": m.label,
            "kind": m.kind,
            "family": m.family,
            "strategy": m.strategy or m.name,
            "model": m.model or "-",
            "ratio": m.ratio,
        }
        for p in fold_parts:
            if p in preds:
                y = ds.y[preds[p]["idx"]]
                fold_rows.append(
                    {
                        **base,
                        "fold": p,
                        "pr_auc": M.pr_auc(y, preds[p]["scores"]),
                        "roc_auc": M.roc_auc(y, preds[p]["scores"]),
                    }
                )
        if not folds and "test" not in preds:
            continue
        row = dict(base)
        threshold = 0.5
        if folds:
            idx = np.concatenate([f["idx"] for f in folds])
            s = np.concatenate([f["scores"] for f in folds])
            y, amt = ds.y[idx], ds.amount[idx]
            per_fold = [M.pr_auc(ds.y[f["idx"]], f["scores"]) for f in folds]
            row.update(
                cv_pr_auc=float(np.mean(per_fold)),
                cv_pr_auc_std=float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else 0.0,
                cv_roc_auc=float(np.mean([M.roc_auc(ds.y[f["idx"]], f["scores"]) for f in folds])),
                cv_folds=len(folds),
            )
            threshold = M.choose_threshold(y, s, b.threshold_objective, amt, admin)
            t_cost = M.min_cost_threshold(y, s, amt, admin)
            cv_t = M.threshold_metrics(y, s, threshold)
            row.update(cv_f1=cv_t["f1"], cv_precision=cv_t["precision"], cv_recall=cv_t["recall"])
        else:
            t_cost = None
        if "test" in preds:
            te = preds["test"]
            y, s, amt = ds.y[te["idx"]], te["scores"], ds.amount[te["idx"]]
            row.update(
                test_pr_auc=M.pr_auc(y, s),
                test_roc_auc=M.roc_auc(y, s),
                fit_seconds=float(te["fit_seconds"]),
                resample_seconds=float(te["resample_seconds"]),
                n_fit=int(te["n_fit"]),
                n_fit_pos=int(te["n_fit_pos"]),
            )
            for target in b.recall_targets:
                row[f"precision_at_recall_{target:g}"] = M.precision_at_recall(y, s, target)
            tm = M.threshold_metrics(y, s, threshold, amt, admin)
            row.update({f"test_{k}": v for k, v in tm.items()})
            if t_cost is not None:
                row["test_savings_cost_threshold"] = M.threshold_metrics(y, s, t_cost, amt, admin)[
                    "savings"
                ]
            if m.probabilistic:
                t05 = M.threshold_metrics(y, s, 0.5, amt, admin)
                row.update(
                    {
                        f"test_{k}_at_0.5": t05[k]
                        for k in ("precision", "recall", "f1", "alerts", "savings")
                    }
                )
                row["test_brier"] = M.brier(y, s)
                flags = M.bayes_cost_decisions(s, amt, admin)
                row["test_savings_bayes"] = M.savings(M.cost_of(y, flags, amt, admin), y, amt)
        rows.append(row)
    fold_df = pd.DataFrame(fold_rows)
    summary = pd.DataFrame(rows)
    if "test_pr_auc" in summary:
        summary = summary.sort_values("test_pr_auc", ascending=False, na_position="last")
    elif "cv_pr_auc" in summary:
        summary = summary.sort_values("cv_pr_auc", ascending=False)
    cfg.out.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(cfg.out / f"{tag}_fold_metrics.csv", index=False)
    summary.to_csv(cfg.out / f"{tag}_summary.csv", index=False, float_format="%.6g")
    return fold_df, summary


def strategy_names() -> list[str]:
    return list(STRATEGIES)
