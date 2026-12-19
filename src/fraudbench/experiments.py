"""The three experiments and the analysis that turns their predictions into
tables and figures.

* ``main``     - every strategy x every model, plus ensembles, focal loss,
                 anomaly detectors and the v1 pipeline; stratified split.
* ``ratio``    - how much to resample: SMOTE / random under-sampling at
                 several minority:majority ratios (CV only).
* ``temporal`` - a few representative methods re-run with train = earlier
                 transactions, test = later ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import benchmark as B
from . import metrics as M
from . import plots
from . import stats as S
from .config import Config
from .data import Dataset, download, load_dataset, split_indices
from .strategies import STRATEGIES
from .utils import get_logger, save_json

log = get_logger()


def get_data(cfg: Config, allow_download: bool = True) -> Dataset:
    from pathlib import Path

    if allow_download and not Path(cfg.data.path).exists():
        download(cfg.data.url, cfg.data.path)
    return load_dataset(cfg.data, cfg.seed)


def main_split(cfg: Config, ds: Dataset):
    return split_indices(ds, cfg.data.test_size, cfg.data.split, cfg.seed)


def run_main(cfg: Config, ds: Dataset):
    tr, te = main_split(cfg, ds)
    methods = B.main_methods(cfg)
    B.run(cfg, ds, methods, "main", tr, te)
    return B.evaluate(cfg, ds, methods, "main")


def run_ratio(cfg: Config, ds: Dataset):
    tr, te = main_split(cfg, ds)
    methods = B.ratio_methods(cfg)
    B.run(cfg, ds, methods, "ratio", tr, te, include_test=False)
    return B.evaluate(cfg, ds, methods, "ratio")


def run_temporal(cfg: Config, ds: Dataset):
    tr, te = split_indices(ds, cfg.data.test_size, "temporal", cfg.seed)
    methods = [B.parse_method(n) for n in cfg.experiments.temporal_methods]
    B.run(cfg, ds, methods, "temporal", tr, te)
    return B.evaluate(cfg, ds, methods, "temporal")


# ------------------------------------------------------------------ analysis
def _table(summary: pd.DataFrame, metric: str, strategies, models) -> pd.DataFrame:
    grid = summary[summary["kind"] == "grid"]
    t = grid.pivot_table(index="strategy", columns="model", values=metric)
    rows = [s for s in strategies if s in t.index]
    cols = [m for m in models if m in t.columns]
    t = t.loc[rows, cols]
    t.index = [STRATEGIES[s].label for s in t.index]
    return t.loc[t.mean(axis=1).sort_values(ascending=False).index]


def _markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    out = [
        "| " + " | ".join([df.index.name or "", *map(str, cols)]) + " |",
        "|" + "---|" + "---:|" * len(cols),
    ]
    for idx, row in df.iterrows():
        cells = [
            floatfmt.format(v)
            if isinstance(v, (float, np.floating)) and not np.isnan(v)
            else ("" if isinstance(v, float) and np.isnan(v) else str(v))
            for v in row
        ]
        out.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def analyze(cfg: Config, ds: Dataset) -> dict:
    """Read the saved summaries / predictions and write figures + tables."""
    out, figs = cfg.out, cfg.reports / "figures"
    b = cfg.benchmark
    summary = pd.read_csv(out / "main_summary.csv")
    fold_df = pd.read_csv(out / "main_fold_metrics.csv")
    analysis: dict = {"data": ds.stats}

    # EDA
    hour = ((ds.time // 3600) % 24).astype(int)
    plots.class_balance(ds.y, figs / "eda_class_balance.png")
    plots.amount_by_class(ds.amount, ds.y, figs / "eda_amount_by_class.png")
    plots.fraud_rate_by_hour(hour, ds.y, figs / "eda_fraud_rate_by_hour.png")
    plots.resampling_demo(figs / "resampling_demo.png", cfg.seed)

    # 1) strategy x model heatmaps
    for metric, title in (
        ("test_pr_auc", "Test PR-AUC by strategy and model"),
        ("cv_pr_auc", "Cross-validated PR-AUC (5-fold mean)"),
        ("test_f1", "Test F1 at the tuned threshold"),
    ):
        t = _table(summary, metric, b.strategies, b.models)
        plots.heatmap(t, title, figs / f"heatmap_{metric}.png")
        t.to_csv(out / f"table_{metric}.csv")

    # 2) statistics over grid strategies (blocks = model x fold)
    grid_folds = fold_df[fold_df["kind"] == "grid"]
    fr = S.friedman_nemenyi(grid_folds, "pr_auc", "strategy", ("model", "fold"))
    ranks = fr["avg_ranks"].rename(index=lambda s: STRATEGIES[s].label)
    plots.cd_diagram(
        ranks,
        fr["cd"],
        f"Average rank of strategies by CV PR-AUC (Friedman p = {fr['p_value']:.1e}, "
        f"{fr['n_blocks']} model x fold blocks)",
        figs / "cd_diagram.png",
    )
    wil = S.wilcoxon_vs_baseline(grid_folds, "none", "pr_auc")
    wil["strategy"] = wil["strategy"].map(lambda s: STRATEGIES[s].label)
    wil.to_csv(out / "wilcoxon_vs_none.csv", index=False)
    analysis["friedman"] = {k: v for k, v in fr.items() if k != "avg_ranks"}
    analysis["avg_ranks"] = ranks.round(3).to_dict()
    per_model = {}
    for model in b.models:
        sub = grid_folds[grid_folds["model"] == model]
        if sub["fold"].nunique() >= 2:
            per_model[model] = (
                S.friedman_nemenyi(sub, "pr_auc", "strategy", ("fold",))["avg_ranks"]
                .round(2)
                .to_dict()
            )
    analysis["avg_ranks_per_model"] = per_model

    # 3) threshold effect: F1 at 0.5 vs at the tuned threshold
    rows = []
    for model in [m for m in ("logreg", "xgboost") if m in b.models]:
        for s in b.strategies:
            r = summary[
                (summary["kind"] == "grid")
                & (summary["strategy"] == s)
                & (summary["model"] == model)
            ]
            if len(r):
                rows.append(
                    {
                        "facet": model,
                        "row": STRATEGIES[s].label,
                        "f1_05": r["test_f1_at_0.5"].iloc[0],
                        "f1_tuned": r["test_f1"].iloc[0],
                    }
                )
    if rows:
        thr = pd.DataFrame(rows)
        order = thr.groupby("row")["f1_tuned"].mean().sort_values(ascending=False).index
        thr["row"] = pd.Categorical(thr["row"], order)
        thr = thr.sort_values(["facet", "row"])
        thr["facet"] = thr["facet"].map({"logreg": "Logistic regression", "xgboost": "XGBoost"})
        plots.grouped_bars(
            thr,
            ["f1_05", "f1_tuned"],
            ["threshold 0.5", "threshold tuned on CV"],
            "Test F1: default threshold vs tuned threshold",
            "F1 (fraud class)",
            figs / "threshold_effect.png",
            facet="facet",
            xlim=(0, 1),
        )

    # 4) PR curves: best method of each family on test
    store = B.PredictionStore(out / "raw")
    best = (
        summary.dropna(subset=["test_pr_auc"])
        .sort_values("test_pr_auc", ascending=False)
        .groupby("family", sort=False)
        .head(1)
        .head(6)
    )
    curves = {}
    for _, r in best.iterrows():
        d = store.load("main", r["method"], "test")
        curves[f"{r['family']}: {r['method']}"] = (ds.y[d["idx"]], d["scores"])
    plots.pr_curves(
        curves,
        ds.y.mean(),
        "Precision-recall on the test set (best method per family)",
        figs / "pr_curves.png",
    )

    # 5) calibration and the under-sampling correction (XGBoost)
    cal, brier = {}, {}
    train_idx, _ = main_split(cfg, ds)
    n_neg_train = int((ds.y[train_idx] == 0).sum())
    for name, label in (
        ("none+xgboost", "no treatment"),
        ("smote+xgboost", "SMOTE"),
        ("random_under+xgboost", "random under-sampling"),
    ):
        if store.exists("main", name, "test"):
            d = store.load("main", name, "test")
            y, p = ds.y[d["idx"]], d["scores"]
            cal[label] = (y, p)
            brier[label] = M.brier(y, p)
            if name == "random_under+xgboost":
                beta = (int(d["n_fit"]) - int(d["n_fit_pos"])) / n_neg_train
                pc = M.undersampling_correction(p, beta)
                cal["under-sampling, corrected"] = (y, pc)
                brier["under-sampling, corrected"] = M.brier(y, pc)
                amt = ds.amount[d["idx"]]
                adm = cfg.cost.admin_cost
                analysis["undersampling_correction"] = {
                    "beta": beta,
                    "savings_bayes_raw": M.savings(
                        M.cost_of(y, M.bayes_cost_decisions(p, amt, adm), amt, adm), y, amt
                    ),
                    "savings_bayes_corrected": M.savings(
                        M.cost_of(y, M.bayes_cost_decisions(pc, amt, adm), amt, adm), y, amt
                    ),
                }
    if cal:
        plots.reliability(
            cal, "Calibration of XGBoost probabilities (test set)", figs / "calibration.png"
        )
        analysis["brier"] = brier

    # 6) cost: savings of the top methods
    probabilistic = summary.dropna(subset=["test_savings_bayes"])
    top = (
        probabilistic.sort_values("test_savings_cost_threshold", ascending=False)
        .head(12)
        .set_index("method")
    )
    plots.grouped_bars(
        top[["test_savings_cost_threshold", "test_savings_bayes"]],
        ["test_savings_cost_threshold", "test_savings_bayes"],
        ["one global threshold (min cost on CV)", "per transaction: flag if P x Amount >= EUR 5"],
        f"Money saved vs. flagging nothing (alert cost EUR {cfg.cost.admin_cost:g})",
        "savings (share of fraud losses avoided)",
        figs / "cost_savings.png",
    )

    # 7) fit time vs quality
    ok = summary.dropna(subset=["test_pr_auc", "fit_seconds"])
    total_s = ok["fit_seconds"] + ok["resample_seconds"].fillna(0)
    notable = list(ok.head(5)["method"]) + [
        "v1_dae_pipeline",
        "none+logreg",
        "isolation_forest",
        "balanced_rf",
    ]
    plots.scatter_labeled(
        total_s.clip(lower=0.01),
        ok["test_pr_auc"],
        ok["method"],
        "Training time vs test PR-AUC (one fit on the full training split)",
        "seconds (resampling + fit, log scale)",
        "test PR-AUC",
        figs / "time_vs_prauc.png",
        annotate=notable,
    )

    # 8) ratio sensitivity
    ratio_path = out / "ratio_summary.csv"
    if ratio_path.exists():
        rs = pd.read_csv(ratio_path)
        e = cfg.experiments
        series, errs, refs = {}, {}, {}
        for s in e.ratio_strategies:
            for m in e.ratio_models:
                sub = rs[(rs["strategy"] == s) & (rs["model"] == m)].sort_values("ratio")
                if len(sub):
                    key = f"{STRATEGIES[s].label} + {m}"
                    series[key] = sub["cv_pr_auc"].tolist()
                    errs[key] = sub["cv_pr_auc_std"].tolist()
                    x = sub["ratio"].tolist()
        for m in e.ratio_models:
            r = summary[summary["method"] == f"none+{m}"]
            if len(r):
                refs[f"no treatment + {m}"] = float(r["cv_pr_auc"].iloc[0])
        if series:
            plots.lines(
                x,
                series,
                "How much to resample? CV PR-AUC vs target minority:majority ratio",
                "minority / majority ratio after resampling (log scale)",
                "CV PR-AUC",
                figs / "ratio_sensitivity.png",
                refs=refs,
                logx=True,
                errors=errs,
            )

    # 9) temporal vs random split
    temp_path = out / "temporal_summary.csv"
    if temp_path.exists():
        ts = pd.read_csv(temp_path).set_index("method")
        ms = summary.set_index("method")
        common = [m for m in cfg.experiments.temporal_methods if m in ts.index and m in ms.index]
        d = pd.DataFrame(
            {"random": ms.loc[common, "test_pr_auc"], "temporal": ts.loc[common, "test_pr_auc"]}
        )
        d = d.sort_values("random", ascending=False)
        plots.dumbbell(
            d,
            "random",
            "temporal",
            ("random (stratified) split", "temporal split"),
            "Test PR-AUC: random split vs. train-on-past / test-on-future",
            "test PR-AUC",
            figs / "temporal_vs_random.png",
        )
        d.to_csv(out / "temporal_vs_random.csv")

    # Markdown tables for the report / README
    cols = {
        "label": "Method",
        "family": "Family",
        "cv_pr_auc": "CV PR-AUC",
        "test_pr_auc": "Test PR-AUC",
        "test_roc_auc": "Test ROC-AUC",
        "test_precision": "Precision",
        "test_recall": "Recall",
        "test_f1": "F1",
        "test_mcc": "MCC",
        "test_savings_cost_threshold": "Savings",
    }
    top_tbl = summary.head(15)[list(cols)].rename(columns=cols).set_index("Method")
    fam = (
        summary.sort_values("test_pr_auc", ascending=False)
        .groupby("family", sort=False)
        .head(1)[list(cols)]
        .rename(columns=cols)
        .set_index("Method")
    )
    (cfg.reports / "tables.md").write_text(
        "## Top 15 methods (test PR-AUC)\n\n"
        + _markdown(top_tbl)
        + "\n\n## Best method per family\n\n"
        + _markdown(fam)
        + "\n\n## Wilcoxon vs. no treatment (CV PR-AUC, Holm-corrected)\n\n"
        + _markdown(wil.set_index("strategy"))
        + "\n"
    )
    save_json(analysis, out / "analysis.json")
    log.info("Analysis written to %s and %s", out, figs)
    return analysis
