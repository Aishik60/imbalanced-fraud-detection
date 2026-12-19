"""Write ``reports/REPORT.md`` and the README results block from saved results.

Every sentence with a number in it is computed from ``results/*.csv`` and
``results/analysis.json``, so the report is always in sync with the run that
produced it. Re-run ``fraudbench report`` after any experiment.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .strategies import STRATEGIES
from .utils import load_json

FIG = "figures"


def _f(x, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def _row(summary: pd.DataFrame, method: str) -> pd.Series | None:
    r = summary[summary["method"] == method]
    return None if r.empty else r.iloc[0]


def _md_table(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    head = "| " + " | ".join(df.columns) + " |"
    # Text columns left-aligned, numbers right-aligned. (A dtype == object test misses
    # pandas' string dtype, which pandas 3 uses for text by default.)
    sep = (
        "|"
        + "|".join("---:" if pd.api.types.is_numeric_dtype(df[c]) else "---" for c in df.columns)
        + "|"
    )
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else fmt.get(c, "{:.3f}").format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def findings(cfg: Config) -> dict:
    """Headline numbers, each computed from the saved results."""
    out = cfg.out
    s = pd.read_csv(out / "main_summary.csv")
    a = load_json(out / "analysis.json")
    f: dict = {"n_methods": len(s), "data": a.get("data", {})}
    best = s.iloc[0]
    f["best"] = {
        "method": best["method"],
        "label": best["label"],
        "test_pr_auc": best["test_pr_auc"],
        "cv_pr_auc": best.get("cv_pr_auc"),
        "cv_std": best.get("cv_pr_auc_std"),
        "precision": best.get("test_precision"),
        "recall": best.get("test_recall"),
        "f1": best.get("test_f1"),
        "alerts": best.get("test_alerts"),
        "savings": best.get("test_savings_cost_threshold"),
    }
    grid = s[s["kind"] == "grid"]
    # resampling vs none, per model
    per_model = []
    for model in cfg.benchmark.models:
        g = grid[grid["model"] == model]
        none = g[g["strategy"] == "none"]
        if none.empty:
            continue
        top = g.sort_values("cv_pr_auc", ascending=False).iloc[0]
        per_model.append(
            {
                "model": model,
                "none_cv": float(none["cv_pr_auc"].iloc[0]),
                "none_test": float(none["test_pr_auc"].iloc[0]),
                "best_strategy": top["strategy"],
                "best_cv": float(top["cv_pr_auc"]),
                "best_test": float(top["test_pr_auc"]),
            }
        )
    f["per_model"] = per_model
    wil_path = out / "wilcoxon_vs_none.csv"
    if wil_path.exists():
        w = pd.read_csv(wil_path)
        f["significantly_better"] = w[(w["p_holm"] < 0.05) & (w["mean_diff"] > 0)][
            "strategy"
        ].tolist()
        f["significantly_worse"] = w[(w["p_holm"] < 0.05) & (w["mean_diff"] < 0)][
            "strategy"
        ].tolist()
        f["n_compared"] = len(w)
    f["friedman"] = a.get("friedman")
    f["avg_ranks"] = a.get("avg_ranks")
    # threshold effect
    if "test_f1_at_0.5" in grid:
        resampled = grid[grid["strategy"] != "none"]
        f["threshold"] = {
            "mean_gain_all": float((grid["test_f1"] - grid["test_f1_at_0.5"]).mean()),
            "mean_f1_05_resampled": float(resampled["test_f1_at_0.5"].mean()),
            "mean_f1_tuned_resampled": float(resampled["test_f1"].mean()),
            "mean_precision_05_resampled": float(resampled["test_precision_at_0.5"].mean()),
        }
        for name in ("smote+logreg", "none+logreg"):
            r = _row(s, name)
            if r is not None:
                f["threshold"][name] = {
                    k: float(r[k])
                    for k in (
                        "test_precision_at_0.5",
                        "test_recall_at_0.5",
                        "test_alerts_at_0.5",
                        "test_precision",
                        "test_recall",
                        "test_alerts",
                    )
                }
    f["brier"] = a.get("brier")
    f["correction"] = a.get("undersampling_correction")
    # families
    fam = s.sort_values("test_pr_auc", ascending=False).groupby("family", sort=False).head(1)
    f["families"] = fam[["family", "method", "test_pr_auc"]].to_dict("records")
    anomaly = s[s["family"] == "anomaly detection"]
    supervised = s[s["family"] != "anomaly detection"]
    if len(anomaly):
        f["anomaly"] = {
            "best": anomaly.iloc[0]["method"],
            "pr_auc": float(anomaly["test_pr_auc"].max()),
            "supervised_best": float(supervised["test_pr_auc"].max()),
        }
    v1 = _row(s, "v1_dae_pipeline")
    if v1 is not None:
        f["v1"] = {
            "test_pr_auc": float(v1["test_pr_auc"]),
            "rank": int((s["test_pr_auc"] > v1["test_pr_auc"]).sum() + 1),
            "f1": float(v1["test_f1"]),
            "precision": float(v1["test_precision"]),
            "recall": float(v1["test_recall"]),
        }
    # ratio
    rp = out / "ratio_summary.csv"
    if rp.exists():
        r = pd.read_csv(rp)
        best_ratio = r.loc[r.groupby(["strategy", "model"])["cv_pr_auc"].idxmax()]
        f["ratio"] = [
            {
                "strategy": x["strategy"],
                "model": x["model"],
                "best_ratio": float(x["ratio"]),
                "best_cv": float(x["cv_pr_auc"]),
                "at_1": float(
                    r[
                        (r["strategy"] == x["strategy"])
                        & (r["model"] == x["model"])
                        & (r["ratio"] == 1.0)
                    ]["cv_pr_auc"].max()
                ),
            }
            for _, x in best_ratio.iterrows()
        ]
    tp = out / "temporal_vs_random.csv"
    if tp.exists():
        t = pd.read_csv(tp, index_col=0)
        f["temporal"] = {
            "mean_random": float(t["random"].mean()),
            "mean_temporal": float(t["temporal"].mean()),
            "best_temporal": t["temporal"].idxmax(),
            "best_temporal_value": float(t["temporal"].max()),
        }
    # compute
    ok = s.dropna(subset=["fit_seconds"]).copy()
    ok["seconds"] = ok["fit_seconds"] + ok["resample_seconds"].fillna(0)
    top5 = ok.head(5)
    f["compute"] = {
        "fastest_top5": top5.sort_values("seconds").iloc[0]["method"],
        "fastest_top5_seconds": float(top5["seconds"].min()),
        "slowest": ok.sort_values("seconds").iloc[-1]["method"],
        "slowest_seconds": float(ok["seconds"].max()),
    }
    return f


def build_report(cfg: Config) -> str:
    f = findings(cfg)
    s = pd.read_csv(cfg.out / "main_summary.csv")
    d = f["data"]
    b = f["best"]
    lines = ["# Imbalance strategies for credit-card fraud detection: benchmark report", ""]
    lines += [
        f"*Generated by `fraudbench report` from the results in `{cfg.output_dir}/`. "
        f"{f['n_methods']} methods, stratified {cfg.cv.n_splits}-fold CV on the training split plus an untouched "
        f"{int(cfg.data.test_size * 100)}% test split.*",
        "",
        "## Key findings",
        "",
    ]
    k = []
    k.append(
        f"**Best method: {b['label']}** - test PR-AUC {_f(b['test_pr_auc'])} (CV {_f(b['cv_pr_auc'])} "
        f"+/- {_f(b['cv_std'])}). At its CV-tuned threshold it raises {int(b['alerts'] or 0)} alerts on the test "
        f"set with precision {_pct(b['precision'])} and recall {_pct(b['recall'])}; at its cost-optimal "
        f"threshold it saves {_pct(b['savings'])} of fraud losses net of alert costs."
    )
    if "n_compared" in f:
        better, worse = f["significantly_better"], f["significantly_worse"]
        n = f["n_compared"]
        head = (
            "No strategy significantly beat doing nothing."
            if not better
            else "Few strategies beat doing nothing."
            if len(better) <= n / 3
            else "Many strategies beat doing nothing."
        )

        def _names(xs: list[str]) -> str:
            return f" ({', '.join(xs)})" if xs else ""

        k.append(
            f"**{head}** Of {n} strategies compared with no treatment on CV PR-AUC (Wilcoxon signed-rank "
            f"over model x fold blocks, Holm-corrected), {len(better)} were significantly better"
            f"{_names(better)} and {len(worse)} significantly worse{_names(worse)}."
        )
    if f.get("per_model"):
        parts = [
            f"{p['model']}: no treatment {_f(p['none_cv'])} vs best ({STRATEGIES[p['best_strategy']].label}) "
            f"{_f(p['best_cv'])}"
            for p in f["per_model"]
        ]
        k.append("**Per model (CV PR-AUC):** " + "; ".join(parts) + ".")
    t = f.get("threshold")
    if t:
        sm = t.get("smote+logreg")
        extra = ""
        if sm:
            extra = (
                f" SMOTE + logistic regression at the default 0.5 threshold raises {int(sm['test_alerts_at_0.5'])} "
                f"alerts at {_pct(sm['test_precision_at_0.5'])} precision; at its tuned threshold, "
                f"{int(sm['test_alerts'])} alerts at {_pct(sm['test_precision'])} precision."
            )
        spread = float(s[s["kind"] == "grid"].groupby("model")["test_f1"].std().mean())
        head = (
            "The decision threshold matters more than the resampler."
            if t["mean_gain_all"] > spread
            else "Threshold tuning helps, but the resampler matters too."
        )
        k.append(
            f"**{head}** Tuning the threshold on out-of-fold "
            f"predictions raises test F1 by {_f(t['mean_gain_all'])} on average across all strategy x model "
            f"combinations. For resampled models, mean F1 goes from {_f(t['mean_f1_05_resampled'])} at 0.5 to "
            f"{_f(t['mean_f1_tuned_resampled'])} tuned (for comparison, the spread of tuned F1 across "
            f"strategies is {_f(spread)} per model). Resampling shifts predicted scores upwards, which moving "
            f"the threshold also does, without changing the training data.{extra}"
        )
    br, corr = f.get("brier"), f.get("correction")
    if br:
        worse = [
            n
            for n in br
            if n not in ("no treatment",)
            and "corrected" not in n
            and br[n] > 1.5 * br.get("no treatment", np.inf)
        ]
        head = "Resampling distorts probability calibration." if worse else "Calibration."
        k.append(
            f"**{head}** Brier score (lower is better): "
            + ", ".join(f"{name} {v:.4f}" for name, v in br.items())
            + "."
            + (
                f" Correcting the under-sampled probabilities (Dal Pozzolo et al., 2015) moves the "
                f"per-transaction cost rule from {_pct(corr['savings_bayes_raw'])} to "
                f"{_pct(corr['savings_bayes_corrected'])} savings."
                if corr
                else ""
            )
        )
    if f.get("ratio"):
        below = sum(r["best_ratio"] < 1.0 for r in f["ratio"])
        head = (
            "Partial resampling beat full 1:1 balance"
            if below > len(f["ratio"]) / 2
            else "Full 1:1 balance was usually best"
        )
        k.append(
            f"**{head}:** "
            + "; ".join(
                f"{STRATEGIES[r['strategy']].label} + {r['model']} peaks at ratio {r['best_ratio']:g} "
                f"(CV PR-AUC {_f(r['best_cv'])} vs {_f(r['at_1'])} at 1:1)"
                for r in f["ratio"]
            )
            + "."
        )
    if f.get("anomaly"):
        an = f["anomaly"]
        head = (
            "Anomaly detection is far behind supervised learning"
            if an["pr_auc"] < 0.5 * an["supervised_best"]
            else "Anomaly detection is competitive"
        )
        k.append(
            f"**{head}:** best detector ({an['best']}) PR-AUC {_f(an['pr_auc'])} vs "
            f"{_f(an['supervised_best'])} for the best supervised method. Detectors use no fraud labels, so "
            f"they matter when labels are scarce or new fraud patterns appear."
        )
    if f.get("v1"):
        v = f["v1"]
        k.append(
            f"**The v1 pipeline** (SMOTE -> denoising autoencoder -> MLP, bugs fixed) ranks {v['rank']} of "
            f"{f['n_methods']} with test PR-AUC {_f(v['test_pr_auc'])} (F1 {_f(v['f1'])} at its tuned threshold)."
        )
    if f.get("temporal"):
        tt = f["temporal"]
        head = (
            "Training on the past and testing on the future is harder"
            if tt["mean_temporal"] < tt["mean_random"] - 0.01
            else "A temporal split gives similar results"
        )
        k.append(
            f"**{head}:** mean test PR-AUC of the re-run "
            f"methods {_f(tt['mean_random'])} (random split) vs {_f(tt['mean_temporal'])} (temporal split). "
            f"Best under the temporal split: {tt['best_temporal']} ({_f(tt['best_temporal_value'])})."
        )
    c = f["compute"]
    k.append(
        f"**Cost of computation:** the fastest of the top-5 methods ({c['fastest_top5']}) trains in "
        f"{c['fastest_top5_seconds']:.1f} s; the slowest method overall ({c['slowest']}) takes "
        f"{c['slowest_seconds']:.0f} s."
    )
    lines += [f"{i}. {x}" for i, x in enumerate(k, 1)] + [""]

    lines += [
        "## Data and protocol",
        "",
        f"- {d.get('rows_raw', 'n/a'):,} transactions, {d.get('duplicates_dropped', 0):,} exact duplicates removed -> "
        f"{d.get('rows', 'n/a'):,} rows with {d.get('frauds', 'n/a')} frauds ({_pct(d.get('fraud_rate'))}).",
        "- Features: `V1`-`V28` (PCA), `log(1 + Amount)`, hour of day as sine/cosine. Standardised on each "
        "training fold only.",
        f"- Stratified {int((1 - cfg.data.test_size) * 100)}/{int(cfg.data.test_size * 100)} train/test split; "
        f"stratified {cfg.cv.n_splits}-fold CV inside train. Resampling is applied to training folds only.",
        f"- Primary metric: PR-AUC. Thresholds chosen on out-of-fold predictions ({cfg.benchmark.threshold_objective}).",
        f"- Cost model: every alert costs EUR {cfg.cost.admin_cost:g} to investigate; a missed fraud costs its "
        "amount. Savings = share of fraud losses avoided net of alert costs.",
        "",
    ]

    figs = [
        ("resampling_demo", "What each resampling strategy does (2-D toy data)."),
        ("heatmap_test_pr_auc", "Test PR-AUC for every strategy x model combination."),
        (
            "cd_diagram",
            "Average rank of strategies (1 = best); strategies joined by a bar are not significantly "
            "different (Nemenyi, alpha = 0.05).",
        ),
        ("threshold_effect", "F1 at the default 0.5 threshold vs. at the threshold tuned on CV."),
        ("pr_curves", "Precision-recall curves of the best method in each family."),
        ("ratio_sensitivity", "CV PR-AUC as a function of the target minority:majority ratio."),
        ("calibration", "Reliability of predicted probabilities; resampling inflates P(fraud)."),
        ("cost_savings", "Money saved versus flagging nothing, two decision rules."),
        ("temporal_vs_random", "Random vs. temporal split."),
        ("time_vs_prauc", "Training time vs. test PR-AUC."),
    ]
    lines += ["## Figures", ""]
    for name, cap in figs:
        if (cfg.reports / FIG / f"{name}.png").exists():
            lines += [f"![{cap}]({FIG}/{name}.png)", f"*{cap}*", ""]

    cols = {
        "label": "Method",
        "family": "Family",
        "cv_pr_auc": "CV PR-AUC",
        "cv_pr_auc_std": "+/-",
        "test_pr_auc": "Test PR-AUC",
        "test_roc_auc": "ROC-AUC",
        "test_precision": "Precision",
        "test_recall": "Recall",
        "test_f1": "F1",
        "test_mcc": "MCC",
        "test_savings_cost_threshold": "Savings",
    }
    full = s[[c for c in cols if c in s]].rename(columns=cols)
    lines += [
        "## All methods",
        "",
        "Sorted by test PR-AUC. Precision, recall, F1 and MCC at the threshold tuned on "
        "CV; savings at the minimum-cost threshold tuned on CV.",
        "",
        _md_table(full, {"+/-": "{:.3f}"}),
        "",
    ]
    wil = cfg.out / "wilcoxon_vs_none.csv"
    if wil.exists():
        w = pd.read_csv(wil)
        lines += [
            "## Statistical tests",
            "",
            f"Friedman test over strategies (blocks = model x fold): chi2 = {_f(f['friedman']['chi2'], 1)}, "
            f"p = {f['friedman']['p_value']:.2e}; Nemenyi critical difference = {_f(f['friedman']['cd'], 2)} ranks.",
            "",
            "Wilcoxon signed-rank test of each strategy against no treatment (CV PR-AUC), Holm-corrected:",
            "",
            _md_table(
                w.rename(
                    columns={
                        "strategy": "Strategy",
                        "mean_diff": "Mean diff",
                        "median_diff": "Median diff",
                        "wins": "Wins",
                        "losses": "Losses",
                        "p_value": "p",
                        "p_holm": "p (Holm)",
                    }
                ),
                {
                    "p": "{:.2e}",
                    "p (Holm)": "{:.2e}",
                    "Mean diff": "{:+.4f}",
                    "Median diff": "{:+.4f}",
                },
            ),
            "",
        ]
    lines += [
        "## Limitations",
        "",
        "- One public dataset from two days of 2013; features are anonymised PCA components, so no "
        "domain feature engineering is possible.",
        "- CV folds share training data, so test statistics over folds are indicative rather than exact.",
        "- Hyper-parameters are fixed sensible defaults for every strategy (no per-strategy tuning); tuning "
        "could change close rankings.",
        "- The cost model (fixed alert cost, loss = amount) is a simplification of real chargeback economics.",
        "",
    ]
    return "\n".join(lines)


def readme_block(cfg: Config) -> str:
    f = findings(cfg)
    s = pd.read_csv(cfg.out / "main_summary.csv")
    cols = {
        "label": "Method",
        "family": "Family",
        "test_pr_auc": "Test PR-AUC",
        "test_precision": "Precision",
        "test_recall": "Recall",
        "test_f1": "F1",
        "test_savings_cost_threshold": "Savings",
    }
    fam = (
        s.sort_values("test_pr_auc", ascending=False)
        .groupby("family", sort=False)
        .head(1)[list(cols)]
        .rename(columns=cols)
    )
    t = f.get("threshold") or {}
    lines = [
        f"Best method: **{f['best']['label']}**, test PR-AUC **{_f(f['best']['test_pr_auc'])}**. "
        "Best method in each family:",
        "",
        _md_table(fam),
        "",
    ]
    para = []
    if t:
        para.append(
            f"Tuning the decision threshold on cross-validation raised test F1 by "
            f"**{_f(t['mean_gain_all'])}** on average across all strategy x model combinations."
        )
    if "n_compared" in f:
        para.append(
            f"{len(f['significantly_better'])} of {f['n_compared']} strategies beat no treatment "
            "significantly on CV PR-AUC (Wilcoxon, Holm-corrected)."
        )
    if para:
        lines.append(" ".join(para))
    lines += [
        "",
        "![Test PR-AUC by strategy and model](reports/figures/heatmap_test_pr_auc.png)",
        "",
        "Full analysis, statistics and every figure: **[reports/REPORT.md](reports/REPORT.md)**.",
    ]
    return "\n".join(lines)


def write_report(cfg: Config, readme: str | Path = "README.md") -> Path:
    """Write ``REPORT.md``; fill the README's results block only for the main run.

    The README links to ``reports/REPORT.md`` and ``reports/figures/``, so only a run
    that writes its report there may update it. Quick and smoke runs write their
    reports elsewhere (``results/quick/reports``, ``results/smoke/reports``) and leave
    the README alone.
    """
    path = cfg.reports / "REPORT.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(cfg))
    readme = Path(readme)
    owns_readme = cfg.reports.resolve() == (readme.parent / "reports").resolve()
    if owns_readme and readme.exists():
        text = readme.read_text()
        pat = re.compile(r"(<!-- RESULTS:START -->\n).*?(\n<!-- RESULTS:END -->)", re.S)
        if pat.search(text):
            readme.write_text(pat.sub(lambda m: m.group(1) + readme_block(cfg) + m.group(2), text))
    return path
