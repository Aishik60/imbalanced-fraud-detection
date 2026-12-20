"""Statistical comparison of imbalance strategies.

Differences of a few PR-AUC points between strategies can be noise. Two
standard tools (Demsar, 2006) answer "is any of this real?":

* **Friedman test** - ranks the strategies within each *block* (here: each
  model x CV-fold combination) and tests whether the average ranks differ
  more than chance would allow. Non-parametric: no normality assumption.
* **Nemenyi critical difference (CD)** - if the Friedman test rejects, two
  strategies whose average ranks differ by more than CD are significantly
  different (alpha = 0.05). Shown as a CD diagram.
* **Wilcoxon signed-rank vs. the baseline**, with Holm's correction for
  testing many strategies at once - "does strategy X beat doing nothing?".

Caveat worth stating in an interview: CV folds share training data, so they
are not fully independent; treat the p-values as indicative.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def rank_table(
    fold_df: pd.DataFrame,
    metric: str = "pr_auc",
    group: str = "strategy",
    blocks: tuple[str, ...] = ("model", "fold"),
) -> pd.DataFrame:
    """Matrix (blocks x groups) of the metric; only complete blocks are kept."""
    table = fold_df.pivot_table(index=list(blocks), columns=group, values=metric, aggfunc="mean")
    return table.dropna(axis=0, how="any")


def friedman_nemenyi(
    fold_df: pd.DataFrame,
    metric: str = "pr_auc",
    group: str = "strategy",
    blocks: tuple[str, ...] = ("model", "fold"),
    alpha: float = 0.05,
) -> dict:
    table = rank_table(fold_df, metric, group, blocks)
    n, k = table.shape
    if n < 2 or k < 3:
        raise ValueError(f"Need >= 2 complete blocks and >= 3 groups (got {n} x {k})")
    # Rank 1 = best (highest metric) within each block; ties share the mean rank.
    ranks = table.rank(axis=1, ascending=False, method="average")
    avg = ranks.mean().sort_values()
    chi2, p = stats.friedmanchisquare(*[table[c].to_numpy() for c in table.columns])
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = float(q * np.sqrt(k * (k + 1) / (6.0 * n)))
    return {
        "avg_ranks": avg,
        "chi2": float(chi2),
        "p_value": float(p),
        "cd": cd,
        "n_blocks": n,
        "k": k,
        "alpha": alpha,
    }


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def wilcoxon_vs_baseline(
    fold_df: pd.DataFrame,
    baseline: str = "none",
    metric: str = "pr_auc",
    group: str = "strategy",
    blocks: tuple[str, ...] = ("model", "fold"),
) -> pd.DataFrame:
    table = rank_table(fold_df, metric, group, blocks)
    if baseline not in table:
        raise KeyError(f"Baseline {baseline!r} not in results")
    rows = []
    for col in table.columns:
        if col == baseline:
            continue
        diff = table[col] - table[baseline]
        if np.allclose(diff, 0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(table[col], table[baseline], zero_method="zsplit").pvalue)
        rows.append(
            {
                group: col,
                "mean_diff": float(diff.mean()),
                "median_diff": float(diff.median()),
                "wins": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()),
                "p_value": p,
            }
        )
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"].to_numpy())
    return out.sort_values("mean_diff", ascending=False).reset_index(drop=True)
