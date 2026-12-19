"""Metrics for highly imbalanced binary classification.

Why not accuracy? Predicting "legitimate" for every transaction scores
99.83% accuracy and catches nothing. Everything here focuses on the fraud
class.

Threshold-free (rank quality of the scores):

* **PR-AUC / average precision** - area under the precision-recall curve.
  Chance level equals the fraud rate (~0.0017), so it is very sensitive to
  how well the top of the ranking is filled with frauds. Primary metric.
* **ROC-AUC** - probability a random fraud scores above a random
  legitimate transaction. Useful, but flattered by the huge number of easy
  negatives (it is often > 0.97 even for mediocre models).

At a decision threshold t (flag if score >= t):

* precision, recall, F1, F2 (recall weighted 2x), MCC, number of alerts.
* **cost / savings** - each alert costs ``admin_cost`` to investigate; each
  missed fraud costs its ``Amount``. Savings = 1 - cost / cost of flagging
  nothing (Bahnsen et al., 2014). 1.0 is perfect, 0.0 no better than doing
  nothing, negative means the alerts cost more than the fraud they stop.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)


# ------------------------------------------------------------- threshold-free
def pr_auc(y, scores) -> float:
    return float(average_precision_score(y, scores))


def roc_auc(y, scores) -> float:
    return float(roc_auc_score(y, scores))


def brier(y, proba) -> float:
    return float(brier_score_loss(y, np.clip(proba, 0, 1)))


def precision_at_recall(y, scores, target: float) -> float:
    """Best precision achievable while catching at least ``target`` of the frauds."""
    p, r, _ = precision_recall_curve(y, scores)
    ok = r >= target
    return float(p[ok].max()) if ok.any() else 0.0


def recall_at_precision(y, scores, target: float) -> float:
    """Most frauds catchable while keeping precision at least ``target``."""
    p, r, _ = precision_recall_curve(y, scores)
    ok = p >= target
    return float(r[ok].max()) if ok.any() else 0.0


# ------------------------------------------------------------ at a threshold
def confusion(y, scores, threshold: float) -> tuple[int, int, int, int]:
    y = np.asarray(y).astype(bool)
    pred = np.asarray(scores) >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    return tp, fp, fn, tn


def _fbeta(precision: np.ndarray, recall: np.ndarray, beta: float) -> np.ndarray:
    b2 = beta * beta
    denom = b2 * precision + recall
    return np.divide(
        (1 + b2) * precision * recall, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0
    )


def cost_of(y, flagged, amount, admin_cost: float) -> float:
    """Total cost: admin_cost per alert + Amount of every missed fraud."""
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(flagged).astype(bool)
    return float(admin_cost * flagged.sum() + np.sum(np.asarray(amount)[y & ~flagged]))


def savings(cost: float, y, amount) -> float:
    baseline = float(np.sum(np.asarray(amount)[np.asarray(y).astype(bool)]))
    return 1.0 - cost / baseline if baseline > 0 else 0.0


def threshold_metrics(
    y, scores, threshold: float, amount=None, admin_cost: float = 5.0
) -> dict[str, float]:
    tp, fp, fn, tn = confusion(y, scores, threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = float(_fbeta(np.array([precision]), np.array([recall]), 1.0)[0])
    f2 = float(_fbeta(np.array([precision]), np.array([recall]), 2.0)[0])
    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    out = {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "mcc": float(mcc),
        "alerts": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
    if amount is not None:
        c = cost_of(y, np.asarray(scores) >= threshold, amount, admin_cost)
        out.update(cost=c, savings=savings(c, y, amount))
    return out


# --------------------------------------------------------- threshold choice
def best_fbeta_threshold(y, scores, beta: float = 1.0) -> float:
    """Threshold maximising F-beta on (out-of-fold) predictions."""
    p, r, t = precision_recall_curve(y, scores)
    f = _fbeta(p[:-1], r[:-1], beta)  # the last (p=1, r=0) point has no threshold
    return float(t[int(np.argmax(f))]) if len(t) else 0.5


def min_cost_threshold(y, scores, amount, admin_cost: float) -> float:
    """Global threshold minimising total cost (flag the top-n, pick the best n)."""
    y = np.asarray(y).astype(bool)
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    s, fraud_amt = scores[order], (np.asarray(amount) * y)[order]
    total = fraud_amt.sum()
    # Only cut between distinct score values (ties are flagged together).
    last_of_value = np.r_[s[1:] != s[:-1], True]
    n_flagged = np.arange(1, len(s) + 1)
    cost = admin_cost * n_flagged + total - np.cumsum(fraud_amt)
    cost = np.where(last_of_value, cost, np.inf)
    best = int(np.argmin(cost))
    if total <= cost[best]:  # flagging nothing is cheapest
        return float(s[0]) + 1.0
    return float(s[best])


def choose_threshold(
    y, scores, objective: str = "f1", amount=None, admin_cost: float = 5.0
) -> float:
    if objective == "f1":
        return best_fbeta_threshold(y, scores, 1.0)
    if objective == "f2":
        return best_fbeta_threshold(y, scores, 2.0)
    if objective == "cost":
        if amount is None:
            raise ValueError("objective='cost' needs transaction amounts")
        return min_cost_threshold(y, scores, amount, admin_cost)
    raise ValueError(f"Unknown threshold objective {objective!r}")


def bayes_cost_decisions(proba, amount, admin_cost: float) -> np.ndarray:
    """Example-dependent rule: flag when expected loss of ignoring >= cost of checking.

    Flag if ``P(fraud) * Amount >= admin_cost``: a EUR 2,000 transaction is
    worth checking at 1% fraud probability, a EUR 1 transaction never is.
    Only meaningful when ``proba`` is a calibrated probability.
    """
    return np.asarray(proba) * np.asarray(amount) >= admin_cost


def undersampling_correction(proba, beta: float) -> np.ndarray:
    """Undo the probability inflation caused by random under-sampling.

    If each majority sample was kept with probability ``beta`` (e.g. 0.002),
    a model trained on the balanced data over-estimates P(fraud). The
    unbiased estimate is ``beta * p / (beta * p - p + 1)``
    (Dal Pozzolo et al., 2015).
    """
    p = np.asarray(proba, dtype=float)
    return beta * p / (beta * p - p + 1)
