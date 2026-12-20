import numpy as np
import pytest

from fraudbench import metrics as M

Y = np.array([1, 0, 1, 0, 0, 1, 0, 0])
S = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2, 0.1, 0.05])
AMT = np.array([100.0, 1, 50, 1, 1, 10, 1, 1])


def test_threshold_metrics_by_hand():
    m = M.threshold_metrics(Y, S, 0.5, AMT, admin_cost=5)
    # flagged: 0.9 (fraud), 0.8 (legit), 0.7 (fraud) -> TP 2, FP 1, FN 1
    assert (m["tp"], m["fp"], m["fn"], m["alerts"]) == (2, 1, 1, 3)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    # cost = 3 alerts * 5 + missed fraud amount 10 = 25; doing nothing costs 160
    assert m["cost"] == pytest.approx(25) and m["savings"] == pytest.approx(1 - 25 / 160)


def test_mcc_matches_sklearn():
    from sklearn.metrics import matthews_corrcoef

    assert M.threshold_metrics(Y, S, 0.5)["mcc"] == pytest.approx(matthews_corrcoef(Y, S >= 0.5))


def test_best_f1_threshold():
    t = M.best_fbeta_threshold(Y, S, 1.0)
    f1 = M.threshold_metrics(Y, S, t)["f1"]
    for cand in S:
        assert f1 >= M.threshold_metrics(Y, S, cand)["f1"] - 1e-12


def test_min_cost_threshold_is_optimal():
    t = M.min_cost_threshold(Y, S, AMT, admin_cost=5)
    best = M.cost_of(Y, t <= S, AMT, 5)
    for cand in [*S, 2.0]:
        assert best <= M.cost_of(Y, cand <= S, AMT, 5) + 1e-9
    # if alerts are expensive, the best decision is to flag nothing
    assert M.cost_of(
        Y, M.min_cost_threshold(Y, S, AMT, admin_cost=1000) <= S, AMT, 1000
    ) == pytest.approx(160)


def test_precision_at_recall_and_recall_at_precision():
    assert M.precision_at_recall(Y, S, 1.0) == pytest.approx(3 / 6)  # need to go down to 0.2
    assert M.recall_at_precision(Y, S, 1.0) == pytest.approx(1 / 3)


def test_bayes_rule_depends_on_amount():
    flags = M.bayes_cost_decisions([0.01, 0.01, 0.5], [2000.0, 10.0, 5.0], admin_cost=5)
    assert flags.tolist() == [True, False, False]


def test_undersampling_correction():
    assert M.undersampling_correction(0.5, 0.5) == pytest.approx(1 / 3)
    assert M.undersampling_correction(0.8, 1.0) == pytest.approx(0.8)  # no sampling -> unchanged
    p = np.linspace(0.01, 0.99, 20)
    assert np.all(M.undersampling_correction(p, 0.01) < p)  # always shrinks towards 0


def test_choose_threshold_dispatch():
    assert M.choose_threshold(Y, S, "f2") <= M.choose_threshold(Y, S, "f1")  # F2 favours recall
    with pytest.raises(ValueError):
        M.choose_threshold(Y, S, "cost")
    with pytest.raises(ValueError):
        M.choose_threshold(Y, S, "accuracy")
