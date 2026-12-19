import numpy as np
import pytest

from fraudbench.strategies import STRATEGIES, get_strategy, make_sampler, resample


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_every_strategy_runs(name, small_xy):
    X, y = small_xy
    Xr, yr = resample(name, X, y, seed=0, n_jobs=1)
    assert Xr.shape[1] == X.shape[1] and len(Xr) == len(yr)
    assert set(np.unique(yr)) == {0, 1}


def test_full_balance_for_over_and_under_sampling(small_xy):
    X, y = small_xy
    for name in ("random_over", "smote", "borderline_smote", "random_under", "near_miss"):
        _, yr = resample(name, X, y, seed=0, n_jobs=1)
        assert (yr == 1).sum() == (yr == 0).sum(), name
    _, yr = resample("smote", X, y, ratio=0.25, seed=0)
    assert (yr == 1).sum() / (yr == 0).sum() == pytest.approx(0.25, abs=0.01)
    _, yr = resample("random_under", X, y, ratio=0.25, seed=0)
    assert (yr == 1).sum() == 30 and (yr == 0).sum() == 120


def test_cleaning_only_removes_majority(small_xy):
    X, y = small_xy
    for name in ("tomek", "enn", "one_sided_selection"):
        _, yr = resample(name, X, y, n_jobs=1)
        assert (yr == 1).sum() == 30, name
        assert (yr == 0).sum() < 600, name


def test_hybrids_actually_clean_after_smote():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 1, (600, 3)), rng.normal(0.8, 1, (40, 3))])  # overlapping classes
    y = np.r_[np.zeros(600, int), np.ones(40, int)]
    _, y_smote = resample("smote", X, y, seed=0)
    for name in ("smote_tomek", "smote_enn"):
        _, yr = resample(name, X, y, seed=0, n_jobs=1)
        assert len(yr) < len(y_smote), name  # the cleaning step removed something
        assert (yr == 0).sum() < 600 and (yr == 1).sum() < 600, name  # from both classes


def test_non_resampling_strategies_return_data_unchanged(small_xy):
    X, y = small_xy
    for name in ("none", "class_weight"):
        Xr, yr = resample(name, X, y)
        assert Xr is X and yr is y
        assert make_sampler(name) is None
    assert get_strategy("class_weight").weighted


def test_ratio_already_reached_is_a_no_op(small_xy):
    X, y = small_xy
    Xr, _ = resample("smote", X, y, ratio=0.01)  # data is already 30/600 = 0.05
    assert Xr is X


def test_unknown_strategy():
    with pytest.raises(KeyError):
        get_strategy("magic")
