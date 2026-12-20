import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fraudbench.deep import (
    AutoencoderAnomalyDetector,
    TorchMLPClassifier,
    V1DAEPipeline,
    focal_loss,
)
from fraudbench.models import (
    BASE_MODELS,
    ENSEMBLES,
    SPECIAL,
    make_ensemble,
    make_model,
    make_special,
    predict_scores,
)

FAST = {
    "random_forest": {"n_estimators": 20},
    "xgboost": {"n_estimators": 20},
    "mlp": {"max_epochs": 3},
    "balanced_rf": {"n_estimators": 20},
    "easy_ensemble": {"n_estimators": 3},
    "rusboost": {"n_estimators": 10},
    "balanced_bagging": {"n_estimators": 5},
    "focal_mlp": {"max_epochs": 3},
    "autoencoder_anomaly": {"max_epochs": 3},
    "v1_dae_pipeline": {"epochs": 2},
}


@pytest.mark.parametrize("name", sorted(BASE_MODELS))
@pytest.mark.parametrize("weighted", [False, True])
def test_base_models_fit_and_score(name, weighted, small_xy):
    X, y = small_xy
    est = make_model(name, weighted=weighted, y=y, seed=0, n_jobs=1, params=FAST.get(name))
    s = predict_scores(est.fit(X, y), X)
    assert s.shape == (len(y),) and np.all(np.isfinite(s)) and s.min() >= 0 and s.max() <= 1


def test_weighted_xgboost_uses_class_ratio(small_xy):
    X, y = small_xy
    assert make_model("xgboost", weighted=True, y=y).get_params()[
        "scale_pos_weight"
    ] == pytest.approx(20.0)
    assert make_model("xgboost", weighted=False, y=y).get_params()["scale_pos_weight"] == 1.0


@pytest.mark.parametrize("name", sorted(ENSEMBLES))
def test_ensembles(name, small_xy):
    X, y = small_xy
    s = predict_scores(make_ensemble(name, 0, 1, FAST.get(name)).fit(X, y), X)
    assert s.shape == (len(y),) and np.all((s >= 0) & (s <= 1))


@pytest.mark.parametrize("name", sorted(SPECIAL))
def test_special_methods(name, small_xy):
    X, y = small_xy
    s = predict_scores(make_special(name, 0, 1, FAST.get(name)).fit(X, y), X)
    assert s.shape == (len(y),) and np.all(np.isfinite(s))


def test_focal_loss_reduces_to_cross_entropy():
    z = torch.randn(50)
    t = (torch.rand(50) > 0.7).float()
    ce = F.binary_cross_entropy_with_logits(z, t)
    assert focal_loss(z, t, alpha=0.5, gamma=0.0).item() == pytest.approx(0.5 * ce.item(), rel=1e-5)
    # gamma > 0 down-weights confidently correct examples
    easy = torch.tensor([6.0]), torch.tensor([1.0])
    assert focal_loss(*easy, alpha=0.5, gamma=2.0) < 0.5 * F.binary_cross_entropy_with_logits(*easy)


def test_mlp_learns_separable_data():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (900, 5)), rng.normal(3, 1, (100, 5))]).astype(np.float32)
    y = np.r_[np.zeros(900), np.ones(100)].astype(int)
    clf = TorchMLPClassifier(max_epochs=15, random_state=0).fit(X, y)
    from sklearn.metrics import average_precision_score

    assert average_precision_score(y, clf.predict_proba(X)[:, 1]) > 0.95
    assert clf.predict(X).shape == (1000,)


def test_autoencoder_scores_outliers_higher():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (1000, 6))
    y = np.zeros(1000, int)
    det = AutoencoderAnomalyDetector(max_epochs=10, random_state=0).fit(X, y)
    outliers = rng.normal(6, 1, (20, 6))
    assert det.score_samples(outliers).mean() > 3 * det.score_samples(X).mean()


def test_v1_pipeline_returns_probabilities(small_xy):
    X, y = small_xy
    p = V1DAEPipeline(epochs=2, random_state=0).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-6)
    assert p.shape == (len(y), 2)
