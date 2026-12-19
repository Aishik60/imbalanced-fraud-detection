import numpy as np
import pytest

from fraudbench.config import Config, load_config
from fraudbench.data import clean, make_synthetic, to_dataset


@pytest.fixture(scope="session")
def raw_df():
    return make_synthetic(n=6000, fraud_rate=0.02, seed=0, n_duplicates=15)


@pytest.fixture(scope="session")
def dataset(raw_df):
    df, stats = clean(raw_df)
    return to_dataset(df, stats)


@pytest.fixture
def small_xy():
    rng = np.random.default_rng(0)
    n_maj, n_min = 600, 30
    X = np.vstack([rng.normal(0, 1, (n_maj, 4)), rng.normal(1.5, 1, (n_min, 4))])
    y = np.r_[np.zeros(n_maj, int), np.ones(n_min, int)]
    return X, y


@pytest.fixture
def tiny_cfg(tmp_path) -> Config:
    return load_config(
        None,
        [
            f"output_dir={tmp_path / 'results'}",
            f"reports_dir={tmp_path / 'reports'}",
            f"data.path={tmp_path / 'data' / 'creditcard.csv'}",
            "cv.n_splits=3",
            "benchmark.strategies=[none, class_weight, smote, random_under, tomek]",
            "benchmark.models=[logreg, xgboost]",
            "benchmark.ensembles=[balanced_rf]",
            "benchmark.special=[isolation_forest, autoencoder_anomaly]",
            "experiments.ratio_grid=[0.1, 1.0]",
            "experiments.ratio_strategies=[smote]",
            "experiments.ratio_models=[logreg]",
            "experiments.temporal_methods=[none+xgboost, smote+logreg]",
            "model_params.xgboost.n_estimators=30",
            "model_params.balanced_rf.n_estimators=30",
            "model_params.autoencoder_anomaly.max_epochs=3",
            "n_jobs=1",
        ],
    )
