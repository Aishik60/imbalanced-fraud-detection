import numpy as np
import pandas as pd
import pytest

from fraudbench.config import DataConfig
from fraudbench.data import (
    FEATURE_COLUMNS,
    RAW_COLUMNS,
    add_features,
    clean,
    load_dataset,
    read_raw,
    split_indices,
)


def test_clean_drops_exact_duplicates(raw_df):
    df, stats = clean(raw_df)
    assert stats["duplicates_dropped"] == 15
    assert not df.duplicated(subset=RAW_COLUMNS).any()
    assert stats["rows"] == len(raw_df) - 15
    assert stats["frauds"] == int(df["Class"].sum())


def test_features_are_bounded_and_named():
    df = pd.DataFrame(
        {
            "Time": [0.0, 3600 * 6, 3600 * 30],
            "Amount": [0.0, 99.0, 1e4],
            "Class": [0, 1, 0],
            **{f"V{i}": [0.0, 0.0, 0.0] for i in range(1, 29)},
        }
    )
    out = add_features(df)
    assert list(out["hour"]) == [0, 6, 6]  # 30 h -> 06:00 on the second day
    np.testing.assert_allclose(out["hour_sin"] ** 2 + out["hour_cos"] ** 2, 1.0)
    np.testing.assert_allclose(out["log_amount"], np.log1p([0, 99, 1e4]))
    assert set(FEATURE_COLUMNS) <= set(out.columns)


def test_stratified_split_keeps_fraud_rate(dataset):
    tr, te = split_indices(dataset, 0.2, "stratified", seed=1)
    assert len(set(tr) & set(te)) == 0 and len(tr) + len(te) == len(dataset)
    assert abs(dataset.y[tr].mean() - dataset.y[te].mean()) < 0.003


def test_temporal_split_never_trains_on_the_future(dataset):
    tr, te = split_indices(dataset, 0.25, "temporal")
    assert dataset.time[tr].max() <= dataset.time[te].min()
    assert abs(len(te) / len(dataset) - 0.25) < 0.01
    with pytest.raises(ValueError):
        split_indices(dataset, 0.2, "random-ish")


def test_read_raw_explains_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="fraudbench download"):
        read_raw(tmp_path / "nope.csv")


def test_load_dataset_with_subsampling(raw_df, tmp_path):
    path = tmp_path / "creditcard.csv"
    raw_df.to_csv(path, index=False)
    ds = load_dataset(DataConfig(path=str(path), max_rows=3000), seed=0)
    assert len(ds) == 3000
    assert ds.X.shape == (3000, len(FEATURE_COLUMNS))
    full_rate = clean(raw_df)[1]["fraud_rate"]
    assert abs(ds.y.mean() - full_rate) < 0.002  # stratified
    assert np.all(np.diff(ds.time) >= 0)  # time order kept
