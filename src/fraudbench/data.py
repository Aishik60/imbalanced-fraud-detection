"""Loading, cleaning, feature engineering and splitting.

The dataset (Dal Pozzolo et al., ULB Machine Learning Group) holds 284,807
card transactions made by European cardholders over two days in September
2013; 492 of them are fraud (0.17%). For confidentiality the original
features were replaced by 28 PCA components ``V1..V28``; only ``Time``
(seconds since the first transaction) and ``Amount`` are in their raw form.

Feature engineering kept deliberately small:

* ``log_amount`` - ``log(1 + Amount)``; amounts are heavily right-skewed.
* ``hour_sin`` / ``hour_cos`` - hour of day on a circle. Raw ``Time`` only
  counts seconds from the start of the recording, so it does not generalise
  to new days, but the time of day does (fraud is relatively more common at
  night).

``Amount`` itself is kept outside the feature matrix as well, because the
cost-sensitive evaluation needs it in euros.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DataConfig
from .utils import get_logger

log = get_logger()

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS = ["Time", *V_COLUMNS, "Amount", "Class"]
FEATURE_COLUMNS = [*V_COLUMNS, "log_amount", "hour_sin", "hour_cos"]
EXPECTED_ROWS = 284_807


@dataclass
class Dataset:
    """Feature matrix plus the side information the evaluation needs."""

    X: np.ndarray  # (n, n_features) float64
    y: np.ndarray  # (n,) int 0/1
    amount: np.ndarray  # (n,) transaction amount in EUR
    time: np.ndarray  # (n,) seconds since first transaction
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    stats: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, idx: np.ndarray) -> Dataset:
        return Dataset(
            self.X[idx],
            self.y[idx],
            self.amount[idx],
            self.time[idx],
            self.feature_names,
            self.stats,
        )


# --------------------------------------------------------------------------- I/O
def download(url: str, path: str | Path) -> Path:
    """Download ``creditcard.csv`` (~150 MB) if it is not already there."""
    path = Path(path)
    if path.exists():
        log.info("%s already exists - skipping download", path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    log.info("Downloading %s -> %s", url, path)
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed, trusted URL from config
    df = pd.read_csv(tmp, nrows=5)
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        tmp.unlink()
        raise ValueError(
            f"Downloaded file does not look like creditcard.csv (missing {sorted(missing)})"
        )
    tmp.rename(path)
    return path


def read_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `fraudbench download`, or download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and set data.path."
        )
    df = pd.read_csv(path)
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return df


# ------------------------------------------------------------------- cleaning
def clean(df: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, dict]:
    stats = {
        "rows_raw": len(df),
        "frauds_raw": int(df["Class"].sum()),
        "missing_values": int(df[RAW_COLUMNS].isna().sum().sum()),
    }
    df = df.dropna(subset=RAW_COLUMNS)
    if drop_duplicates:
        dup = df.duplicated(subset=RAW_COLUMNS, keep="first")
        stats["duplicates_dropped"] = int(dup.sum())
        stats["duplicate_frauds_dropped"] = int(df.loc[dup, "Class"].sum())
        df = df[~dup]
    stats["rows"] = len(df)
    stats["frauds"] = int(df["Class"].sum())
    stats["fraud_rate"] = stats["frauds"] / max(stats["rows"], 1)
    return df.reset_index(drop=True), stats


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_amount"] = np.log1p(out["Amount"].clip(lower=0))
    hour = (out["Time"] // 3600) % 24
    out["hour"] = hour.astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out


def to_dataset(df: pd.DataFrame, stats: dict | None = None) -> Dataset:
    df = add_features(df)
    return Dataset(
        X=df[FEATURE_COLUMNS].to_numpy(dtype=np.float64),
        y=df["Class"].to_numpy(dtype=np.int64),
        amount=df["Amount"].to_numpy(dtype=np.float64),
        time=df["Time"].to_numpy(dtype=np.float64),
        stats=dict(stats or {}),
    )


def load_dataset(cfg: DataConfig, seed: int = 42) -> Dataset:
    df, stats = clean(read_raw(cfg.path), cfg.drop_duplicates)
    if cfg.max_rows is not None and len(df) > cfg.max_rows:
        df, _ = train_test_split(
            df, train_size=cfg.max_rows, stratify=df["Class"], random_state=seed
        )
        df = df.sort_values("Time", kind="stable").reset_index(drop=True)
        stats.update(rows=len(df), frauds=int(df["Class"].sum()), subsampled=True)
        stats["fraud_rate"] = stats["frauds"] / len(df)
    log.info(
        "Data: %d rows (%d duplicates dropped), %d frauds (%.3f%%)",
        stats["rows"],
        stats.get("duplicates_dropped", 0),
        stats["frauds"],
        100 * stats["fraud_rate"],
    )
    return to_dataset(df, stats)


# ------------------------------------------------------------------- splitting
def split_indices(ds: Dataset, test_size: float, how: str = "stratified", seed: int = 42):
    """Return ``(train_idx, test_idx)``.

    * ``stratified``: random split keeping the fraud rate equal in both parts.
    * ``temporal``: the earliest ``1 - test_size`` of transactions train, the
      rest test. No future information leaks into training, which is how a
      model is used in production; it is usually the harder setting.
    """
    idx = np.arange(len(ds))
    if how == "stratified":
        return train_test_split(idx, test_size=test_size, stratify=ds.y, random_state=seed)
    if how == "temporal":
        order = np.argsort(ds.time, kind="stable")
        cut = int(round(len(order) * (1 - test_size)))
        return np.sort(order[:cut]), np.sort(order[cut:])
    raise ValueError(f"Unknown split {how!r} (use 'stratified' or 'temporal')")


# ------------------------------------------------------------------- synthetic
def make_synthetic(
    n: int = 20_000, fraud_rate: float = 0.01, seed: int = 0, n_duplicates: int = 20
) -> pd.DataFrame:
    """A small stand-in with the same columns as creditcard.csv (tests and CI).

    Frauds are drawn from a shifted distribution in a few V columns, have a
    different amount profile and happen more at night, so every part of the
    pipeline has signal to find. It is not a substitute for the real data.
    """
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n,
        n_features=28,
        n_informative=8,
        n_redundant=4,
        n_clusters_per_class=2,
        weights=[1 - fraud_rate],
        flip_y=0.001,
        class_sep=1.2,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(X, columns=V_COLUMNS)
    df["Class"] = y
    hours = np.where(
        y == 1, rng.choice(24, size=n, p=_night_weights()), rng.integers(0, 24, size=n)
    )
    day = rng.integers(0, 2, size=n)
    df["Time"] = (day * 86400 + hours * 3600 + rng.integers(0, 3600, size=n)).astype(float)
    amount = np.where(y == 1, rng.lognormal(4.0, 1.5, size=n), rng.lognormal(3.2, 1.2, size=n))
    df["Amount"] = np.round(amount, 2)
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    if n_duplicates:
        df = pd.concat([df, df.sample(n_duplicates, random_state=seed)], ignore_index=True)
    return df[RAW_COLUMNS]


def _night_weights() -> np.ndarray:
    w = np.ones(24)
    w[:6] = 3.0
    return w / w.sum()
