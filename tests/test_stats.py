import numpy as np
import pandas as pd
import pytest

from fraudbench.stats import friedman_nemenyi, holm, wilcoxon_vs_baseline


def _folds(
    effects: dict[str, float], n_blocks: int = 10, noise: float = 0.01, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_blocks):
        base = rng.uniform(0.6, 0.8)
        for s, eff in effects.items():
            rows.append(
                {
                    "strategy": s,
                    "model": f"m{b % 2}",
                    "fold": f"f{b}",
                    "pr_auc": base + eff + rng.normal(0, noise),
                }
            )
    return pd.DataFrame(rows)


def test_holm_by_hand():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    assert holm(np.array([0.5]))[0] == 0.5


def test_friedman_finds_a_clear_winner():
    df = _folds({"none": 0.0, "good": 0.1, "bad": -0.1, "same": 0.0})
    res = friedman_nemenyi(df)
    assert res["avg_ranks"].index[0] == "good" and res["avg_ranks"]["good"] == pytest.approx(1.0)
    assert res["avg_ranks"].index[-1] == "bad"
    assert res["p_value"] < 1e-4 and res["cd"] > 0 and res["n_blocks"] == 10


def test_friedman_needs_enough_data():
    with pytest.raises(ValueError):
        friedman_nemenyi(_folds({"a": 0, "b": 0}))


def test_wilcoxon_vs_baseline():
    out = wilcoxon_vs_baseline(_folds({"none": 0.0, "good": 0.05, "same": 0.0}, n_blocks=12))
    good = out.set_index("strategy").loc["good"]
    assert good["wins"] == 12 and good["p_holm"] < 0.01
    assert set(out.columns) >= {"mean_diff", "p_value", "p_holm"}
