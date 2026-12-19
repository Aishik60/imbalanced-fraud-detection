import numpy as np
import pandas as pd
import pytest

from fraudbench import benchmark as B
from fraudbench import metrics as M
from fraudbench.cli import main
from fraudbench.config import Config, apply_overrides, load_config
from fraudbench.data import split_indices


def test_parse_method_round_trip():
    for name in [
        "smote+xgboost",
        "smote@0.1+logreg",
        "class_weight+mlp",
        "balanced_rf",
        "isolation_forest",
        "v1_dae_pipeline",
    ]:
        assert B.parse_method(name).name == name
    m = B.parse_method("random_under@0.25+xgboost")
    assert (m.strategy, m.model, m.ratio, m.family) == (
        "random_under",
        "xgboost",
        0.25,
        "under-sampling",
    )
    assert not B.parse_method("isolation_forest").probabilistic
    with pytest.raises(KeyError):
        B.parse_method("smote+svm")


def test_main_methods_cover_the_grid(tiny_cfg):
    names = [m.name for m in B.main_methods(tiny_cfg)]
    assert len(names) == 5 * 2 + 1 + 2 and len(set(names)) == len(names)


def test_run_is_resumable_and_evaluation_uses_cv_threshold(tiny_cfg, dataset, monkeypatch):
    tr, te = split_indices(dataset, 0.2, "stratified", tiny_cfg.seed)
    methods = [B.parse_method(n) for n in ["none+logreg", "smote+xgboost", "isolation_forest"]]
    B.run(tiny_cfg, dataset, methods, "main", tr, te)

    calls = []
    monkeypatch.setattr(B, "_fit_score", lambda *a, **k: calls.append(a) or (np.zeros(1), 0.0))
    B.run(tiny_cfg, dataset, methods, "main", tr, te)
    assert calls == []  # everything was already on disk

    fold_df, summary = B.evaluate(tiny_cfg, dataset, methods, "main")
    assert len(fold_df) == 3 * 3 and set(summary["method"]) == {m.name for m in methods}
    row = summary.set_index("method").loc["none+logreg"]
    # the reported test threshold is the F1-optimal threshold of the OUT-OF-FOLD scores
    store = B.PredictionStore(tiny_cfg.out / "raw")
    folds = [store.load("main", "none+logreg", f"fold{k}") for k in range(3)]
    idx = np.concatenate([f["idx"] for f in folds])
    s = np.concatenate([f["scores"] for f in folds])
    assert row["test_threshold"] == pytest.approx(M.best_fbeta_threshold(dataset.y[idx], s))
    # every training row is scored exactly once out-of-fold, never a test row
    assert sorted(idx) == sorted(tr) and not set(idx) & set(te)
    assert np.isnan(summary.set_index("method").loc["isolation_forest"].get("test_brier", np.nan))


def test_config_overrides_and_defaults(tmp_path):
    cfg = load_config("configs/default.yaml")
    assert cfg.to_dict() == Config().to_dict()  # the YAML documents the built-in defaults
    cfg = apply_overrides(cfg, ["cv.n_splits=3", "model_params.xgboost.n_estimators=10"])
    assert cfg.cv.n_splits == 3 and cfg.model_params == {"xgboost": {"n_estimators": 10}}
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["cv.folds=3"])
    cfg.save(tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml").to_dict() == cfg.to_dict()


def test_cli_end_to_end(tiny_cfg, tmp_path, capsys):
    path = tmp_path / "cfg.yaml"
    tiny_cfg.save(path)
    assert main(["synthetic", "-c", str(path)]) == 0
    assert main(["all", "-c", str(path)]) == 0
    printed = capsys.readouterr().out
    assert "none+xgboost" in printed
    out, figs = tiny_cfg.out, tiny_cfg.reports / "figures"
    for f in [
        "main_summary.csv",
        "ratio_summary.csv",
        "temporal_summary.csv",
        "wilcoxon_vs_none.csv",
        "analysis.json",
    ]:
        assert (out / f).exists(), f
    for f in [
        "heatmap_test_pr_auc.png",
        "cd_diagram.png",
        "pr_curves.png",
        "calibration.png",
        "threshold_effect.png",
        "ratio_sensitivity.png",
        "temporal_vs_random.png",
        "cost_savings.png",
        "resampling_demo.png",
    ]:
        assert (figs / f).exists(), f
    summary = pd.read_csv(out / "main_summary.csv")
    assert summary["test_pr_auc"].between(0, 1).all()
    assert (tiny_cfg.reports / "tables.md").read_text().startswith("## Top 15 methods")


def test_report_numbers_match_results(tiny_cfg, tmp_path):
    from fraudbench.report import findings, write_report

    path = tmp_path / "cfg.yaml"
    tiny_cfg.save(path)
    main(["synthetic", "-c", str(path)])
    main(["all", "-c", str(path)])
    readme = tmp_path / "README.md"
    readme.write_text(
        "intro\n<!-- RESULTS:START -->\nPLACEHOLDER_BLOCK\n<!-- RESULTS:END -->\noutro\n"
    )
    report = write_report(tiny_cfg, readme).read_text()
    summary = pd.read_csv(tiny_cfg.out / "main_summary.csv")
    best = summary.iloc[0]
    assert f"test PR-AUC {best['test_pr_auc']:.3f}" in report
    assert findings(tiny_cfg)["best"]["method"] == best["method"]
    text = readme.read_text()
    assert "PLACEHOLDER_BLOCK" not in text and text.startswith("intro") and text.endswith("outro\n")
    assert best["label"] in text

    # A run whose report lives elsewhere (quick, smoke) must leave the README alone.
    other = tmp_path / "elsewhere"
    other.mkdir()
    other_readme = other / "README.md"
    other_readme.write_text("<!-- RESULTS:START -->\nKEEP_ME\n<!-- RESULTS:END -->\n")
    write_report(tiny_cfg, other_readme)
    assert "KEEP_ME" in other_readme.read_text()
