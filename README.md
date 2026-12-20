# Imbalanced Fraud Detection

[![CI](https://github.com/Aishik60/imbalanced-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Aishik60/imbalanced-fraud-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-imbalanced--learn-f7931e)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

**Which class-imbalance technique actually works for credit-card fraud detection, and by how much?**
Only 0.17% of the 284,807 transactions in the ULB credit-card dataset are fraud. Everyone reaches for SMOTE.
This project benchmarks **12 resampling and cost-sensitive strategies across 4 models**, plus imbalance-aware
ensembles, focal loss, anomaly detectors and threshold tuning: **60 methods** under one leakage-free protocol. It
evaluates them with metrics that matter for fraud, including **money saved**, and checks whether the differences
are statistically real.

## Questions this project answers

1. Does resampling (SMOTE, ADASYN, Tomek links, ...) improve a fraud model at all, compared with doing nothing?
2. Is it the resampling that helps, or simply that it moves the decision threshold?
3. If you do resample, how much: fully balanced 1:1, or less?
4. What does resampling do to predicted probabilities, and can that be corrected?
5. Do purpose-built ensembles, focal loss or anomaly detectors beat a plain gradient-boosted model?
6. Do the conclusions survive a realistic train-on-the-past, test-on-the-future split?

## Methods compared

| Family | Strategies |
|---|---|
| Baseline | No treatment |
| Cost-sensitive | Class weights (all 4 models), focal loss (MLP) |
| Over-sampling | Random over-sampling, SMOTE, Borderline-SMOTE, ADASYN |
| Under-sampling | Random under-sampling, NearMiss-1 |
| Cleaning | Tomek links, Edited Nearest Neighbours, One-Sided Selection |
| Hybrid | SMOTE + Tomek, SMOTE + ENN |
| Imbalance-aware ensembles | Balanced Random Forest, EasyEnsemble, RUSBoost, Balanced Bagging |
| Anomaly detection | Isolation Forest (no labels), autoencoder trained on legitimate transactions only |
| v1 pipeline | SMOTE → denoising autoencoder → MLP (this repo's first version, bugs fixed) |

Every resampling and cost-sensitive strategy is crossed with **logistic regression, random forest, XGBoost and a
PyTorch MLP**, for 60 methods in total.

![What each resampling strategy does](reports/figures/resampling_demo.png)

## Results

<!-- RESULTS:START -->
> **Status:** the benchmark code is complete and tested (64 tests, plus timed runs on full-size synthetic data).
> The results on the real dataset come from one run of [`notebooks/run_on_kaggle.ipynb`](notebooks/run_on_kaggle.ipynb)
> (free Kaggle CPUs, about 2–3 hours) or `make benchmark` locally. That run writes
> [`reports/REPORT.md`](reports/REPORT.md) and fills this section automatically.
<!-- RESULTS:END -->

## Evaluation protocol

```mermaid
flowchart LR
    A["creditcard.csv<br/>284,807 rows"] --> B["Drop ~1,000 duplicates<br/>log-amount, hour of day"]
    B --> C{"Split 80 / 20"}
    C -->|train| D["Stratified 5-fold CV<br/>per fold: scale, resample,<br/>fit, score held-out fold"]
    D --> E["Out-of-fold scores<br/>CV PR-AUC, choose threshold"]
    C -->|test, untouched| F["Refit on all training data<br/>score test set"]
    E --> G["Test metrics at the<br/>CV-chosen threshold"]
    F --> G
```

- **No leakage.** Scaling and resampling are fit on the training part of each fold only. The test set is never
  used to choose anything, not even the threshold.
- **Metrics for rare events.** The primary metric is PR-AUC (average precision). Also reported: ROC-AUC,
  precision at 80% / 90% recall, and precision, recall, F1, F2 and MCC at the tuned threshold. Accuracy is never
  used: predicting "legitimate" for everything is 99.83% accurate.
- **Money, not just counts.** Each alert costs EUR 5 to investigate and each missed fraud costs its amount.
  Savings are reported for a global threshold and for the Bayes-optimal per-transaction rule (flag if
  P(fraud) × Amount ≥ EUR 5).
- **Statistics.** A Friedman test with a Nemenyi critical-difference diagram, and Wilcoxon signed-rank tests
  against no treatment with Holm correction.
- **Extra experiments.** A resampling-ratio sweep, probability calibration with the under-sampling correction of
  Dal Pozzolo et al. (2015), and a temporal split.

## Quickstart

```bash
git clone https://github.com/Aishik60/imbalanced-fraud-detection.git
cd imbalanced-fraud-detection
make install-cpu        # or: pip install -e ".[dev]"

make data               # downloads creditcard.csv (~150 MB) into data/
make quick              # ~1 min: 30k-row sample, 7 strategies, 2 models
make benchmark          # full run: ~3 h and ~2 GB RAM on a 2-core laptop; resumable (re-run continues where it stopped)
fraudbench report       # writes reports/REPORT.md and refreshes this README's results section
```

**No local resources?** Use [`notebooks/run_on_kaggle.ipynb`](notebooks/run_on_kaggle.ipynb). Kaggle already hosts
the dataset and provides free CPUs, and the notebook bundles every result into one small zip.

**Just checking it works?** `make smoke` runs everything on synthetic data in about 30 seconds.

Any setting can be overridden from the command line:

```bash
fraudbench run -e main --set cv.n_splits=3 "benchmark.models=[logreg,xgboost]" model_params.xgboost.n_estimators=800
```

## Project structure

```text
├── configs/              default.yaml (full benchmark) · quick.yaml · smoke_test.yaml
├── notebooks/            eda.ipynb (data exploration) · run_on_kaggle.ipynb (full run on Kaggle)
├── reports/              REPORT.md + figures/ (generated)
├── results/              summary CSVs, statistics, analysis.json (generated)
├── src/fraudbench/
│   ├── data.py           loading, de-duplication, features, stratified / temporal splits, synthetic data
│   ├── strategies.py     registry of resampling and cost-sensitive strategies (imbalanced-learn)
│   ├── models.py         LR / RF / XGBoost / MLP, imbalance-aware ensembles, Isolation Forest
│   ├── deep.py           PyTorch MLP (weighted / focal loss), autoencoder detector, v1 pipeline
│   ├── metrics.py        PR-AUC, thresholded metrics, cost & savings, threshold selection, calibration fix
│   ├── benchmark.py      resumable CV runner with per-fold resampling cache, evaluation
│   ├── stats.py          Friedman, Nemenyi critical difference, Wilcoxon + Holm
│   ├── experiments.py    main / ratio / temporal experiments and the analysis stage
│   ├── plots.py          every figure
│   ├── report.py         REPORT.md and README results, computed from the saved results
│   └── cli.py            the `fraudbench` command
└── tests/                64 pytest tests (synthetic data, no download needed)
```

## Design decisions

| Decision | Why |
|---|---|
| PR-AUC as the primary metric | With 0.17% positives, ROC-AUC is inflated by the huge number of easy negatives; PR-AUC focuses on the alerts. |
| Resample inside CV folds only | Resampling before splitting lets synthetic points built from test rows leak into training, the most common mistake with SMOTE. |
| Tune the threshold on out-of-fold predictions | A 0.5 threshold is arbitrary for rare events. Choosing it on CV keeps the test set clean. |
| Same hyper-parameters for every strategy | The question is what the strategy adds. Tuning each combination separately would mix the strategy's effect with the tuning's. |
| Cost-based evaluation | The business cares about money: a missed EUR 2,000 fraud is not the same as a missed EUR 1 fraud. |
| Cache resampled data per fold | Nearest-neighbour cleaners take minutes on 180k rows; computing them once per fold for all 4 models cuts the run time several-fold. |
| 100-tree random forest on 50% bootstrap samples | Measured on a full-size rehearsal: forest training about 5× faster (160 s → 30 s per fit), the forest having been three-quarters of the run time. |

## Limitations and future work

- One public dataset covering two days of 2013, with anonymised PCA features, so there is no room for domain
  feature engineering (e.g. customer history, velocity features).
- Fixed, sensible hyper-parameters for all strategies. Per-strategy tuning (e.g. with Optuna) could change close
  rankings.
- Next steps: GAN/VAE-based synthetic fraud generation, graph features, and drift monitoring over time.

## Dataset and citation

Credit Card Fraud Detection dataset by the Machine Learning Group of ULB (Université Libre de Bruxelles) and
Worldline, on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). See the Kaggle page for the
licence and the requested citations, including:

> A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi. *Calibrating Probability with Undersampling for
> Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence (SSCI), 2015.

Methods: Chawla et al. (2002) SMOTE · Han et al. (2005) Borderline-SMOTE · He et al. (2008) ADASYN ·
Tomek (1976) · Wilson (1972) ENN · Kubat & Matwin (1997) OSS · Batista et al. (2004) SMOTE+Tomek/ENN ·
Chen et al. (2004) Balanced RF · Liu et al. (2009) EasyEnsemble · Seiffert et al. (2010) RUSBoost ·
Lin et al. (2017) focal loss · Liu et al. (2008) Isolation Forest · Demšar (2006) statistical comparisons ·
Bahnsen et al. (2014) cost-sensitive savings.

## License

[MIT](LICENSE)
