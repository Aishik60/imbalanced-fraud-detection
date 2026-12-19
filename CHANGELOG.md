# Changelog

## [2.0.0] - 2026-12

The single notebook became a reproducible benchmark of class-imbalance strategies. v1 compared SMOTE with no treatment; v2 compares 60 methods (12 resampling and cost-sensitive strategies × 4 models, plus ensembles, focal loss, anomaly detectors and the v1 pipeline) under one leakage-free protocol, with statistical tests.

### Fixed
- **ROC curves and ROC-AUC were computed from hard 0/1 predictions** instead of scores, so every AUC that `model_statistics` reported was wrong. All curves and AUCs now use predicted probabilities or scores.
- **The neural network's recall-vs-threshold plot thresholded the wrong quantity.** `prob.max(dim=1)` returns the confidence of whichever class was predicted, not P(fraud). P(fraud) is now the fraud-class probability everywhere.
- **Data leakage.** The `Amount` scaler was fit on the full dataset before the train/test split. Scaling is now fit on each training fold only.
- **Duplicates.** About 1,000 exact duplicate transactions could appear in both train and test; they are removed before splitting.
- **Misleading comparisons.** Models were compared on accuracy and recall at a fixed 0.5 threshold. SMOTE + logistic regression looked best at 92% recall while its precision was 6% (1,509 false alarms). Models are now compared on PR-AUC, with the decision threshold tuned on out-of-fold predictions and precision, recall, F1, F2, MCC and money saved reported together.
- **One split, no validation, no seeds.** Results now come from stratified 5-fold cross-validation plus an untouched test set, with all randomness seeded.
- **The autoencoder learned from synthetic frauds.** In v1 the denoising autoencoder was trained on SMOTE output; the faithful reproduction keeps that for comparison, and a separate autoencoder anomaly detector is trained on legitimate transactions only.
- Hard-coded `F:/nilu/...` path; model weights (`Classifier.pt`, `denoiser.pt`) committed to git, with a file-name case mismatch (`Denoiser.pt` in the code).

### Added
- **Imbalance strategies:** random over-sampling, SMOTE, Borderline-SMOTE, ADASYN, random under-sampling, NearMiss-1, Tomek links, Edited Nearest Neighbours, One-Sided Selection, SMOTE + Tomek, SMOTE + ENN, and class weighting.
- **Imbalance-aware ensembles:** Balanced Random Forest, EasyEnsemble, RUSBoost and Balanced Bagging.
- **Focal loss** for the PyTorch MLP.
- **Anomaly detection:** Isolation Forest (unsupervised) and an autoencoder trained on legitimate transactions only.
- **Models:** logistic regression, random forest, XGBoost and a PyTorch MLP with early stopping, all crossed with every strategy.
- **v1 reproduction:** SMOTE → denoising autoencoder → MLP with the original layer sizes, noise and epochs, bugs fixed, evaluated under the same protocol.
- **Evaluation:** PR-AUC, ROC-AUC, precision at fixed recall, F1/F2/MCC at a tuned threshold, a money-based cost model (alert cost vs. fraud amount), Bayes-optimal per-transaction decisions, calibration (Brier score, reliability curves) and the under-sampling probability correction.
- **Experiments:** a resampling-ratio sensitivity study and a temporal split (train on earlier, test on later transactions).
- **Statistics:** Friedman test, Nemenyi critical-difference diagram, and Wilcoxon signed-rank tests against no treatment with Holm correction.
- **Engineering:** the `fraudbench` package and CLI, YAML configs with `--set` overrides, a resumable runner that caches resampled data per fold, an auto-generated analysis report (`fraudbench report`), an EDA notebook, a Kaggle notebook, 64 tests, GitHub Actions CI, ruff, pre-commit, a Makefile and an MIT licence.

### Removed
- `credit_card_fraud_using_denoising_autoencoder_and_smote.ipynb`, `Classifier.pt` and `denoiser.pt`. The notebook stays in the git history; models are retrained by the benchmark rather than stored.

## [1.0.0] - 2025-10
- Initial notebook: logistic regression and a decision tree, SMOTE, and a denoising autoencoder + PyTorch classifier.
