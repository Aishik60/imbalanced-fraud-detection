"""PyTorch models with a scikit-learn interface.

* :class:`TorchMLPClassifier` - feed-forward classifier trained with plain,
  class-weighted or **focal** binary cross-entropy, with early stopping on
  validation average precision.
* :class:`AutoencoderAnomalyDetector` - autoencoder trained on legitimate
  transactions only; the reconstruction error is the fraud score
  (semi-supervised anomaly detection).
* :class:`V1DAEPipeline` - the v1 notebook's approach reproduced faithfully
  (SMOTE -> denoising autoencoder -> classifier on the reconstructions, same
  layer sizes, noise level and epochs) with its bugs fixed, so it can be
  compared fairly with everything else.

Training loops slice tensors directly instead of going through a
``DataLoader``: with tabular data in memory this is several times faster.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split


# ----------------------------------------------------------------------- utils
def _seed(seed: int) -> torch.Generator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch.Generator().manual_seed(seed)


def _batches(n: int, batch_size: int, gen: torch.Generator, shuffle: bool = True):
    order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


def _split(X: np.ndarray, y: np.ndarray, val_fraction: float, seed: int):
    """Stratified train/validation split used for early stopping."""
    can_stratify = y is not None and np.bincount(y.astype(int), minlength=2).min() >= 4
    if val_fraction <= 0 or not can_stratify:
        return X, y, None, None
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=val_fraction, stratify=y, random_state=seed)
    return Xt, yt, Xv, yv


def mlp(
    in_features: int,
    hidden: tuple[int, ...],
    out_features: int,
    dropout: float = 0.0,
    batch_norm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_features
    for h in hidden:
        layers.append(nn.Linear(prev, h))
        if batch_norm:
            layers.append(nn.BatchNorm1d(h))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, out_features))
    return nn.Sequential(*layers)


# ------------------------------------------------------------------ focal loss
def focal_loss(
    logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0
) -> torch.Tensor:
    """Binary focal loss (Lin et al., 2017).

    ``FL = -alpha_t * (1 - p_t)**gamma * log(p_t)``. The ``(1 - p_t)**gamma``
    factor shrinks the loss of examples the model already gets right, so the
    many easy legitimate transactions stop dominating the gradient. With
    ``gamma = 0`` and ``alpha = 0.5`` it is ordinary (halved) cross-entropy.
    """
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = torch.exp(-ce)  # probability assigned to the true class
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t) ** gamma * ce).mean()


# --------------------------------------------------------------- MLP classifier
class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Binary MLP classifier: ``loss`` is ``"bce"``, ``"weighted"`` or ``"focal"``."""

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 2048,
        max_epochs: int = 40,
        patience: int = 5,
        loss: str = "bce",
        pos_weight: float | None = None,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        val_fraction: float = 0.1,
        random_state: int = 0,
    ):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.loss = loss
        self.pos_weight = pos_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.val_fraction = val_fraction
        self.random_state = random_state

    def _criterion(self, y: np.ndarray):
        if self.loss == "bce":
            return lambda z, t: F.binary_cross_entropy_with_logits(z, t)
        if self.loss == "weighted":
            pw = self.pos_weight or (np.sum(y == 0) / max(np.sum(y == 1), 1))
            pw_t = torch.tensor(float(pw))
            return lambda z, t: F.binary_cross_entropy_with_logits(z, t, pos_weight=pw_t)
        if self.loss == "focal":
            return lambda z, t: focal_loss(z, t, self.focal_alpha, self.focal_gamma)
        raise ValueError(f"Unknown loss {self.loss!r}")

    def fit(self, X, y):
        gen = _seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.float32)
        Xt, yt, Xv, yv = _split(X, y, self.val_fraction, self.random_state)
        self.net_ = mlp(X.shape[1], tuple(self.hidden_sizes), 1, self.dropout, batch_norm=True)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        crit = self._criterion(yt)
        Xt_t, yt_t = torch.from_numpy(Xt), torch.from_numpy(yt)
        best, best_state, bad = -np.inf, None, 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            self.n_epochs_ = epoch + 1
            self.net_.train()
            for idx in _batches(len(Xt_t), self.batch_size, gen):
                if len(idx) < 2:
                    continue  # BatchNorm needs at least 2 samples
                opt.zero_grad(set_to_none=True)
                loss = crit(self.net_(Xt_t[idx]).squeeze(1), yt_t[idx])
                loss.backward()
                opt.step()
            if Xv is None:
                continue
            score = average_precision_score(yv, self._proba(Xv))
            self.history_.append(score)
            if score > best + 1e-5:
                best, bad = score, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.classes_ = np.array([0, 1])
        return self

    @torch.no_grad()
    def _proba(self, X) -> np.ndarray:
        self.net_.eval()
        out = []
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        for start in range(0, len(X_t), 65536):
            out.append(torch.sigmoid(self.net_(X_t[start : start + 65536]).squeeze(1)))
        return torch.cat(out).numpy().astype(np.float64)

    def predict_proba(self, X) -> np.ndarray:
        p = self._proba(X)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self._proba(X) >= 0.5).astype(int)


# ------------------------------------------------------ autoencoder anomaly
class AutoencoderAnomalyDetector(BaseEstimator):
    """Autoencoder trained on legitimate transactions only.

    It learns to reconstruct "normal" behaviour; frauds, never seen in
    training, reconstruct worse. The score is the per-sample mean squared
    reconstruction error (higher = more suspicious). Labels are used only to
    pick the legitimate rows, so it needs no fraud examples at all.
    """

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (20, 10),
        lr: float = 1e-3,
        batch_size: int = 1024,
        max_epochs: int = 50,
        patience: int = 5,
        val_fraction: float = 0.1,
        random_state: int = 0,
    ):
        self.hidden_sizes = hidden_sizes
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    def fit(self, X, y=None):
        gen = _seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        if y is not None:
            X = X[np.asarray(y) == 0]
        Xt, Xv = train_test_split(X, test_size=self.val_fraction, random_state=self.random_state)
        h = tuple(self.hidden_sizes)
        self.encoder_ = mlp(X.shape[1], h[:-1], h[-1])
        self.decoder_ = mlp(h[-1], tuple(reversed(h[:-1])), X.shape[1])
        params = list(self.encoder_.parameters()) + list(self.decoder_.parameters())
        opt = torch.optim.Adam(params, lr=self.lr)
        Xt_t, Xv_t = torch.from_numpy(Xt), torch.from_numpy(Xv)
        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.max_epochs):
            self.n_epochs_ = epoch + 1
            self.encoder_.train()
            self.decoder_.train()
            for idx in _batches(len(Xt_t), self.batch_size, gen):
                opt.zero_grad(set_to_none=True)
                xb = Xt_t[idx]
                loss = F.mse_loss(self.decoder_(F.relu(self.encoder_(xb))), xb)
                loss.backward()
                opt.step()
            val = float(self._errors(Xv_t).mean())
            if val < best - 1e-6:
                best, bad = val, 0
                best_state = (
                    {k: v.clone() for k, v in self.encoder_.state_dict().items()},
                    {k: v.clone() for k, v in self.decoder_.state_dict().items()},
                )
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.encoder_.load_state_dict(best_state[0])
        self.decoder_.load_state_dict(best_state[1])
        return self

    @torch.no_grad()
    def _errors(self, X_t: torch.Tensor) -> torch.Tensor:
        self.encoder_.eval()
        self.decoder_.eval()
        return ((self.decoder_(F.relu(self.encoder_(X_t))) - X_t) ** 2).mean(dim=1)

    def score_samples(self, X) -> np.ndarray:
        return (
            self._errors(torch.from_numpy(np.asarray(X, dtype=np.float32)))
            .numpy()
            .astype(np.float64)
        )


# ------------------------------------------------------------- v1 pipeline
class V1DAEPipeline(ClassifierMixin, BaseEstimator):
    """The v1 notebook's model, reproduced with its bugs fixed.

    1. SMOTE the (standardised) training data to a 1:1 ratio.
    2. Train a denoising autoencoder (31 -> 22 -> 15 -> 10 -> 15 -> 22 -> 31,
       Gaussian input noise 0.1, MSE, 20 epochs, batch 128) on the SMOTE data.
    3. Replace every sample by its reconstruction.
    4. Train the v1 classifier (22 -> 15 -> 10 -> 5 -> 2, dropout 0.2,
       cross-entropy, Adam with weight decay 1e-4, 20 epochs) on the
       reconstructed SMOTE data.

    Fixes relative to v1: the scaler is fit on training data only (done by the
    caller), P(fraud) is the softmax of the fraud logit (v1 used the winning
    class's probability), seeds are set, and the decision threshold is tuned
    by the benchmark like every other method.
    """

    def __init__(
        self, epochs: int = 20, batch_size: int = 128, noise: float = 0.1, random_state: int = 0
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.noise = noise
        self.random_state = random_state

    def fit(self, X, y):
        from imblearn.over_sampling import SMOTE

        gen = _seed(self.random_state)
        Xs, ys = SMOTE(random_state=self.random_state).fit_resample(np.asarray(X), np.asarray(y))
        Xs_t = torch.from_numpy(Xs.astype(np.float32))
        ys_t = torch.from_numpy(ys.astype(np.int64))
        d = Xs.shape[1]
        self.dae_ = nn.Sequential(
            nn.Linear(d, 22),
            nn.ReLU(),
            nn.Linear(22, 15),
            nn.ReLU(),
            nn.Linear(15, 10),
            nn.ReLU(),
            nn.Linear(10, 15),
            nn.ReLU(),
            nn.Linear(15, 22),
            nn.ReLU(),
            nn.Linear(22, d),
        )
        opt = torch.optim.Adam(self.dae_.parameters(), lr=1e-3)
        for _ in range(self.epochs):
            self.dae_.train()
            for idx in _batches(len(Xs_t), self.batch_size, gen):
                xb = Xs_t[idx]
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(self.dae_(xb + self.noise * torch.randn_like(xb)), xb)
                loss.backward()
                opt.step()
        Xd_t = self._denoise(Xs_t)
        self.clf_ = nn.Sequential(
            nn.Linear(d, 22),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(22, 15),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(15, 10),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(5, 2),
        )
        opt = torch.optim.Adam(self.clf_.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(self.epochs):
            self.clf_.train()
            for idx in _batches(len(Xd_t), self.batch_size, gen):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.clf_(Xd_t[idx]), ys_t[idx])
                loss.backward()
                opt.step()
        self.classes_ = np.array([0, 1])
        return self

    @torch.no_grad()
    def _denoise(self, X_t: torch.Tensor) -> torch.Tensor:
        self.dae_.eval()
        return self.dae_(X_t)

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        self.clf_.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        p = F.softmax(self.clf_(self._denoise(X_t)), dim=1)[:, 1].numpy().astype(np.float64)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
