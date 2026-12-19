"""Registry of class-imbalance strategies that act on the *training data*.

Each strategy is applied **only to the training part of a split** (inside
every cross-validation fold), after standardisation, never to validation or
test data. Resampling before splitting is the most common mistake with these
methods: synthetic points built from a test sample leak it into training.

Families:

* **baseline**      - train on the data as it is.
* **cost-sensitive**- keep the data, weight minority errors more in the loss.
* **over-sampling** - add minority samples (copies or synthetic interpolations).
* **under-sampling**- remove majority samples (randomly or by a rule).
* **cleaning**      - remove only ambiguous / noisy majority samples near the
  class boundary (Tomek links, ENN, OSS); the ratio barely changes.
* **hybrid**        - over-sample, then clean (SMOTE+Tomek, SMOTE+ENN). The
  cleaning step acts on *both* classes, as in Batista et al. (2004): after
  SMOTE the classes are equal in size, so "clean the majority only" is
  ambiguous and, in practice, removes nothing.

Stand-alone ensembles that resample internally (Balanced Random Forest,
EasyEnsemble, RUSBoost, Balanced Bagging) live in :mod:`fraudbench.models`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.under_sampling import (
    EditedNearestNeighbours,
    NearMiss,
    OneSidedSelection,
    RandomUnderSampler,
    TomekLinks,
)


@dataclass(frozen=True)
class Strategy:
    name: str
    label: str
    family: str
    description: str
    # Builds an imbalanced-learn sampler: (ratio, seed, n_jobs) -> sampler.
    # None for strategies that do not resample.
    factory: Callable | None = None
    # True when the model's loss should up-weight the minority class.
    weighted: bool = False
    # True when the target minority/majority ratio is meaningful.
    uses_ratio: bool = False


STRATEGIES: dict[str, Strategy] = {
    s.name: s
    for s in [
        Strategy("none", "No treatment", "baseline", "Train on the original, imbalanced data."),
        Strategy(
            "class_weight",
            "Class weights",
            "cost-sensitive",
            "Weight each class inversely to its frequency in the loss (no resampling).",
            weighted=True,
        ),
        Strategy(
            "random_over",
            "Random over-sampling",
            "over-sampling",
            "Duplicate random minority samples until the target ratio is reached.",
            lambda r, s, j: RandomOverSampler(sampling_strategy=r, random_state=s),
            uses_ratio=True,
        ),
        Strategy(
            "smote",
            "SMOTE",
            "over-sampling",
            "Create synthetic minority points on lines between a minority sample and one of its "
            "k=5 nearest minority neighbours (Chawla et al., 2002).",
            lambda r, s, j: SMOTE(sampling_strategy=r, random_state=s),
            uses_ratio=True,
        ),
        Strategy(
            "borderline_smote",
            "Borderline-SMOTE",
            "over-sampling",
            "SMOTE only from minority samples near the class boundary (most of whose neighbours "
            "are majority) (Han et al., 2005).",
            lambda r, s, j: BorderlineSMOTE(sampling_strategy=r, random_state=s),
            uses_ratio=True,
        ),
        Strategy(
            "adasyn",
            "ADASYN",
            "over-sampling",
            "Like SMOTE, but generate more synthetic points for minority samples that are harder "
            "to learn (more majority neighbours) (He et al., 2008).",
            lambda r, s, j: ADASYN(sampling_strategy=r, random_state=s),
            uses_ratio=True,
        ),
        Strategy(
            "random_under",
            "Random under-sampling",
            "under-sampling",
            "Drop random majority samples until the target ratio is reached.",
            lambda r, s, j: RandomUnderSampler(sampling_strategy=r, random_state=s),
            uses_ratio=True,
        ),
        Strategy(
            "near_miss",
            "NearMiss-1",
            "under-sampling",
            "Keep the majority samples whose average distance to their 3 nearest minority samples "
            "is smallest (Mani & Zhang, 2003).",
            lambda r, s, j: NearMiss(sampling_strategy=r, version=1, n_jobs=j),
            uses_ratio=True,
        ),
        Strategy(
            "tomek",
            "Tomek links",
            "cleaning",
            "Remove majority samples that form a Tomek link (mutual nearest neighbours of opposite "
            "classes) (Tomek, 1976).",
            lambda r, s, j: TomekLinks(n_jobs=j),
        ),
        Strategy(
            "enn",
            "Edited Nearest Neighbours",
            "cleaning",
            "Remove majority samples misclassified by their 3 nearest neighbours (Wilson, 1972).",
            lambda r, s, j: EditedNearestNeighbours(n_neighbors=3, n_jobs=j),
        ),
        Strategy(
            "one_sided_selection",
            "One-Sided Selection",
            "cleaning",
            "Keep majority samples a 1-NN rule needs to classify correctly, then remove Tomek links "
            "(Kubat & Matwin, 1997).",
            lambda r, s, j: OneSidedSelection(random_state=s, n_jobs=j),
        ),
        Strategy(
            "smote_tomek",
            "SMOTE + Tomek",
            "hybrid",
            "SMOTE, then remove both members of every Tomek link to clean the new class boundary "
            "(Batista et al., 2003).",
            lambda r, s, j: SMOTETomek(
                smote=SMOTE(sampling_strategy=r, random_state=s),
                tomek=TomekLinks(sampling_strategy="all", n_jobs=j),
                random_state=s,
            ),
            uses_ratio=True,
        ),
        Strategy(
            "smote_enn",
            "SMOTE + ENN",
            "hybrid",
            "SMOTE, then Edited Nearest Neighbours cleaning on both classes (Batista et al., 2004).",
            lambda r, s, j: SMOTEENN(
                smote=SMOTE(sampling_strategy=r, random_state=s),
                enn=EditedNearestNeighbours(sampling_strategy="all", n_neighbors=3, n_jobs=j),
                random_state=s,
            ),
            uses_ratio=True,
        ),
    ]
}


def get_strategy(name: str) -> Strategy:
    try:
        return STRATEGIES[name]
    except KeyError:
        raise KeyError(f"Unknown strategy {name!r}; choose from {sorted(STRATEGIES)}") from None


def make_sampler(name: str, ratio: float = 1.0, seed: int = 42, n_jobs: int = -1):
    """Return an imbalanced-learn sampler, or None for strategies that do not resample."""
    s = get_strategy(name)
    if s.factory is None:
        return None
    # imbalanced-learn interprets a float as minority/majority AFTER resampling;
    # 1.0 means fully balanced. "auto" is equivalent but warns less.
    r = "auto" if (not s.uses_ratio or ratio >= 1.0) else float(ratio)
    return s.factory(r, seed, n_jobs)


def resample(
    name: str, X: np.ndarray, y: np.ndarray, ratio: float = 1.0, seed: int = 42, n_jobs: int = -1
):
    """Apply a strategy to training data. Returns ``(X_res, y_res)``."""
    sampler = make_sampler(name, ratio, seed, n_jobs)
    if sampler is None:
        return X, y
    minority = int(np.sum(y == 1))
    majority = int(np.sum(y == 0))
    if get_strategy(name).uses_ratio and ratio < 1.0 and minority / max(majority, 1) >= ratio:
        return X, y  # already at or above the requested ratio
    return sampler.fit_resample(X, y)
