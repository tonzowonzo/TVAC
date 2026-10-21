"""A linear "is this box on an animal?" probe on full-frame features.

Trained per tubelet on tracks labelled as an animal vs false-positive, then
averaged over a track piece. A blind review found it right where heat alone
was wrong: of 30 heat-only false-positive → animal flips it rejected, 24
were not on an animal.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REJECT_BELOW = 0.5
MAX_TRAIN_ROWS = 300_000


def make_probe() -> Pipeline:
    """Standardised, class-balanced logistic regression (C = 0.1)."""
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    max_iter=300, C=0.1, class_weight="balanced"
                ),
            ),
        ]
    )


def subsample(n: int, seed: int = 0) -> np.ndarray:
    """At most `MAX_TRAIN_ROWS` random row indices."""
    return np.random.default_rng(seed).permutation(n)[:MAX_TRAIN_ROWS]


def out_of_fold(
    features: np.ndarray,
    is_animal: np.ndarray,
    groups: np.ndarray,
    n_folds: int = 5,
) -> np.ndarray:
    """Animal probability for every row from a probe that never saw its group.

    Args:
        features: (n, dim) tubelet features.
        is_animal: (n,) bool targets.
        groups: (n,) group per row, e.g. camera site.
        n_folds: Folds.

    Returns:
        (n,) probabilities.
    """
    p = np.full(len(features), np.nan)
    for train, test in GroupKFold(n_folds).split(features, groups=groups):
        sub = train[subsample(len(train))]
        probe = make_probe().fit(features[sub], is_animal[sub])
        p[test] = probe.predict_proba(features[test])[:, 1]
    return p


def piece_animalness(
    first_frame: int,
    last_frame: int,
    trajectories: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    """Mean animal probability over the tubelets a piece spans.

    Args:
        first_frame: The piece's first frame.
        last_frame: The piece's last frame.
        trajectories: (tubelet indices, probabilities) for each original
            track the piece came from.

    Returns:
        The mean, or NaN if no tubelet falls inside the piece.
    """
    lo, hi = first_frame // 2, last_frame // 2
    vals = [
        p[(steps >= lo) & (steps <= hi) & np.isfinite(p)]
        for steps, p in trajectories
    ]
    vals = np.concatenate(vals) if vals else np.zeros(0)
    return float(vals.mean()) if len(vals) else float("nan")
