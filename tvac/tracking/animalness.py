"""A linear "is this box on an animal?" probe on full-frame features.

Trained per tubelet on tracks labelled as an animal vs false-positive, then
averaged over a track piece. Class balancing is per tubelet, so long tracks
weigh more, and the ledger's 0.5 cut (`RULES_V2.min_animalness`) holds for
this training mix only.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tvac.models import vjepa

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
    targets: np.ndarray,
    groups: np.ndarray,
    n_folds: int = 5,
) -> np.ndarray:
    """Animal probability for every row from a probe that never saw its group.

    Args:
        features: (n, dim) tubelet features.
        targets: (n,) 1 animal, 0 false-positive, -1 unlabelled. Unlabelled
            rows are scored but never trained on.
        groups: (n,) camera site per row. Grouping by anything finer (clip,
            track) lets site appearance leak into the scores.
        n_folds: Folds.

    Returns:
        (n,) probabilities.

    Raises:
        ValueError: If a training fold lacks either class.
    """
    p = np.full(len(features), np.nan)
    labelled = targets >= 0
    for train, test in GroupKFold(n_folds).split(features, groups=groups):
        train = train[labelled[train]]
        if len(np.unique(targets[train])) < 2:
            raise ValueError("a training fold lacks animals or false positives")
        sub = train[subsample(len(train))]
        probe = make_probe().fit(features[sub], targets[sub])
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
    lo = first_frame // vjepa.TUBELET
    hi = last_frame // vjepa.TUBELET
    vals = [
        p[(steps >= lo) & (steps <= hi) & np.isfinite(p)]
        for steps, p in trajectories
    ]
    vals = np.concatenate(vals) if vals else np.zeros(0)
    return float(vals.mean()) if len(vals) else float("nan")
