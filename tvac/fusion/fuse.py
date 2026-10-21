"""Late fusion, pooling and one-knob prior correction, tuned on validation.

The final prediction for each track is

    argmax( pool(w · log P_vjepa + (1 − w) · log P_physics) − τ · log prior )

where `pool` is clip pooling (strength b1) then visit smoothing (b2), and
the prior is the training class frequency. Both models are already trained
class-balanced, so −τ · log prior is a tuned boost for rare classes rather
than a removal of the training prior. w, b1, b2 and τ are the only tuned
values; per-class offsets overfit the validation set and are not used.
"""

import dataclasses
import itertools

import numpy as np
import pandas as pd

from tvac.evaluation import metrics
from tvac.fusion import pooling

EPS = 1e-6
W_GRID = tuple(np.linspace(0.5, 1.0, 6))
CLIP_GRID = (0.0, 0.5, 1.0, 2.0)
VISIT_GRID = (0.0, 0.5, 1.0)
TAU_GRID = tuple(np.arange(0, 1.51, 0.1))


@dataclasses.dataclass(frozen=True)
class FusionParams:
    """Tuned post-processing settings.

    Attributes:
        w: Weight of the V-JEPA log-probs (physics gets 1 − w).
        clip_beta: Clip pooling strength (0 disables).
        visit_beta: Visit smoothing strength (0 disables).
        tau: Prior-correction strength.
    """

    w: float
    clip_beta: float
    visit_beta: float
    tau: float = 0.0


def log_prior(train_labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Log training-class frequencies.

    Raises:
        ValueError: If a class has no training tracks (its boost would
            dominate every prediction).
    """
    counts = np.bincount(train_labels, minlength=n_classes)
    if (counts == 0).any():
        raise ValueError(
            f"classes without training tracks: {np.where(counts == 0)[0]}"
        )
    return np.log(counts / len(train_labels) + 1e-9)


def fuse(w: float, p_vjepa: np.ndarray, p_physics: np.ndarray) -> np.ndarray:
    """Weighted sum of log-probabilities, renormalised."""
    return pooling.log_softmax(
        w * np.log(p_vjepa + EPS) + (1 - w) * np.log(p_physics + EPS)
    )


def pooled_logp(
    params: FusionParams,
    p_vjepa: np.ndarray,
    p_physics: np.ndarray,
    tracks: pd.DataFrame,
    fp_class: int,
) -> np.ndarray:
    """Fused and pooled log-probabilities (no prior correction)."""
    logp = fuse(params.w, p_vjepa, p_physics)
    if params.clip_beta > 0:
        logp = pooling.clip_pool(logp, tracks, params.clip_beta, fp_class)
    if params.visit_beta > 0:
        logp = pooling.visit_smooth(logp, tracks, params.visit_beta, fp_class)
    return logp


def predict(
    params: FusionParams,
    p_vjepa: np.ndarray,
    p_physics: np.ndarray,
    tracks: pd.DataFrame,
    prior: np.ndarray,
    fp_class: int,
) -> np.ndarray:
    """Final class index per track."""
    logp = pooled_logp(params, p_vjepa, p_physics, tracks, fp_class)
    return (logp - params.tau * prior).argmax(1)


def tune(
    labels: np.ndarray,
    p_vjepa: np.ndarray,
    p_physics: np.ndarray,
    tracks: pd.DataFrame,
    prior: np.ndarray,
    fp_class: int,
    min_tracks: int = 20,
    w_grid: tuple[float, ...] = W_GRID,
) -> FusionParams:
    """Grid-searches w, b1, b2, then τ, for validation mean recall.

    Args:
        labels: Validation class indices.
        p_vjepa: Validation V-JEPA probabilities.
        p_physics: Validation physics-model probabilities.
        tracks: Validation tracks with `clip`, `site` and `t`.
        prior: Output of `log_prior`.
        fp_class: Index of false-positive.
        min_tracks: Classes with fewer validation tracks are not scored.
        w_grid: Fusion weights to try; (1.0,) uses V-JEPA alone.

    Returns:
        The best settings. Ties go to the largest (w, b1, b2), as in the
        published models, and then to the smallest τ.

    Raises:
        ValueError: If no validation class has at least `min_tracks` tracks.
    """

    def score(pred: np.ndarray) -> float:
        return metrics.mean_recall(labels, pred, min_n=min_tracks)

    best: FusionParams | None = None
    best_score = -1.0
    for w, b1, b2 in itertools.product(w_grid, CLIP_GRID, VISIT_GRID):
        p = FusionParams(float(w), b1, b2)
        s = score(
            pooled_logp(p, p_vjepa, p_physics, tracks, fp_class).argmax(1)
        )
        if s >= best_score:
            best, best_score = p, s
    if best is None:
        raise ValueError(
            f"no validation class has at least {min_tracks} tracks"
        )
    logp = pooled_logp(best, p_vjepa, p_physics, tracks, fp_class)
    tau = max(TAU_GRID, key=lambda t: score((logp - t * prior).argmax(1)))
    return dataclasses.replace(best, tau=float(tau))
