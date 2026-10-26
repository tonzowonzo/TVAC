"""Late fusion, pooling and one-knob prior correction, tuned on validation.

The final prediction for each track is

    argmax( pool(w · log P_vjepa + (1 − w) · log P_physics) − τ · log prior )

where `pool` is clip pooling (strength b1) then visit smoothing (b2), and
the prior is the training class frequency. Both models are already trained
class-balanced, so −τ · log prior is a tuned boost for rare classes rather
than a removal of the training prior. A track whose own fused probability
reaches `trust` keeps its own call instead: pooling assumes one species per
scene, which fails for a person with their dog or a cat at a possum site.
w, b1, b2, τ and `trust` are the only tuned values; per-class offsets overfit
the validation set and are not used.
"""

import dataclasses
import itertools
from collections.abc import Sequence

import numpy as np
import pandas as pd

from tvac.evaluation import metrics
from tvac.fusion import pooling

EPS = 1e-6
W_GRID = tuple(np.linspace(0.5, 1.0, 6))
CLIP_GRID = (0.0, 0.5, 1.0, 2.0)
VISIT_GRID = (0.0, 0.5, 1.0)
TAU_GRID = tuple(np.arange(0, 1.51, 0.1))
TRUST_GRID = (2.0, 0.95, 0.9, 0.8, 0.7)


@dataclasses.dataclass(frozen=True)
class FusionParams:
    """Tuned post-processing settings.

    Attributes:
        w: Weight of the V-JEPA log-probs (physics gets 1 − w).
        clip_beta: Clip pooling strength (0 disables).
        visit_beta: Visit smoothing strength (0 disables).
        tau: Prior-correction strength.
        trust: Own fused probability at or above which a track keeps its own
            call, skipping pooling and the prior; above 1 never. With w < 1
            the fused probability is a renormalised mixture whose maximum
            runs lower, so the same threshold gates less often.
    """

    w: float
    clip_beta: float
    visit_beta: float
    tau: float = 0.0
    trust: float = 2.0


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
    own = np.exp(fuse(params.w, p_vjepa, p_physics))
    return _gate((logp - params.tau * prior).argmax(1), own, params.trust)


def _gate(pooled: np.ndarray, own: np.ndarray, trust: float) -> np.ndarray:
    """Tracks whose own probability reaches `trust` keep their own call."""
    return np.where(own.max(1) >= trust, own.argmax(1), pooled)


def tune(
    labels: np.ndarray,
    p_vjepa: np.ndarray,
    p_physics: np.ndarray,
    tracks: pd.DataFrame,
    prior: np.ndarray,
    fp_class: int,
    min_tracks: int = 20,
    w_grid: tuple[float, ...] = W_GRID,
    trust_grid: tuple[float, ...] = TRUST_GRID,
    classes: Sequence[int] | None = None,
    insect_class: int | None = None,
) -> FusionParams:
    """Grid-searches w, b1, b2 (gate allowed), then τ × `trust`, for recall.

    Args:
        labels: Class indices of the tuning tracks (validation or dev).
        p_vjepa: Their V-JEPA probabilities.
        p_physics: Their physics-model probabilities.
        tracks: The tuning tracks with `clip`, `site` and `t`.
        prior: Output of `log_prior`.
        fp_class: Index of false-positive.
        min_tracks: Classes with fewer tuning tracks are not scored (when
            `classes` is None).
        w_grid: Fusion weights to try; (1.0,) uses V-JEPA alone.
        trust_grid: Confidence gates to try; (2.0,) keeps the gate off, as in
            the first published models.
        classes: Classes to average recall over, as the reported score does.
        insect_class: If given, insect calls are scored as false-positive.

    Returns:
        The best settings. (w, b1, b2) are chosen at τ = 0 with the best gate
        for each, ties to the largest, as in the published models; then τ and
        `trust` are chosen together, ties to the first `trust_grid` entry
        (the gate off, by default) and the smallest τ.

    Raises:
        ValueError: If no tuning class can be scored.
    """

    def score(pred: np.ndarray) -> float:
        if insect_class is not None:
            pred = metrics.fold_insect(pred, insect_class, fp_class)
        return metrics.mean_recall(
            labels, pred, classes=classes, min_n=min_tracks
        )

    best: FusionParams | None = None
    best_score = -1.0
    best_logp = best_own = np.empty(0)
    for w in w_grid:
        own = np.exp(fuse(float(w), p_vjepa, p_physics))
        for b1, b2 in itertools.product(CLIP_GRID, VISIT_GRID):
            p = FusionParams(float(w), b1, b2)
            logp = pooled_logp(p, p_vjepa, p_physics, tracks, fp_class)
            pooled = logp.argmax(1)
            s = max(score(_gate(pooled, own, float(t))) for t in trust_grid)
            if s >= 0 and s >= best_score:
                best, best_score, best_logp, best_own = p, s, logp, own
    if best is None:
        raise ValueError(f"no tuning class has at least {min_tracks} tracks")
    tau, trust, joint = TAU_GRID[0], trust_grid[0], -1.0
    for t in trust_grid:
        for tau_k in TAU_GRID:
            pooled = (best_logp - tau_k * prior).argmax(1)
            s = score(_gate(pooled, best_own, float(t)))
            if s > joint:
                tau, trust, joint = float(tau_k), float(t), s
    return dataclasses.replace(best, tau=tau, trust=trust)
