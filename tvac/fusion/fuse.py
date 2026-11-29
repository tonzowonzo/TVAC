"""Late fusion, pooling and one-knob prior correction, tuned on validation.

The final prediction for each track is

    argmax( pool(w · log P_vjepa + (1 − w) · log P_physics) − τ · log prior )

where `pool` is clip pooling (strength b1) then visit smoothing (b2), and
the prior is the training class frequency. A track whose own fused
probability reaches `trust` keeps its own call instead. w, b1, b2, τ and
`trust` are the only tuned values.
"""

import dataclasses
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
F1_TAU_GRID = tuple(
    sorted(
        (round(float(v), 2) for v in np.arange(-1.5, 1.51, 0.1)),
        key=lambda v: (abs(v), v),
    )
)
OBJECTIVES = ("recall", "f1")
TRUST_GRID = (2.0, 0.95, 0.9, 0.8, 0.7)
DEMOTE_GRID = (0.0, 0.6, 0.7, 0.8)
# Rare classes the model over-calls at low confidence.
DEMOTED = ("wallaby", "penguin")


@dataclasses.dataclass(frozen=True)
class FusionParams:
    """Tuned post-processing settings.

    Attributes:
        w: Weight of the V-JEPA log-probs (physics gets 1 − w).
        clip_beta: Clip pooling strength (0 disables).
        visit_beta: Visit smoothing strength (0 disables).
        tau: Prior-correction strength.
        trust: Own fused probability at or above which a track keeps its own
            call, skipping pooling and the prior; above 1 never.
        demote: Own probability below which a call of a `DEMOTED` class
            moves to the track's best other class; 0 disables.
    """

    w: float
    clip_beta: float
    visit_beta: float
    tau: float = 0.0
    trust: float = 2.0
    demote: float = 0.0


def log_prior(train_labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Log training-class frequencies.

    Raises:
        ValueError: If a class has no training tracks.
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


def _pool(
    logp: np.ndarray,
    params: FusionParams,
    tracks: pd.DataFrame,
    fp_class: int,
) -> np.ndarray:
    if params.clip_beta > 0:
        logp = pooling.clip_pool(logp, tracks, params.clip_beta, fp_class)
    if params.visit_beta > 0:
        logp = pooling.visit_smooth(logp, tracks, params.visit_beta, fp_class)
    return logp


def pooled_logp(
    params: FusionParams,
    p_vjepa: np.ndarray,
    p_physics: np.ndarray,
    tracks: pd.DataFrame,
    fp_class: int,
) -> np.ndarray:
    """Fused and pooled log-probabilities (no prior correction)."""
    return _pool(fuse(params.w, p_vjepa, p_physics), params, tracks, fp_class)


def predict(
    params: FusionParams,
    p_vjepa: np.ndarray,
    p_physics: np.ndarray,
    tracks: pd.DataFrame,
    prior: np.ndarray,
    fp_class: int,
    demoted: Sequence[int] = (),
) -> np.ndarray:
    """Final class index per track.

    Args:
        params: Tuned settings.
        p_vjepa: V-JEPA probabilities.
        p_physics: Physics-model probabilities.
        tracks: Aligned with the probabilities; needs `clip`, `site`, `t`.
        prior: Output of `log_prior`.
        fp_class: Index of false-positive.
        demoted: Class indices `params.demote` applies to.
    """
    base = fuse(params.w, p_vjepa, p_physics)
    own = np.exp(base)
    logp = _pool(base, params, tracks, fp_class)
    pred = _gate((logp - params.tau * prior).argmax(1), own, params.trust)
    return _demote(pred, own, params.demote, demoted)


def _gate(pooled: np.ndarray, own: np.ndarray, trust: float) -> np.ndarray:
    """Tracks whose own probability reaches `trust` keep their own call."""
    return np.where(own.max(1) >= trust, own.argmax(1), pooled)


def _demote(
    pred: np.ndarray, own: np.ndarray, threshold: float, demoted: Sequence[int]
) -> np.ndarray:
    """Calls of `demoted` classes the track itself puts under `threshold`.

    Such a call takes the track's own next choice, which may be
    false-positive or the other demoted class.
    """
    called = own[np.arange(len(pred)), pred]
    low = np.isin(pred, list(demoted)) & (called < threshold)
    if not low.any():
        return pred
    others = own[low].copy()
    others[np.arange(len(others)), pred[low]] = -1.0
    out = pred.copy()
    out[low] = others.argmax(1)
    return out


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
    demoted: Sequence[int] = (),
    demote_grid: tuple[float, ...] = DEMOTE_GRID,
    objective: str = "recall",
) -> FusionParams:
    """Grid-searches fusion, pooling, prior correction and optional demotion.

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
        trust_grid: Confidence gates to try; (2.0,) keeps the gate off.
        classes: Classes to average the metric over.
        insect_class: If given, insect calls are scored as false-positive (and
            insect-labelled tracks are excluded from macro-F1).
        demoted: Class indices `demote` applies to; empty leaves it 0.
        demote_grid: Demotion thresholds to try; (0.0,) keeps it off.
        objective: `"recall"` (mean per-class recall, `TAU_GRID >= 0`) or
            `"f1"` (macro F1, `F1_TAU_GRID` allowing negative `τ` to restore the
            class prior on logit-adjusted models).

    Returns:
        The best settings. (w, b1, b2) are chosen at τ = 0 with the best gate
        for each, ties to the largest, except that b2 stays 0 when no track
        has a time `t`; then τ and `trust` are chosen together, ties to the
        first `trust_grid` entry (the gate off, by default) and the smallest
        `|τ|` (negative first on ties under `"f1"`); then `demote` for macro F1
        over the tracks not labelled `insect_class`, ties to the first
        `demote_grid` entry.

    Raises:
        ValueError: If `objective` is unknown or no tuning class can be scored.
    """
    if objective not in OBJECTIVES:
        raise ValueError(
            f"unknown objective {objective!r}; expected one of {OBJECTIVES}"
        )

    def folded(pred: np.ndarray) -> np.ndarray:
        if insect_class is not None:
            pred = metrics.fold_insect(pred, insect_class, fp_class)
        return pred

    scored = labels != insect_class if insect_class is not None else slice(None)

    def score(pred: np.ndarray) -> float:
        fp_pred = folded(pred)
        if objective == "recall":
            return metrics.mean_recall(
                labels, fp_pred, classes=classes, min_n=min_tracks
            )
        return metrics.macro_scores(
            labels[scored], fp_pred[scored], classes=classes, min_n=min_tracks
        )[2]

    timed = np.isfinite(tracks["t"].to_numpy(dtype=float)).any()
    visit_grid = VISIT_GRID if timed else (0.0,)
    best: FusionParams | None = None
    best_score = -1.0
    best_logp = best_own = np.empty(0)
    for w in w_grid:
        base = fuse(float(w), p_vjepa, p_physics)
        own = np.exp(base)
        for b1 in CLIP_GRID:
            clipped = (
                pooling.clip_pool(base, tracks, b1, fp_class)
                if b1 > 0
                else base
            )
            for b2 in visit_grid:
                p = FusionParams(float(w), b1, b2)
                logp = (
                    pooling.visit_smooth(clipped, tracks, b2, fp_class)
                    if b2 > 0
                    else clipped
                )
                pooled = logp.argmax(1)
                s = max(score(_gate(pooled, own, float(t))) for t in trust_grid)
                if s >= 0 and s >= best_score:
                    best, best_score, best_logp, best_own = p, s, logp, own
    if best is None:
        raise ValueError(f"no tuning class has at least {min_tracks} tracks")
    tau_grid = TAU_GRID if objective == "recall" else F1_TAU_GRID
    tau, trust, joint = tau_grid[0], trust_grid[0], -1.0
    for t in trust_grid:
        for tau_k in tau_grid:
            pooled = (best_logp - tau_k * prior).argmax(1)
            s = score(_gate(pooled, best_own, float(t)))
            if s > joint:
                tau, trust, joint = float(tau_k), float(t), s
    best = dataclasses.replace(best, tau=tau, trust=trust)
    chosen, f1_best = best, -1.0
    gated = _gate((best_logp - tau * prior).argmax(1), best_own, trust)
    for d in demote_grid if demoted else (0.0,):
        pred = folded(_demote(gated, best_own, float(d), demoted))
        f1 = metrics.macro_scores(
            labels[scored], pred[scored], classes=classes, min_n=min_tracks
        )[2]
        if f1 > f1_best:
            f1_best, chosen = f1, dataclasses.replace(best, demote=float(d))
    return chosen
