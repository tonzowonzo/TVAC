"""Sharing evidence between tracks of the same clip and the same visit.

Both operate on per-track log-probabilities. Tracks predicted as
false-positive are never moved. In clip pooling they also do not pull their
clip-mates; in visit smoothing a neighbouring clip contributes the mean of
all its tracks, false-positive ones included (as in the published models).

Raises ValueError on non-finite log-probabilities.
"""

import numpy as np
import pandas as pd

VISIT_WINDOW_S = 300


def log_softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise log-softmax."""
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def _check_finite(logp: np.ndarray) -> None:
    if not np.isfinite(logp).all():
        raise ValueError("non-finite log-probabilities")


def clip_pool(
    logp: np.ndarray, tracks: pd.DataFrame, beta: float, fp_class: int
) -> np.ndarray:
    """Adds `beta` × the mean log-probs of the clip's other animal tracks.

    Args:
        logp: (n, classes) log-probabilities.
        tracks: Aligned with `logp`; needs a `clip` column.
        beta: Pooling strength.
        fp_class: Index of false-positive.

    Returns:
        Renormalised log-probabilities.
    """
    _check_finite(logp)
    out = logp.copy()
    pred = logp.argmax(1)
    for idx in tracks.groupby("clip").indices.values():
        if len(idx) < 2:
            continue
        for i in idx:
            others = [j for j in idx if j != i and pred[j] != fp_class]
            if others and pred[i] != fp_class:
                out[i] = logp[i] + beta * logp[others].mean(0)
    return log_softmax(out)


def visit_smooth(
    logp: np.ndarray,
    tracks: pd.DataFrame,
    beta: float,
    fp_class: int,
    window_s: float = VISIT_WINDOW_S,
) -> np.ndarray:
    """Adds `beta` × the mean of neighbouring clips at the same site.

    A clip's neighbours are the other clips at its site that start within
    `window_s` seconds (inclusive); each neighbour contributes the mean
    log-probs of all its tracks.

    Args:
        logp: (n, classes) log-probabilities.
        tracks: Aligned with `logp`; needs `clip`, `site` and `t` (clip
            start, UTC seconds; NaN leaves a track out).
        beta: Smoothing strength.
        fp_class: Index of false-positive.
        window_s: Visit window in seconds.

    Returns:
        Renormalised log-probabilities.
    """
    _check_finite(logp)
    out = logp.copy()
    pred = logp.argmax(1)
    timed = tracks.assign(i=np.arange(len(tracks))).dropna(subset=["t"])
    by_clip = timed.groupby("clip")
    clip_idx = {c: g["i"].to_numpy() for c, g in by_clip}
    clip_mean = {c: logp[i].mean(0) for c, i in clip_idx.items()}
    clip_info = by_clip[["t", "site"]].first()
    for _, g in clip_info.groupby("site"):
        clips, starts = g.index.to_numpy(), g["t"].to_numpy()
        for c, t in zip(clips, starts, strict=True):
            near = clips[(np.abs(starts - t) <= window_s) & (clips != c)]
            if not len(near):
                continue
            m = np.mean([clip_mean[n] for n in near], 0)
            for i in clip_idx[c]:
                if pred[i] != fp_class:
                    out[i] = logp[i] + beta * m
    return log_softmax(out)
