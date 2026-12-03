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
    is_animal = logp.argmax(1) != fp_class
    for idx in tracks.groupby("clip").indices.values():
        if len(idx) < 2:
            continue
        animals = idx[is_animal[idx]]
        if len(animals) < 2:
            continue
        total = logp[animals].sum(0)
        out[animals] = logp[animals] + beta * (
            (total - logp[animals]) / (len(animals) - 1)
        )
    return log_softmax(out)


def visit_smooth(
    logp: np.ndarray,
    tracks: pd.DataFrame,
    beta: float,
    fp_class: int,
    window_s: float = VISIT_WINDOW_S,
    *,
    skip_unknown_site: bool = False,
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
        skip_unknown_site: If True, do not smooth across location-less
            (`site == 0`) clips.

    Returns:
        Renormalised log-probabilities.
    """
    _check_finite(logp)
    out = logp.copy()
    is_animal = logp.argmax(1) != fp_class
    timed = tracks.assign(i=np.arange(len(tracks))).dropna(subset=["t"])
    by_clip = timed.groupby("clip")
    clip_idx = {c: g["i"].to_numpy() for c, g in by_clip}
    clip_mean = {c: logp[i].mean(0) for c, i in clip_idx.items()}
    clip_info = by_clip[["t", "site"]].first()
    for site, g in clip_info.groupby("site"):
        if skip_unknown_site and site == 0:
            continue
        if len(g) < 2:
            continue
        order = np.argsort(g["t"].to_numpy(), kind="stable")
        clips = g.index.to_numpy()[order]
        starts = g["t"].to_numpy()[order]
        means = np.stack([clip_mean[c] for c in clips])
        prefix = np.zeros((len(clips) + 1, logp.shape[1]), dtype=np.float64)
        np.cumsum(means, axis=0, out=prefix[1:])
        lo = np.searchsorted(starts, starts - window_s, side="left")
        hi = np.searchsorted(starts, starts + window_s, side="right")
        counts = hi - lo - 1
        for k, c in enumerate(clips):
            count = int(counts[k])
            if count <= 0:
                continue
            idx = clip_idx[c]
            animals = idx[is_animal[idx]]
            if not len(animals):
                continue
            m = (prefix[hi[k]] - prefix[lo[k]] - means[k]) / count
            out[animals] = logp[animals] + beta * m
    return log_softmax(out)
