"""Halves of the official test split, assigned by camera group.

Clips are linked when their background fingerprints correlate at least
`LINK_CORR`, when they share a named site, or when they are location-less
(site 0) and start within `LINK_WINDOW_S` of each other; connected components
are camera groups, and whole groups are assigned to one half. At location 0
one camera can span several groups, so the halves can share it.
`scripts/make_dev_split.py` writes the result to
`split_files/official_test_dev_clips.csv.gz`.
"""

from collections.abc import Collection
from collections.abc import Mapping

import cv2
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from tvac.fusion import pooling

FP_SIZE = (32, 24)
LINK_CORR = 0.93
LINK_WINDOW_S = pooling.VISIT_WINDOW_S
CHUNK = 1024


def fingerprint(first: np.ndarray, last: np.ndarray) -> np.ndarray | None:
    """Background fingerprint of a clip from its first and last frame.

    The two frames are averaged, block-averaged to `FP_SIZE`, centred and
    scaled to unit length, so a dot product is a correlation.

    Returns:
        float32 (FP_SIZE[0] * FP_SIZE[1],), or None for a flat frame.
    """
    frame = (first.astype(np.float32) + last.astype(np.float32)) / 2
    small = cv2.resize(frame, FP_SIZE, interpolation=cv2.INTER_AREA).ravel()
    small = small - float(small.mean())
    norm = float(np.linalg.norm(small))
    return small / norm if norm > 0 else None


def camera_groups(
    fingerprints: np.ndarray,
    sites: np.ndarray,
    starts: np.ndarray,
    corr: float = LINK_CORR,
    window_s: float = LINK_WINDOW_S,
) -> np.ndarray:
    """Camera group of each clip.

    Args:
        fingerprints: (n, d) unit-length fingerprints; a zero row links by
            site and time only.
        sites: Site per clip (0: no location).
        starts: Clip start, seconds (NaN: no time link).
        corr: Fingerprint correlation that links two clips.
        window_s: Start-time gap that links two location-less clips.

    Returns:
        int group index per clip.
    """
    n = len(fingerprints)
    rows, cols = [np.arange(n)], [np.arange(n)]
    for s in range(0, n, CHUNK):
        i, j = np.nonzero(fingerprints[s : s + CHUNK] @ fingerprints.T >= corr)
        rows.append(i + s)
        cols.append(j)
    named = np.flatnonzero(sites != 0)
    first = pd.Series(named).groupby(sites[named]).transform("first")
    rows.append(named)
    cols.append(first.to_numpy())
    lost = np.flatnonzero((sites == 0) & np.isfinite(starts))
    lost = lost[np.argsort(starts[lost], kind="stable")]
    near = np.diff(starts[lost]) <= window_s
    rows.append(lost[:-1][near])
    cols.append(lost[1:][near])
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def assign_halves(
    counts: pd.DataFrame,
    weights: Mapping[str, float],
    n_seeds: int,
    forced_dev: Collection = (),
) -> tuple[dict, float]:
    """Assigns whole groups to dev (0) or held-out (1).

    Groups are placed largest first (jittered per seed) on the side that
    brings every column's dev share closest to one half, with the squared
    error weighted per column; the seed with the lowest weighted error wins.

    Args:
        counts: Rows are groups, columns are counts to balance (tracks per
            class, sensor, ...).
        weights: Weight per column (missing columns weigh 1).
        n_seeds: Seeds to try.
        forced_dev: Groups that must be in dev.

    Returns:
        (side per group, weighted root-mean-square dev-share error).
    """
    v = counts.to_numpy(float)
    total = v.sum(0)
    total[total == 0] = 1
    w = np.array([weights.get(c, 1.0) for c in counts.columns])
    size = v.sum(1)
    forced_set = set(forced_dev)
    forced = [k for k, g in enumerate(counts.index) if g in forced_set]
    best_side, best_err = None, np.inf
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        acc = np.zeros((2, v.shape[1]))
        side = np.full(len(v), -1)
        acc[0] += v[forced].sum(0)
        side[forced] = 0
        for k in np.argsort(-size * rng.uniform(0.7, 1.3, len(v))):
            if side[k] >= 0:
                continue
            cost = [
                (w * ((acc[h] + v[k]) / total - 0.5) ** 2).sum()
                + (w * (acc[1 - h] / total - 0.5) ** 2).sum()
                for h in (0, 1)
            ]
            side[k] = int(np.argmin(cost))
            acc[side[k]] += v[k]
        err = float(np.sqrt((w * (acc[0] / total - 0.5) ** 2).sum() / w.sum()))
        if err < best_err:
            best_side, best_err = side, err
    assert best_side is not None
    return dict(zip(counts.index, best_side.tolist(), strict=True)), best_err
