"""Label-free repair of Cacophony's tracks.

Each track is split where its heat drops at a change-point (the tracker
stayed on after the animal left), fragments of one animal are merged, and
pieces are flagged as cold, a warm footprint, or a duplicate of a hot piece.
"""

import dataclasses
from typing import Any

import numpy as np

from tvac.data import crops

MIN_TRACK_BOXES = 3
SD_FLOOR_K = 0.15
VELOCITY_BOXES = 4
EDGE_BOXES = 5
STILL_PX = 6
FOOTPRINT_SLOPE = -0.003
FOOTPRINT_MAX_K = 2.0
DUPLICATE_COVER = 0.5


@dataclasses.dataclass(frozen=True)
class RepairParams:
    """Repair thresholds; the defaults are the "r1" setting.

    Attributes:
        split_drop_k: Minimum heat difference (K) between the two sides.
        split_stat: Minimum difference / pooled SD for a split.
        min_seg: Minimum boxes on each side of a split.
        merge_gap: Maximum frames between fragments.
        merge_px: Maximum distance (px) from the extrapolated position.
        merge_logarea: Maximum |log area ratio| between fragments.
        merge_heat_k: Maximum heat difference (K) across the join.
        cold_k: Pieces with median heat below this are cold.
        near_px: Centre distance (px) for one piece to sit on another.
    """

    split_drop_k: float = 0.7
    split_stat: float = 2.0
    min_seg: int = 5
    merge_gap: int = 18
    merge_px: float = 25.0
    merge_logarea: float = 1.0
    merge_heat_k: float = 1.5
    cold_k: float = 1.0
    near_px: float = 6.0


DEFAULT_PARAMS = RepairParams()


@dataclasses.dataclass(frozen=True, eq=False)
class Piece:
    """A repaired track.

    Attributes:
        regions: int64 boxes (n, 7), one row per frame.
        heat: Median per-frame heat (K above the frame median).
        cold: Median heat below `RepairParams.cold_k`.
        footprint: Stationary, cooling and below `FOOTPRINT_MAX_K`.
        duplicate: Cold and sitting on a hot piece for most of its frames.
        src: Indices of the original tracks it came from.
    """

    regions: np.ndarray
    heat: float
    cold: bool
    footprint: bool
    duplicate: bool
    src: tuple[int, ...]


def frame_heat(
    regions: np.ndarray,
    thermals: np.ndarray,
    scale: float,
    frame_medians: np.ndarray,
) -> np.ndarray:
    """Per-box heat: box maximum minus the frame median, in kelvin.

    Boxes past the end of the clip or with no pixels get the track's median.
    """
    h = np.zeros(len(regions))
    for i, (x1, y1, x2, y2, frame) in enumerate(regions[:, :5]):
        if not 0 <= frame < thermals.shape[0]:
            h[i] = np.nan
            continue
        box = crops.box_pixels(thermals[frame], x1, y1, x2, y2)
        h[i] = (
            (float(box.max()) - frame_medians[frame]) / scale
            if box.size
            else np.nan
        )
    fill = np.nanmedian(h) if np.isfinite(h).any() else 0.0
    return np.nan_to_num(h, nan=fill)


def split(
    regions: np.ndarray,
    heat: np.ndarray,
    src: frozenset[int],
    p: RepairParams,
) -> list[tuple[np.ndarray, np.ndarray, frozenset[int]]]:
    """Recursively splits a track at its strongest heat change-point."""
    n = len(heat)
    if n < 2 * p.min_seg + 1:
        return [(regions, heat, src)]
    ks = np.arange(p.min_seg, n - p.min_seg)
    c1 = np.cumsum(heat)
    c2 = np.cumsum(heat * heat)
    n_a = ks
    n_b = n - ks
    mean_a = c1[ks - 1] / n_a
    mean_b = (c1[-1] - c1[ks - 1]) / n_b
    diff = np.abs(mean_a - mean_b)
    valid = (diff >= p.split_drop_k) & (np.maximum(mean_a, mean_b) >= p.cold_k)
    if not valid.any():
        return [(regions, heat, src)]
    ss_a = np.maximum(0.0, c2[ks - 1] - n_a * mean_a * mean_a)
    ss_b = np.maximum(0.0, (c2[-1] - c2[ks - 1]) - n_b * mean_b * mean_b)
    sd = np.sqrt((ss_a + ss_b) / n) + SD_FLOOR_K
    stat = np.where(valid, diff / sd, 0.0)
    j = int(np.argmax(stat))
    if stat[j] < p.split_stat or stat[j] == 0.0:
        return [(regions, heat, src)]
    cut = int(ks[j])
    return split(regions[:cut], heat[:cut], src, p) + split(
        regions[cut:], heat[cut:], src, p
    )


def _centre(box: np.ndarray) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], float)


def _median_area(regions: np.ndarray) -> float:
    w = np.maximum(0.0, regions[:, 2] - regions[:, 0])
    h = np.maximum(0.0, regions[:, 3] - regions[:, 1])
    return float(np.median(w * h)) + 1.0


def _join_distance(
    a: tuple[np.ndarray, np.ndarray, frozenset[int]],
    b: tuple[np.ndarray, np.ndarray, frozenset[int]],
    p: RepairParams,
) -> float | None:
    (ra, ha, _), (rb, hb, _) = a, b
    gap = int(rb[0, 4]) - int(ra[-1, 4])
    if not 0 < gap <= p.merge_gap:
        return None
    if min(ha.mean(), hb.mean()) < p.cold_k:
        return None
    tail = ha[-min(EDGE_BOXES, len(ha)) :].mean()
    head = hb[: min(EDGE_BOXES, len(hb))].mean()
    if abs(tail - head) > p.merge_heat_k:
        return None
    k = max(0, len(ra) - VELOCITY_BOXES)
    dt = max(1, int(ra[-1, 4]) - int(ra[k, 4]))
    v = (_centre(ra[-1]) - _centre(ra[k])) / dt
    d = float(np.hypot(*(_centre(ra[-1]) + v * gap - _centre(rb[0]))))
    log_ratio = abs(np.log(_median_area(ra) / _median_area(rb)))
    if d > p.merge_px or log_ratio > p.merge_logarea:
        return None
    return d


def merge(
    pieces: list[tuple[np.ndarray, np.ndarray, frozenset[int]]],
    p: RepairParams,
) -> list[tuple[np.ndarray, np.ndarray, frozenset[int]]]:
    """Greedily joins each piece to its nearest plausible continuation."""
    pieces = sorted(pieces, key=lambda q: q[0][0, 4])
    changed = True
    while changed:
        changed = False
        for i in range(len(pieces)):
            candidates = [
                (d, j)
                for j in range(len(pieces))
                if j != i
                and (d := _join_distance(pieces[i], pieces[j], p)) is not None
            ]
            if candidates:
                _, j = min(candidates)
                (ra, ha, sa), (rb, hb, sb) = pieces[i], pieces[j]
                pieces[i] = (
                    np.concatenate([ra, rb]),
                    np.concatenate([ha, hb]),
                    sa | sb,
                )
                del pieces[j]
                changed = True
                break
    return pieces


def overlap(a: np.ndarray, b: np.ndarray, near_px: float) -> float:
    """Fraction of a's boxes whose centre is within `near_px` of b's."""
    by_frame = {int(r[4]): r for r in b}
    hits = sum(
        1
        for r in a
        if int(r[4]) in by_frame
        and np.hypot(*(_centre(r) - _centre(by_frame[int(r[4])]))) <= near_px
    )
    return hits / max(len(a), 1)


def repair_clip(
    old_regions: list[np.ndarray],
    thermals: np.ndarray,
    scale: float,
    params: RepairParams = DEFAULT_PARAMS,
) -> list[Piece]:
    """Repairs every track of one clip.

    Args:
        old_regions: Box arrays of the clip's original tracks.
        thermals: Raw uint16 frames.
        scale: Raw units per kelvin.
        params: Thresholds.

    Returns:
        The repaired pieces, ordered by start frame. Tracks with fewer than
        `MIN_TRACK_BOXES` in-range boxes are dropped.
    """
    medians = np.median(thermals.reshape(len(thermals), -1), 1).astype(
        np.float64
    )
    raw = []
    for i, r in enumerate(old_regions):
        r = r[(r[:, 4] >= 0) & (r[:, 4] < len(thermals))].astype(np.int64)
        if len(r) < MIN_TRACK_BOXES:
            continue
        heat = frame_heat(r, thermals, scale, medians)
        raw += split(r, heat, frozenset({i}), params)
    raw = merge(raw, params)

    pieces: list[dict[str, Any]] = []
    for r, h, src in raw:
        centres = np.stack(
            [(r[:, 0] + r[:, 2]) / 2, (r[:, 1] + r[:, 3]) / 2], 1
        )
        still = np.ptp(centres, 0).max() < STILL_PX
        slope = np.polyfit(np.arange(len(h)), h, 1)[0] if len(h) > 3 else 0.0
        median = float(np.median(h))
        pieces.append(
            dict(
                regions=r,
                heat=median,
                cold=median < params.cold_k,
                footprint=bool(
                    still
                    and slope < FOOTPRINT_SLOPE
                    and median < FOOTPRINT_MAX_K
                ),
                src=tuple(sorted(src)),
            )
        )
    return [
        Piece(
            **q,
            duplicate=q["cold"]
            and any(
                overlap(q["regions"], o["regions"], params.near_px)
                >= DUPLICATE_COVER
                for o in pieces
                if o is not q and not o["cold"]
            ),
        )
        for q in pieces
    ]
