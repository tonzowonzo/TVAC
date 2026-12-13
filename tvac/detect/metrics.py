"""Evaluation metrics for standalone thermal animal detection and tracking."""

from __future__ import annotations

import dataclasses

import numpy as np

from tvac.data import hdf5

NON_ANIMAL_TAGS = frozenset({"false-positive", "insect", "unidentified", ""})


def regions_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Computes mean overlapping-frame IoU and temporal coverage of `gt`.

    Args:
        pred: Predicted track regions `(n, >=5)` with `[x1, y1, x2, y2, frame]`.
        gt: Ground-truth track regions `(m, >=5)`.

    Returns:
        Tuple `(mean_iou, gt_frame_coverage)` where `mean_iou` is the mean box
        IoU across frames where both tracks exist (0.0 if no overlap) and
        `gt_frame_coverage` is the fraction of `gt` frames overlapped with
        IoU > 0.
    """
    if not len(pred) or not len(gt):
        return 0.0, 0.0
    p_map = {int(r[4]): r[:4] for r in pred}
    ious: list[float] = []
    covered = 0
    for r in gt:
        f = int(r[4])
        if f not in p_map:
            continue
        pb = p_map[f]
        ix1 = max(int(pb[0]), int(r[0]))
        iy1 = max(int(pb[1]), int(r[1]))
        ix2 = min(int(pb[2]), int(r[2]))
        iy2 = min(int(pb[3]), int(r[3]))
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter > 0:
            area_p = max(0, int(pb[2] - pb[0])) * max(0, int(pb[3] - pb[1]))
            area_g = max(0, int(r[2] - r[0])) * max(0, int(r[3] - r[1]))
            iou = inter / max(area_p + area_g - inter, 1)
            ious.append(iou)
            covered += 1
        else:
            ious.append(0.0)
    if not ious:
        return 0.0, 0.0
    return float(np.mean(ious)), float(covered / len(gt))


@dataclasses.dataclass
class ClipTrackEval:
    """Per-clip tracking recall and fragmentation summary."""

    n_gt_animals: int
    n_pred: int
    matched_30: int
    matched_50: int
    mean_best_iou: float
    fragmentation: float
    extra_tracks: int


def evaluate_clip_tracks(
    pred_tracks: tuple[hdf5.HdfTrack, ...],
    gt_tracks: tuple[hdf5.HdfTrack, ...],
) -> ClipTrackEval:
    """Scores predicted tracks against human-labelled animal ground truth.

    Args:
        pred_tracks: Output of a detector/tracker.
        gt_tracks: Ground-truth tracks from `.txt` / `.hdf5`.

    Returns:
        `ClipTrackEval` summary for the clip.
    """
    gt_animals = [
        tr
        for tr in gt_tracks
        if tr.human_tags
        and any(t.lower() not in NON_ANIMAL_TAGS for t in tr.human_tags)
        and len(tr.regions) >= 3
    ]
    if not gt_animals:
        return ClipTrackEval(
            n_gt_animals=0,
            n_pred=len(pred_tracks),
            matched_30=0,
            matched_50=0,
            mean_best_iou=0.0,
            fragmentation=0.0,
            extra_tracks=len(pred_tracks),
        )

    best_ious: list[float] = []
    matched_30 = 0
    matched_50 = 0
    frags: list[int] = []
    used_preds: set[int] = set()

    for gt in gt_animals:
        best = 0.0
        n_overlap = 0
        for j, pr in enumerate(pred_tracks):
            iou, cov = regions_iou(pr.regions, gt.regions)
            if iou >= 0.2 and cov >= 0.15:
                n_overlap += 1
                used_preds.add(j)
            if iou > best and cov >= 0.15:
                best = iou
        best_ious.append(best)
        if best >= 0.3:
            matched_30 += 1
            frags.append(max(n_overlap, 1))
        if best >= 0.5:
            matched_50 += 1

    return ClipTrackEval(
        n_gt_animals=len(gt_animals),
        n_pred=len(pred_tracks),
        matched_30=matched_30,
        matched_50=matched_50,
        mean_best_iou=float(np.mean(best_ious)),
        fragmentation=float(np.mean(frags)) if frags else 0.0,
        extra_tracks=max(0, len(pred_tracks) - len(used_preds)),
    )
