"""Radiometric thermal proposal generator and Hungarian multi-object tracker.

Operates directly on raw `uint16` thermal frames (`hdf5.Clip.thermals`) with
zero dependency on upstream `.txt` track metadata, returning standard
`hdf5.HdfTrack` objects drop-in compatible with `tvac.models.classify`.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy import ndimage
from scipy import optimize

from tvac.data import crops
from tvac.data import hdf5
from tvac.data import thermal


@dataclasses.dataclass(frozen=True)
class Detection:
    """Single-frame bounding box proposal in frame coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    mass: int = 0


def _box_iou(a: tuple[float, float, float, float], b: Detection) -> float:
    ix1 = max(a[0], float(b.x1))
    iy1 = max(a[1], float(b.y1))
    ix2 = min(a[2], float(b.x2))
    iy2 = min(a[3], float(b.y2))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, float((b.x2 - b.x1) * (b.y2 - b.y1)))
    return inter / max(area_a + area_b - inter, 1e-6)


def propose_radiometric_blobs(
    thermals: np.ndarray,
    ffc_frames: np.ndarray,
    scale: float,
    *,
    min_delta_k: float = 1.4,
    k_sigma: float = 3.5,
    min_area: int = 9,
    max_area_frac: float = 0.45,
    close_size: int = 5,
    pad: int = 2,
) -> list[list[Detection]]:
    """Extracts per-frame warm-body proposals from background-subtracted ΔT.

    Uses morphological closing to keep fragmented limbs/tails attached to the
    animal torso and filters FFC frames, hot-pixel noise, and full-frame glare.

    Args:
        thermals: Raw uint16 frames `(n_frames, height, width)`.
        ffc_frames: Indices of flat-field correction frames to skip.
        scale: Raw units per kelvin (`thermal.kelvin_scale`).
        min_delta_k: Minimum warmth above clip background in Kelvin.
        k_sigma: Adaptive noise-floor multiplier on robust MAD.
        min_area: Minimum connected-component pixel area.
        max_area_frac: Maximum box area fraction of the frame.
        close_size: Square structuring element side for morphological closing.
        pad: Pixels to pad around each connected component box.

    Returns:
        List of length `len(thermals)` holding `Detection` lists per frame.
    """
    n_frames, height, width = thermals.shape
    if n_frames == 0:
        return []
    bg = crops.clip_background(thermals, ffc_frames)
    bg_zero = bg - float(np.median(bg))
    ffc_set = set(int(i) for i in ffc_frames)
    struct = np.ones((close_size, close_size), dtype=bool)
    max_area = int(height * width * max_area_frac)

    out: list[list[Detection]] = [[] for _ in range(n_frames)]
    for t in range(n_frames):
        if t in ffc_set:
            continue
        f = thermals[t].astype(np.float32)
        centred = f - float(np.median(f))
        warm = (centred - bg_zero) / scale
        mad = float(np.median(np.abs(warm))) * 1.4826
        thresh = max(min_delta_k, k_sigma * mad)
        mask = warm >= thresh
        if not mask.any():
            continue
        closed = ndimage.binary_closing(mask, structure=struct)
        labels, n_comp = ndimage.label(closed)
        if n_comp == 0:
            continue
        slices = ndimage.find_objects(labels)
        dets: list[Detection] = []
        for comp_id, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            ys, xs = slc
            sub_mask = labels[ys, xs] == comp_id
            area = int(sub_mask.sum())
            if area < min_area or area > max_area:
                continue
            x1 = max(0, int(xs.start) - pad)
            y1 = max(0, int(ys.start) - pad)
            x2 = min(width, int(xs.stop) + pad)
            y2 = min(height, int(ys.stop) + pad)
            if (x2 - x1) * (y2 - y1) > max_area:
                continue
            peak = float(warm[ys, xs][sub_mask].max())
            dets.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=peak,
                    mass=area,
                )
            )
        out[t] = dets
    return out


@dataclasses.dataclass
class _ActiveTrack:
    track_id: int
    box: tuple[float, float, float, float]
    vx: float
    vy: float
    age: int
    hits: int
    rows: list[list[int]]
    scores: list[float]


def _merge_two_tracks(a: hdf5.HdfTrack, b: hdf5.HdfTrack) -> hdf5.HdfTrack:
    """Merges two fragment tracks, taking the union box on shared frames."""
    by_f: dict[int, list[int]] = {}
    for r in a.regions:
        by_f[int(r[4])] = [int(v) for v in r]
    for r in b.regions:
        fi = int(r[4])
        if fi in by_f:
            cur = by_f[fi]
            x1 = min(cur[0], int(r[0]))
            y1 = min(cur[1], int(r[1]))
            x2 = max(cur[2], int(r[2]))
            y2 = max(cur[3], int(r[3]))
            by_f[fi] = [x1, y1, x2, y2, fi, (x2 - x1) * (y2 - y1), 0]
        else:
            by_f[fi] = [int(v) for v in r]
    rows = [by_f[f] for f in sorted(by_f)]
    return hdf5.HdfTrack(
        id=a.id,
        regions=np.asarray(rows, dtype=np.int64),
        human_tags=a.human_tags or b.human_tags,
        ai_tag=a.ai_tag or b.ai_tag,
    )


def _box_edge_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean gap (px) between two boxes (`0.0` when overlapping)."""
    dx = max(0.0, float(max(a[0], b[0]) - min(a[2], b[2])))
    dy = max(0.0, float(max(a[1], b[1]) - min(a[3], b[3])))
    return float(np.hypot(dx, dy))


def stitch_tracks(
    tracks: tuple[hdf5.HdfTrack, ...] | list[hdf5.HdfTrack],
    *,
    max_gap: int = 10,
    max_overlap: int = 18,
    max_dist_px: float = 24.0,
    max_edge_gap_px: float = 14.0,
) -> tuple[hdf5.HdfTrack, ...]:
    """Stitches fragmented tracks from pauses or body-part splits.

    Handles two common thermal tracking failure modes without merging two
    separate animals foraging side-by-side:
    1. Sequential handoff (`0 < start(B) - end(A) <= max_gap`) where `A`'s end
       box is within `max_dist_px` of `B`'s start box.
    2. Brief part-split handoff (`1 <= overlap <= max_overlap`, `end(B) >
       end(A)`) where two boxes on the same moving animal (e.g. head and feet
       separated by insulated feathers) stay within `max_edge_gap_px` on their
       shared frames before one dies and the other continues.
    """
    cur = sorted(tracks, key=lambda t: int(t.regions[0, 4]))
    changed = True
    while changed and len(cur) > 1:
        changed = False
        for i in range(len(cur)):
            a = cur[i]
            fa = {int(r[4]): r for r in a.regions}
            end_a = int(a.regions[-1, 4])
            best_j = -1
            best_dist = 1e9
            for j in range(len(cur)):
                if i == j:
                    continue
                b = cur[j]
                start_b = int(b.regions[0, 4])
                end_b = int(b.regions[-1, 4])
                if end_b <= end_a and start_b >= int(a.regions[0, 4]):
                    # Contained time span: only merge if physically close.
                    fb = {int(r[4]): r for r in b.regions}
                    shared = sorted(set(fa) & set(fb))
                    if shared and len(shared) <= max_overlap:
                        gaps = [_box_edge_gap(fa[f], fb[f]) for f in shared]
                        med_gap = float(np.median(gaps))
                        if med_gap <= max_edge_gap_px and med_gap < best_dist:
                            best_dist = med_gap
                            best_j = j
                    continue

                gap = start_b - end_a
                if 0 < gap <= max_gap:
                    # Case 1: sequential handoff after brief pause/dropout.
                    ra = a.regions[-1]
                    rb = b.regions[0]
                    cxa, cya = 0.5 * (ra[0] + ra[2]), 0.5 * (ra[1] + ra[3])
                    cxb, cyb = 0.5 * (rb[0] + rb[2]), 0.5 * (rb[1] + rb[3])
                    dist = float(np.hypot(cxb - cxa, cyb - cya))
                    if dist <= max_dist_px and dist < best_dist:
                        best_dist = dist
                        best_j = j
                elif gap <= 0 and end_b > end_a:
                    # Case 2: brief co-occurring body-part split handoff.
                    fb = {int(r[4]): r for r in b.regions}
                    shared = sorted(set(fa) & set(fb))
                    if 1 <= len(shared) <= max_overlap:
                        gaps = [_box_edge_gap(fa[f], fb[f]) for f in shared]
                        med_gap = float(np.median(gaps))
                        if med_gap <= max_edge_gap_px and med_gap < best_dist:
                            best_dist = med_gap
                            best_j = j
            if best_j >= 0:
                merged = _merge_two_tracks(cur[i], cur[best_j])
                cur[i] = merged
                cur.pop(best_j)
                changed = True
                break
    cur.sort(key=lambda t: int(t.regions[0, 4]))
    return tuple(cur)


def associate_detections(
    per_frame: list[list[Detection]],
    *,
    low_per_frame: list[list[Detection]] | None = None,
    max_age: int = 6,
    min_hits: int = 3,
    max_dist_px: float = 28.0,
    min_iou: float = 0.05,
    min_motion_px: float = 0.0,
    size_penalty: float = 0.25,
    smooth_wh_alpha: float = 0.45,
    stitch: bool = True,
) -> tuple[hdf5.HdfTrack, ...]:
    """Associates per-frame detections into multi-object tracks via Hungarian.

    Matches active tracks to new detections using a combined IoU, predicted-
    centroid distance, and log-area consistency cost matrix, bridging brief
    occlusions up to `max_age` frames and applying EMA smoothing to box `(w, h)`
    so single-frame sub-part detections cannot cause box-size flicker.

    Args:
        per_frame: Per-frame `Detection` lists from a detector or proposal step.
        low_per_frame: Optional low-confidence detections per frame used in
            ByteTrack stage-2 matching to recover paused active tracks without
            spawning new tracks.
        max_age: Maximum missed frames before terminating an active track.
        min_hits: Minimum matched frames required to keep a finished track.
        max_dist_px: Maximum centroid distance (px) for non-overlapping matches.
        min_iou: Minimum IoU that always permits a match regardless of distance.
        min_motion_px: Optional minimum total centroid displacement (px) to
            suppress static warm background objects.
        size_penalty: Weight on `|log(area_det / area_track)|` in the matching
            cost so tracks prefer detections with consistent scale.
        smooth_wh_alpha: EMA weight on the new detection's `(w, h)` (`1.0`
            disables smoothing, lower values damp single-frame size flicker).
        stitch: When `True`, run `stitch_tracks` after association to merge
            sequential pauses and brief body-part split handoffs.

    Returns:
        Tuple of `hdf5.HdfTrack` objects ready for `tvac` crop/physics/classify.
    """
    active: list[_ActiveTrack] = []
    finished: list[_ActiveTrack] = []
    next_id = 1

    for frame_idx, dets in enumerate(per_frame):
        # Predict current box positions via constant velocity.
        pred_boxes: list[tuple[float, float, float, float]] = []
        for tr in active:
            x1, y1, x2, y2 = tr.box
            pred_boxes.append((x1 + tr.vx, y1 + tr.vy, x2 + tr.vx, y2 + tr.vy))

        matched_tr: set[int] = set()
        matched_det: set[int] = set()
        if active and dets:
            big = 1e6
            cost = np.full((len(active), len(dets)), big, dtype=np.float64)
            for i, pbox in enumerate(pred_boxes):
                pcx = 0.5 * (pbox[0] + pbox[2])
                pcy = 0.5 * (pbox[1] + pbox[3])
                p_area = max(1.0, (pbox[2] - pbox[0]) * (pbox[3] - pbox[1]))
                for j, d in enumerate(dets):
                    iou = _box_iou(pbox, d)
                    dcx = 0.5 * (d.x1 + d.x2)
                    dcy = 0.5 * (d.y1 + d.y2)
                    dist = float(np.hypot(dcx - pcx, dcy - pcy))
                    if iou >= min_iou or dist <= max_dist_px:
                        d_area = max(1.0, float((d.x2 - d.x1) * (d.y2 - d.y1)))
                        size_cost = size_penalty * abs(
                            float(np.log(d_area / p_area))
                        )
                        cost[i, j] = (
                            (1.0 - iou) + 0.5 * (dist / max_dist_px) + size_cost
                        )
            row_ind, col_ind = optimize.linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind, strict=True):
                if cost[r, c] < big * 0.5:
                    matched_tr.add(int(r))
                    matched_det.add(int(c))
                    tr = active[int(r)]
                    d = dets[int(c)]
                    old_cx = 0.5 * (tr.box[0] + tr.box[2])
                    old_cy = 0.5 * (tr.box[1] + tr.box[3])
                    old_w = max(2.0, tr.box[2] - tr.box[0])
                    old_h = max(2.0, tr.box[3] - tr.box[1])
                    new_cx = 0.5 * (d.x1 + d.x2)
                    new_cy = 0.5 * (d.y1 + d.y2)
                    det_w = max(2.0, float(d.x2 - d.x1))
                    det_h = max(2.0, float(d.y2 - d.y1))
                    alpha = float(np.clip(smooth_wh_alpha, 0.05, 1.0))
                    sm_w = alpha * det_w + (1.0 - alpha) * old_w
                    sm_h = alpha * det_h + (1.0 - alpha) * old_h
                    sx1 = max(0, int(round(new_cx - 0.5 * sm_w)))
                    sy1 = max(0, int(round(new_cy - 0.5 * sm_h)))
                    sx2 = max(sx1 + 2, int(round(new_cx + 0.5 * sm_w)))
                    sy2 = max(sy1 + 2, int(round(new_cy + 0.5 * sm_h)))
                    dt = max(tr.age + 1, 1)
                    tr.vx = 0.5 * tr.vx + 0.5 * ((new_cx - old_cx) / dt)
                    tr.vy = 0.5 * tr.vy + 0.5 * ((new_cy - old_cy) / dt)
                    tr.box = (
                        float(sx1),
                        float(sy1),
                        float(sx2),
                        float(sy2),
                    )
                    tr.age = 0
                    tr.hits += 1
                    tr.rows.append([sx1, sy1, sx2, sy2, frame_idx, d.mass, 0])
                    tr.scores.append(d.score)

        # Stage 2 (ByteTrack): recover unmatched active tracks using low-score
        # detections (never spawning new tracks from low-score detections).
        low_dets = (
            low_per_frame[frame_idx]
            if (low_per_frame is not None and frame_idx < len(low_per_frame))
            else []
        )
        unmatched_tr_idx = [
            i for i in range(len(active)) if i not in matched_tr
        ]
        if unmatched_tr_idx and low_dets:
            big = 1e6
            cost2 = np.full(
                (len(unmatched_tr_idx), len(low_dets)), big, dtype=np.float64
            )
            for ui, ti in enumerate(unmatched_tr_idx):
                pbox = pred_boxes[ti]
                pcx = 0.5 * (pbox[0] + pbox[2])
                pcy = 0.5 * (pbox[1] + pbox[3])
                p_area = max(1.0, (pbox[2] - pbox[0]) * (pbox[3] - pbox[1]))
                for j, d in enumerate(low_dets):
                    iou = _box_iou(pbox, d)
                    dcx = 0.5 * (d.x1 + d.x2)
                    dcy = 0.5 * (d.y1 + d.y2)
                    dist = float(np.hypot(dcx - pcx, dcy - pcy))
                    if iou >= min_iou or dist <= max_dist_px:
                        d_area = max(1.0, float((d.x2 - d.x1) * (d.y2 - d.y1)))
                        size_cost = size_penalty * abs(
                            float(np.log(d_area / p_area))
                        )
                        cost2[ui, j] = (
                            (1.0 - iou) + 0.5 * (dist / max_dist_px) + size_cost
                        )
            r2, c2 = optimize.linear_sum_assignment(cost2)
            for ui, cj in zip(r2, c2, strict=True):
                if cost2[ui, cj] < big * 0.5:
                    ti = unmatched_tr_idx[int(ui)]
                    matched_tr.add(ti)
                    tr = active[ti]
                    d = low_dets[int(cj)]
                    old_cx = 0.5 * (tr.box[0] + tr.box[2])
                    old_cy = 0.5 * (tr.box[1] + tr.box[3])
                    old_w = max(2.0, tr.box[2] - tr.box[0])
                    old_h = max(2.0, tr.box[3] - tr.box[1])
                    new_cx = 0.5 * (d.x1 + d.x2)
                    new_cy = 0.5 * (d.y1 + d.y2)
                    det_w = max(2.0, float(d.x2 - d.x1))
                    det_h = max(2.0, float(d.y2 - d.y1))
                    alpha = float(np.clip(smooth_wh_alpha, 0.05, 1.0))
                    sm_w = alpha * det_w + (1.0 - alpha) * old_w
                    sm_h = alpha * det_h + (1.0 - alpha) * old_h
                    sx1 = max(0, int(round(new_cx - 0.5 * sm_w)))
                    sy1 = max(0, int(round(new_cy - 0.5 * sm_h)))
                    sx2 = max(sx1 + 2, int(round(new_cx + 0.5 * sm_w)))
                    sy2 = max(sy1 + 2, int(round(new_cy + 0.5 * sm_h)))
                    dt = max(tr.age + 1, 1)
                    tr.vx = 0.5 * tr.vx + 0.5 * ((new_cx - old_cx) / dt)
                    tr.vy = 0.5 * tr.vy + 0.5 * ((new_cy - old_cy) / dt)
                    tr.box = (float(sx1), float(sy1), float(sx2), float(sy2))
                    tr.age = 0
                    tr.hits += 1
                    tr.rows.append([sx1, sy1, sx2, sy2, frame_idx, d.mass, 0])
                    tr.scores.append(d.score)

        still_active: list[_ActiveTrack] = []
        for i, tr in enumerate(active):
            if i not in matched_tr:
                tr.age += 1
                tr.vx *= 0.8
                tr.vy *= 0.8
            if tr.age <= max_age:
                still_active.append(tr)
            else:
                finished.append(tr)
        active = still_active

        for j, d in enumerate(dets):
            if j not in matched_det:
                active.append(
                    _ActiveTrack(
                        track_id=next_id,
                        box=(
                            float(d.x1),
                            float(d.y1),
                            float(d.x2),
                            float(d.y2),
                        ),
                        vx=0.0,
                        vy=0.0,
                        age=0,
                        hits=1,
                        rows=[[d.x1, d.y1, d.x2, d.y2, frame_idx, d.mass, 0]],
                        scores=[d.score],
                    )
                )
                next_id += 1

    finished.extend(active)
    tracks: list[hdf5.HdfTrack] = []
    for tr in finished:
        if tr.hits < min_hits:
            continue
        arr = np.asarray(tr.rows, dtype=np.int64)
        if min_motion_px > 0.0 and len(arr) >= 2:
            cx = 0.5 * (arr[:, 0] + arr[:, 2])
            cy = 0.5 * (arr[:, 1] + arr[:, 3])
            disp = float(np.hypot(cx.max() - cx.min(), cy.max() - cy.min()))
            if disp < min_motion_px:
                continue
        tracks.append(
            hdf5.HdfTrack(
                id=tr.track_id,
                regions=arr,
                human_tags=(),
                ai_tag=None,
            )
        )
    tracks.sort(key=lambda t: int(t.regions[0, 4]))
    if stitch and len(tracks) > 1:
        return stitch_tracks(tracks)
    return tuple(tracks)


def detect_and_track(
    clip: hdf5.Clip,
    *,
    min_delta_k: float = 1.4,
    k_sigma: float = 3.5,
    min_area: int = 9,
    close_size: int = 5,
    max_age: int = 6,
    min_hits: int = 3,
    min_motion_px: float = 0.0,
) -> tuple[hdf5.HdfTrack, ...]:
    """Runs Stage-1 radiometric blob proposal + Hungarian tracking on a clip.

    Args:
        clip: Loaded `hdf5.Clip` (from `.cptv` or `.hdf5`).
        min_delta_k: Minimum warmth above clip background in Kelvin.
        k_sigma: Robust MAD multiplier for adaptive thresholding.
        min_area: Minimum blob area in pixels.
        close_size: Morphological closing kernel side.
        max_age: Max missed frames before closing a track.
        min_hits: Minimum frames required to keep a track.
        min_motion_px: Optional minimum track displacement in pixels.

    Returns:
        Detected `hdf5.HdfTrack` tuple.
    """
    if not len(clip.thermals):
        return ()
    scale = thermal.kelvin_scale(clip.thermals[0])
    per_frame = propose_radiometric_blobs(
        clip.thermals,
        clip.ffc_frames,
        scale,
        min_delta_k=min_delta_k,
        k_sigma=k_sigma,
        min_area=min_area,
        close_size=close_size,
    )
    return associate_detections(
        per_frame,
        max_age=max_age,
        min_hits=min_hits,
        min_motion_px=min_motion_px,
    )
