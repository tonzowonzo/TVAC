"""Fixed-size ΔT crops that follow a track through its clip."""

import numpy as np

from tvac.data import thermal

MIN_CLEAN_FRAMES = 3


def usable_regions(
    regions: np.ndarray, n_frames: int, skip_frames: np.ndarray
) -> np.ndarray:
    """Drops boxes past the end of the clip and, if enough remain, on FFC.

    Args:
        regions: Track boxes, one row per frame (column 4 is the frame).
        n_frames: Number of frames in the clip.
        skip_frames: Frames to avoid, e.g. flat-field-correction frames.

    Returns:
        The kept rows. Boxes on `skip_frames` are only kept if fewer than
        `MIN_CLEAN_FRAMES` boxes would remain without them.
    """
    regions = regions[(regions[:, 4] >= 0) & (regions[:, 4] < n_frames)]
    clean = regions[~np.isin(regions[:, 4], skip_frames)]
    return clean if len(clean) >= MIN_CLEAN_FRAMES else regions


def track_crops(
    thermals: np.ndarray,
    regions: np.ndarray,
    scale: float,
    n_out: int = 32,
    size: int = 48,
) -> np.ndarray:
    """Cuts a square ΔT crop centred on the track box in evenly spaced frames.

    Crops are shifted, not padded, to stay inside the frame.

    Args:
        thermals: Raw uint16 frames (n_frames, height, width).
        regions: Usable track boxes, from `usable_regions`.
        scale: Raw units per kelvin.
        n_out: Number of frames to sample along the track.
        size: Crop side in pixels.

    Returns:
        uint8 array (n_out, size, size), ΔT mapped to 0–255 and truncated,
        as the published models were trained.

    Raises:
        ValueError: If `regions` is empty.
    """
    if not len(regions):
        raise ValueError("track has no usable boxes")
    height, width = thermals.shape[1:]
    pick = np.linspace(0, len(regions) - 1, n_out).round().astype(int)
    out = np.empty((n_out, size, size), np.uint8)
    medians: dict[int, float] = {}
    for i, (x1, y1, x2, y2, frame) in enumerate(regions[pick, :5]):
        frame = int(frame)
        f = thermals[frame]
        if frame not in medians:
            medians[frame] = float(np.median(f))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        xs = int(np.clip(round(cx) - size // 2, 0, width - size))
        ys = int(np.clip(round(cy) - size // 2, 0, height - size))
        patch = f[ys : ys + size, xs : xs + size]
        out[i] = (thermal.delta_t(patch, medians[frame], scale) * 255).astype(
            np.uint8
        )
    return out


def box_pixels(
    frame: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> np.ndarray:
    """The pixels under a box, at least 1 × 1 when it touches the frame.

    Boxes are clamped to the frame; a box wholly outside gives an empty
    array rather than wrapping around to the far edge.
    """
    height, width = frame.shape[-2:]
    ys = min(max(y1, 0), height)
    ye = min(max(y1 + 1, y2, 0), height)
    xs = min(max(x1, 0), width)
    xe = min(max(x1 + 1, x2, 0), width)
    return frame[..., ys:ye, xs:xe]


V3_VIEW = 48
V3_TUBE_SIDE = 56
V3_MIN_WINDOW = 48
V3_BOX_SCALE = 1.4
STRETCH_FLOOR_K = 0.5
BACKGROUND_FRAMES = 100


def clip_background(
    thermals: np.ndarray, skip_frames: np.ndarray
) -> np.ndarray:
    """Per-pixel median of up to `BACKGROUND_FRAMES` evenly spaced frames.

    Args:
        thermals: Raw uint16 frames (n_frames, height, width).
        skip_frames: Frames to leave out (flat-field corrections), unless no
            other frames remain.

    Returns:
        float32 (height, width) background in raw units.
    """
    keep = np.setdiff1d(np.arange(len(thermals)), skip_frames)
    if not len(keep):
        keep = np.arange(len(thermals))
    n = min(BACKGROUND_FRAMES, len(keep))
    pick = keep[np.linspace(0, len(keep) - 1, n).round().astype(int)]
    return np.median(thermals[pick].astype(np.float32), axis=0)


def track_window(regions: np.ndarray, min_window: int = V3_MIN_WINDOW) -> float:
    """Side in frame pixels that the view covers for a track.

    `V3_BOX_SCALE` times the track's median box side, at least `min_window`.
    """
    sides = np.maximum(
        regions[:, 2] - regions[:, 0], regions[:, 3] - regions[:, 1]
    )
    return max(float(min_window), V3_BOX_SCALE * float(np.median(sides)))


def _cut(
    image: np.ndarray, cx: float, cy: float, span: int, fill: float
) -> np.ndarray:
    """A span x span window centred on (cx, cy), filled with `fill` outside."""
    height, width = image.shape
    x0 = int(round(cx - span / 2))
    y0 = int(round(cy - span / 2))
    out = np.full((span, span), fill, np.float32)
    xs, ys = max(x0, 0), max(y0, 0)
    xe, ye = min(x0 + span, width), min(y0 + span, height)
    if xe > xs and ye > ys:
        out[ys - y0 : ye - y0, xs - x0 : xe - x0] = image[ys:ye, xs:xe]
    return out


def track_tube_v3(
    thermals: np.ndarray,
    regions: np.ndarray,
    scale: float,
    background: np.ndarray,
    n_out: int,
    side: int = V3_TUBE_SIDE,
    min_window: int = V3_MIN_WINDOW,
) -> np.ndarray:
    """Three-channel tube around a track, for the v3 inputs.

    The tube covers `track_window(regions, min_window)` x side / V3_VIEW
    frame pixels around each box centre, padded (not shifted) past the frame
    edge, so its centre `V3_VIEW` px is the view. Channels:

    0. ΔT above the frame median on the fixed `thermal.delta_t` scale;
    1. the same ΔT stretched per track: median to 99.5th percentile over the
       tube maps to 0–255, with a range of at least `STRETCH_FLOOR_K`;
    2. warmth above the clip background (`clip_background`), each taken
       relative to its own median, stretched per track from 0 to its 99.5th
       percentile (at least `STRETCH_FLOOR_K`).

    Args:
        thermals: Raw uint16 frames (n_frames, height, width).
        regions: Usable track boxes, from `usable_regions`.
        scale: Raw units per kelvin.
        background: Output of `clip_background`.
        n_out: Frames to sample along the track.
        side: Tube side in pixels.
        min_window: Minimum view side in frame pixels (default
            `V3_MIN_WINDOW`; lower values zoom in on small/far animals).

    Returns:
        uint8 (n_out, 3, side, side).

    Raises:
        ValueError: If `regions` is empty.
    """
    import cv2

    if not len(regions):
        raise ValueError("track has no usable boxes")
    span = max(
        1, int(round(track_window(regions, min_window) * side / V3_VIEW))
    )
    interp = cv2.INTER_AREA if span > side else cv2.INTER_LINEAR
    background = background - np.median(background)
    pick = np.linspace(0, len(regions) - 1, n_out).round().astype(int)
    dt = np.empty((n_out, side, side), np.float32)
    warm = np.empty((n_out, side, side), np.float32)
    medians: dict[int, float] = {}
    for i, (x1, y1, x2, y2, frame) in enumerate(regions[pick, :5]):
        frame = int(frame)
        f = thermals[frame].astype(np.float32)
        if frame not in medians:
            medians[frame] = float(np.median(f))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        centred = f - medians[frame]
        d = centred / scale
        m = (centred - background) / scale
        dt[i] = cv2.resize(
            _cut(d, cx, cy, span, 0.0), (side, side), interpolation=interp
        )
        warm[i] = cv2.resize(
            _cut(m, cx, cy, span, 0.0), (side, side), interpolation=interp
        )
    fixed = (dt - thermal.DT_LO_K) / (thermal.DT_HI_K - thermal.DT_LO_K)
    lo = float(np.median(dt))
    stretched = (dt - lo) / max(
        float(np.percentile(dt, 99.5)) - lo, STRETCH_FLOOR_K
    )
    motion = warm / max(float(np.percentile(warm, 99.5)), STRETCH_FLOOR_K)
    out = np.stack([fixed, stretched, motion], axis=1)
    return np.round(np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)


def jitter_regions(
    regions: np.ndarray,
    *,
    width: int = 160,
    height: int = 120,
    scale_jitter: float = 0.15,
    center_jitter_px: float = 2.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Applies tracker-invariant scale and centroid jitter to track boxes.

    Simulates differences between `.txt` blob-tracker boxes, tight SAM/mask
    boxes, and CenterNet detections so classifiers do not overfit to one
    tracker's box padding or jitter profile (v9 Pillar 5).

    Args:
        regions: Track box array `(N, >=4)` with `[x1, y1, x2, y2, ...]`.
        width: Frame width in pixels for clamping.
        height: Frame height in pixels for clamping.
        scale_jitter: Max fractional scale perturbation (e.g. `0.15` = ±15%).
        center_jitter_px: Max per-frame centroid shift in pixels.
        rng: Optional NumPy random generator.

    Returns:
        Copy of `regions` with jittered `[x1, y1, x2, y2]` coordinates.
    """
    out = np.asarray(regions).copy()
    if len(out) == 0 or (scale_jitter <= 0.0 and center_jitter_px <= 0.0):
        return out
    gen = rng if rng is not None else np.random.default_rng()
    x1 = out[:, 0].astype(np.float64)
    y1 = out[:, 1].astype(np.float64)
    x2 = out[:, 2].astype(np.float64)
    y2 = out[:, 3].astype(np.float64)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = np.maximum(x2 - x1, 2.0)
    bh = np.maximum(y2 - y1, 2.0)

    # Consistent track-level scale bias + mild per-frame jitter.
    track_scale = float(gen.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))
    frame_scale = gen.uniform(
        1.0 - 0.35 * scale_jitter, 1.0 + 0.35 * scale_jitter, size=len(out)
    )
    sc = track_scale * frame_scale
    dx = gen.uniform(-center_jitter_px, center_jitter_px, size=len(out))
    dy = gen.uniform(-center_jitter_px, center_jitter_px, size=len(out))

    nx1 = np.clip(cx + dx - 0.5 * bw * sc, 0.0, float(width - 2))
    ny1 = np.clip(cy + dy - 0.5 * bh * sc, 0.0, float(height - 2))
    nx2 = np.clip(cx + dx + 0.5 * bw * sc, nx1 + 2.0, float(width))
    ny2 = np.clip(cy + dy + 0.5 * bh * sc, ny1 + 2.0, float(height))
    out[:, 0] = np.round(nx1)
    out[:, 1] = np.round(ny1)
    out[:, 2] = np.round(nx2)
    out[:, 3] = np.round(ny2)
    return out
