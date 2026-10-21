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
    for i, (x1, y1, x2, y2, frame) in enumerate(regions[pick, :5]):
        f = thermals[frame]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        xs = int(np.clip(round(cx) - size // 2, 0, width - size))
        ys = int(np.clip(round(cy) - size // 2, 0, height - size))
        patch = f[ys : ys + size, xs : xs + size]
        out[i] = (thermal.delta_t(patch, np.median(f), scale) * 255).astype(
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
