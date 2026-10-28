"""Track boxes and frames from the LILA MP4s, for runs without the HDF5 files.

The normal MP4 is the HDF5 frame without its 1 px border, frame for frame,
but each frame is stretched to 0-255 on its own, so its gain changes whenever
the frame's temperature range does. `align_gain` puts a clip's frames back on
one grey scale. The metadata's track points are the HDF5 box centres; box
sides come from the hot blob at each point in the `_filtered` video. The
tubes themselves are `crops.track_tube_v3` on the aligned normal video, with
`GREY_PER_K` standing in for the kelvin scale. That scale is only nominal: a
clip's true grey levels per kelvin depend on its scene, so the fixed channel
is a per-clip stretch rather than a kelvin scale.
"""

import os
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from tvac.features import blobs

BORDER_PX = 1
GAIN_PERCENTILES = (10, 60)
MIN_GAIN_SPAN = 2.0
# Grey levels per kelvin that match the fixed channel of the HDF5 tube at
# the median of 110 official-train tracks (per-track IQR 0.57-1.33 of it).
GREY_PER_K = 47.0
# With LOCAL_PEAK_FRACTION, the trade-off on official-train tracks between
# windows too large on false-positive tracks in moving vegetation (6% over
# 1.5x) and too small on boxes of 34 px or more (17% under 0.67x).
BLOB_TO_BOX = 0.55
DEFAULT_SIDE_PX = 8
LOCAL_RADIUS_PX = 4
LOCAL_PEAK_FRACTION = 0.6
SIDE_PERCENTILE = 25


def read_videos(
    video_dir: str | os.PathLike, metadata: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """The clip's normal and `_filtered` videos, uint8 (n_frames, h, w)."""
    normal = blobs.read_gray_video(
        os.path.join(video_dir, metadata["video_filename"])
    )
    filtered = blobs.read_gray_video(
        os.path.join(video_dir, metadata["filtered_video_filename"])
    )
    return normal, filtered


def calibration_frames(metadata: dict[str, Any]) -> np.ndarray:
    """The clip's flat-field-correction frames."""
    return np.asarray(metadata.get("calibration_frames") or [], np.int64)


def align_gain(frames: np.ndarray, skip_frames: np.ndarray) -> np.ndarray:
    """Puts a clip's frames on one grey scale.

    Each frame's `GAIN_PERCENTILES` (mostly background, so they follow the
    frame's gain and offset rather than the animal) are mapped linearly onto
    their medians over the clip. Frames in `skip_frames`, or whose two
    percentiles are less than `MIN_GAIN_SPAN` apart, take the mapping of the
    nearest frame that has one.

    Args:
        frames: uint8 (n_frames, height, width) normal video.
        skip_frames: Frames not to fit, e.g. flat-field corrections.

    Returns:
        float32 frames, unchanged if no frame can be fitted.
    """
    n = len(frames)
    out = frames.astype(np.float32)
    q = np.array([np.percentile(f, GAIN_PERCENTILES) for f in frames])
    frame = np.arange(n)
    fit = (q[:, 1] - q[:, 0] >= MIN_GAIN_SPAN) & ~np.isin(frame, skip_frames)
    if not fit.any():
        return out
    target = np.median(q[fit], axis=0)
    fitted = np.flatnonzero(fit)
    after = np.searchsorted(fitted, frame)
    lo = fitted[np.clip(after - 1, 0, len(fitted) - 1)]
    hi = fitted[np.clip(after, 0, len(fitted) - 1)]
    nearest = np.where(np.abs(frame - lo) <= np.abs(hi - frame), lo, hi)
    gain = (target[1] - target[0]) / (q[nearest, 1] - q[nearest, 0])
    out *= gain.astype(np.float32)[:, None, None]
    out += (target[0] - gain * q[nearest, 0]).astype(np.float32)[:, None, None]
    return out


def blob_side(filtered: np.ndarray, x: float, y: float) -> float | None:
    """Larger side of the hot blob at a point in a `_filtered` frame.

    The threshold is `LOCAL_PEAK_FRACTION` of the peak within
    `LOCAL_RADIUS_PX` of the point, so warmer things elsewhere in the window
    neither raise it nor, being cooler, join the blob. The blob containing
    the point is used, else the one whose centre is nearest.

    Returns:
        The side in pixels, or None if there is no blob near the point.
    """
    height, width = filtered.shape
    x0, y0 = int(max(0, x - blobs.WINDOW_PX)), int(max(0, y - blobs.WINDOW_PX))
    x1 = int(min(width, x + blobs.WINDOW_PX))
    y1 = int(min(height, y + blobs.WINDOW_PX))
    win = filtered[y0:y1, x0:x1]
    if win.size == 0:
        return None
    px = min(max(int(round(x)) - x0, 0), win.shape[1] - 1)
    py = min(max(int(round(y)) - y0, 0), win.shape[0] - 1)
    r = LOCAL_RADIUS_PX
    peak = win[max(py - r, 0) : py + r + 1, max(px - r, 0) : px + r + 1].max()
    if peak < blobs.MIN_PEAK:
        return None
    threshold = max(blobs.MIN_THRESHOLD, LOCAL_PEAK_FRACTION * peak)
    n, labels, stats, centres = cv2.connectedComponentsWithStats(
        (win >= threshold).astype(np.uint8)
    )
    if n < 2:
        return None
    k = labels[py, px]
    if k == 0:
        k = 1 + np.argmin(
            np.hypot(centres[1:, 0] - (x - x0), centres[1:, 1] - (y - y0))
        )
    return float(max(stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]))


def _span(centre: float, side: float) -> tuple[int, int]:
    """Integer [lo, hi) of about `side` px whose midpoint is `centre`."""
    odd = int(round(2 * centre)) % 2
    n = max(odd or 2, 2 * int(round((side - odd) / 2)) + odd)
    lo = int(round(centre - n / 2))
    return lo, lo + n


def track_regions(
    points: Sequence[Sequence[float]], filtered: np.ndarray
) -> np.ndarray:
    """Boxes in MP4 pixels around a track's metadata points.

    Each box is centred on its point, moved by the missing border. All take
    the `SIDE_PERCENTILE` percentile of the track's `blob_side`s divided by
    `BLOB_TO_BOX`, or `DEFAULT_SIDE_PX` if no point has a blob: a low
    percentile ignores the frames where the blob merges with something else.

    Args:
        points: Metadata `[x, y, frame]` points, in HDF5 pixels.
        filtered: The clip's `_filtered` video.

    Returns:
        int64 (n_points, 5) rows of x1, y1, x2, y2, frame, the first five
        columns of HDF5 regions. Points past the last frame are dropped.
    """
    rows, sides = [], []
    for x, y, frame in points:
        frame = int(frame)
        if not 0 <= frame < len(filtered):
            continue
        cx, cy = x - BORDER_PX, y - BORDER_PX
        rows.append((cx, cy, frame))
        side = blob_side(filtered[frame], cx, cy)
        if side is not None:
            sides.append(side)
    side = (
        float(np.percentile(sides, SIDE_PERCENTILE)) / BLOB_TO_BOX
        if sides
        else DEFAULT_SIDE_PX
    )
    out = np.zeros((len(rows), 5), np.int64)
    for i, (cx, cy, frame) in enumerate(rows):
        x1, x2 = _span(cx, side)
        y1, y2 = _span(cy, side)
        out[i] = (x1, y1, x2, y2, frame)
    return out
