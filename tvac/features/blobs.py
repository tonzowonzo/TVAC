"""Blob shape, contrast and gait features from the LILA MP4s.

The blob is the connected hot region nearest the track point in the
background-subtracted (`_filtered`) video; contrast is measured in the
normal video.
"""

import os
from collections.abc import Sequence

import av
import cv2
import numpy as np

WINDOW_PX = 30
MIN_PEAK = 5
MIN_THRESHOLD = 8
PEAK_FRACTION = 0.35
MAX_POINTS = 64
MIN_GAIT_POINTS = 12
STATS = (
    "area",
    "bw",
    "bh",
    "aspect",
    "fill",
    "fpeak",
    "fmean",
    "contrast",
    "rstd",
)


def read_gray_video(path: str | os.PathLike) -> np.ndarray:
    """Decodes an MP4 to a uint8 array (n_frames, height, width)."""
    with av.open(str(path)) as container:
        return np.stack(
            [f.to_ndarray(format="gray") for f in container.decode(video=0)]
        )


def blob_stats(
    filtered: np.ndarray, raw: np.ndarray, x: float, y: float
) -> tuple[float, ...] | None:
    """Measures the hot blob nearest a point in one frame.

    Args:
        filtered: Background-subtracted frame.
        raw: The same frame from the normal video.
        x: Track centre x.
        y: Track centre y.

    Returns:
        Values for `STATS`, or None if there is no blob near the point.
    """
    height, width = filtered.shape
    x0, y0 = int(max(0, x - WINDOW_PX)), int(max(0, y - WINDOW_PX))
    x1 = int(min(width, x + WINDOW_PX))
    y1 = int(min(height, y + WINDOW_PX))
    win = filtered[y0:y1, x0:x1].astype(np.float32)
    if win.size == 0 or win.max() < MIN_PEAK:
        return None
    threshold = max(MIN_THRESHOLD, PEAK_FRACTION * win.max())
    n, labels, stats, centres = cv2.connectedComponentsWithStats(
        (win >= threshold).astype(np.uint8)
    )
    if n < 2:
        return None
    k = 1 + np.argmin(
        np.hypot(centres[1:, 0] - (x - x0), centres[1:, 1] - (y - y0))
    )
    mask = labels == k
    rw = raw[y0:y1, x0:x1].astype(np.float32)
    ring = (
        cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(
            bool
        )
        & ~mask
    )
    w = stats[k, cv2.CC_STAT_WIDTH]
    h = stats[k, cv2.CC_STAT_HEIGHT]
    area = stats[k, cv2.CC_STAT_AREA]
    background = rw[ring].mean() if ring.any() else rw.mean()
    return (
        area,
        w,
        h,
        w / h,
        area / (w * h),
        win[mask].max(),
        win[mask].mean(),
        rw[mask].mean() - background,
        rw[mask].std(),
    )


def summarise(
    rows: Sequence[tuple[float, ...] | None], fps: float
) -> dict[str, float]:
    """Summarises per-frame blob stats over a track.

    Args:
        rows: `blob_stats` output per sampled point.
        fps: Effective sampling rate of `rows` in points per second.

    Returns:
        `blob_found_frac`; with at least 3 blobs also the median, 10th and
        90th percentiles and coefficient of variation of each stat; with at
        least `MIN_GAIT_POINTS` blobs also the dominant frequency of the area
        signal (`gait_hz`) and its share of the spectrum (`gait_power`).
    """
    a = np.array([r for r in rows if r is not None], dtype=float)
    out = {"blob_found_frac": len(a) / max(len(rows), 1)}
    if len(a) < 3:
        return out
    for i, name in enumerate(STATS):
        v = a[:, i]
        out[f"{name}_med"] = np.median(v)
        out[f"{name}_p10"] = np.percentile(v, 10)
        out[f"{name}_p90"] = np.percentile(v, 90)
        out[f"{name}_cv"] = v.std() / (abs(v.mean()) + 1e-3)
    s = a[:, 0] - a[:, 0].mean()
    if len(s) >= MIN_GAIT_POINTS:
        power = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
        freqs = np.fft.rfftfreq(len(s), 1 / fps)
        j = 1 + np.argmax(power[1:])
        out["gait_hz"] = freqs[j]
        out["gait_power"] = power[j] / (power[1:].sum() + 1e-9)
    return out


def track_blob_features(
    filtered: np.ndarray,
    raw: np.ndarray,
    points: Sequence[Sequence[float]],
    fps: float,
) -> dict[str, float]:
    """Blob features for one track, from up to `MAX_POINTS` of its points.

    Args:
        filtered: Decoded `_filtered` video.
        raw: Decoded normal video.
        points: The track's `(x, y, frame)` points.
        fps: Clip frame rate.

    Returns:
        `summarise` output, or an empty dict if fewer than 3 points fall
        inside both videos.
    """
    n = min(len(filtered), len(raw))
    pts = [p for p in points if 0 <= int(p[2]) < n]
    if len(pts) < 3:
        return {}
    span = (pts[-1][2] - pts[0][2] + 1) / fps
    if len(pts) > MAX_POINTS:
        pick = np.linspace(0, len(pts) - 1, MAX_POINTS).round().astype(int)
        pts = [pts[j] for j in pick]
    rows = [blob_stats(filtered[int(f)], raw[int(f)], x, y) for x, y, f in pts]
    return summarise(rows, len(pts) / span)
