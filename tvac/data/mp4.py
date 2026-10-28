"""Track boxes and frames from the LILA MP4s, for runs without the HDF5 files.

The normal MP4 is the HDF5 frame without its 1 px border, scaled to 8 bits
per clip, frame for frame; the metadata's track points are the HDF5 box
centres. Box sides come from the hot blob at each point in the `_filtered`
video. The tubes themselves are `crops.track_tube_v3` on the normal video,
with `GREY_PER_K` standing in for the kelvin scale.
"""

import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from tvac.features import blobs

BORDER_PX = 1
# Median MP4 grey levels per kelvin over 40 official-test clips (IQR 22-89).
GREY_PER_K = 42.0
# Median blob side over HDF5 box side, 364 official-test points.
BLOB_TO_BOX = 0.6
DEFAULT_SIDE_PX = 8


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


def track_regions(
    points: Sequence[Sequence[float]], filtered: np.ndarray
) -> np.ndarray:
    """Boxes in MP4 pixels around a track's metadata points.

    Each box is centred on its point, moved by the missing border. Its side is
    the larger side of the blob at the point divided by `BLOB_TO_BOX`; points
    without a blob take the track's median side, or `DEFAULT_SIDE_PX` if no
    point has one.

    Args:
        points: Metadata `[x, y, frame]` points, in HDF5 pixels.
        filtered: The clip's `_filtered` video.

    Returns:
        int64 (n_points, 7) rows laid out like HDF5 regions: x1, y1, x2, y2,
        frame, then two zero columns. Points past the last frame are dropped.
    """
    rows, sides = [], []
    for x, y, frame in points:
        frame = int(frame)
        if not 0 <= frame < len(filtered):
            continue
        cx, cy = x - BORDER_PX, y - BORDER_PX
        blob = blobs.blob_stats(filtered[frame], filtered[frame], cx, cy)
        side = None if blob is None else max(blob[1], blob[2]) / BLOB_TO_BOX
        rows.append((cx, cy, frame))
        sides.append(side)
    found = [s for s in sides if s is not None]
    fallback = float(np.median(found)) if found else DEFAULT_SIDE_PX
    out = np.zeros((len(rows), 7), np.int64)
    for i, ((cx, cy, frame), side) in enumerate(zip(rows, sides, strict=True)):
        # The epsilon keeps 6 / 0.6 = 10.000000000000002 a 10 px box.
        half = (fallback if side is None else side) / 2 - 1e-9
        out[i, :5] = (
            np.floor(cx - half),
            np.floor(cy - half),
            np.ceil(cx + half),
            np.ceil(cy + half),
            frame,
        )
    return out
