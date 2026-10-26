"""All hand-made track features for one clip, in the published column order.

Known quirks, kept so the features match the published models:

* The MP4s are the HDF5 frames with a 1 px border cropped (158 × 118), but
  metadata points are in the 160 × 120 HDF5 frame, so blob windows sit 1 px
  off and edge distances use the MP4 size.
* The normal MP4 is contrast-stretched per frame, so blob contrast and peak
  values are 8-bit units, not kelvin.
* `n_tracks_clip` counts human-tagged tracks, not tracker output.
"""

import os
from collections.abc import Iterable
from collections.abc import Sequence
from typing import Any

import av
import numpy as np

from tvac.data import crops
from tvac.data import hdf5
from tvac.data import thermal
from tvac.features import blobs
from tvac.features import heat
from tvac.features import motion

MOTION_COLUMNS = (
    "n_points",
    "duration",
    "gap_frac",
    "v_mean",
    "v_med",
    "v_p10",
    "v_p90",
    "v_max",
    "v_std",
    "acc_med",
    "acc_p90",
    "turn_mean",
    "turn_med",
    "straightness",
    "path_len",
    "still_frac",
    "x_range",
    "y_range",
    "y_mean",
    "x_mean",
    "vert_ratio",
    "start_edge",
    "end_edge",
    "start_t",
    "n_tracks_clip",
)
BLOB_COLUMNS = (
    "blob_found_frac",
    *(f"{s}_{q}" for s in blobs.STATS for q in ("med", "p10", "p90", "cv")),
    "gait_hz",
    "gait_power",
)
HEAT_COLUMNS = (
    "hdf_radiometric",
    "hdf_model_35",
    "hdf_hour_sin",
    "hdf_hour_cos",
    "hdf_month",
    "hdf_dt_max_med",
    "hdf_dt_max_p90",
    "hdf_dt_mean_med",
    "hdf_t_abs_max_c",
    "hdf_ambient_c",
    "hdf_mass_med",
    "hdf_mass_p90",
    "hdf_mass_cv",
    "hdf_box_w_med",
    "hdf_box_h_med",
    "hdf_box_aspect_med",
    "hdf_ffc_frac",
)
PHYSICS_COLUMNS = MOTION_COLUMNS + BLOB_COLUMNS + HEAT_COLUMNS
_QUANTILES = ("med", "p10", "p90", "cv")
FEATURE_GROUPS = {
    "motion": (
        "n_points",
        "duration",
        "gap_frac",
        "v_mean",
        "v_med",
        "v_p10",
        "v_p90",
        "v_max",
        "v_std",
        "acc_med",
        "acc_p90",
        "turn_mean",
        "turn_med",
        "straightness",
        "path_len",
        "still_frac",
        "vert_ratio",
        "gait_hz",
        "gait_power",
    ),
    "position": (
        "x_range",
        "y_range",
        "y_mean",
        "x_mean",
        "start_edge",
        "end_edge",
        "start_t",
    ),
    "shape": (
        "blob_found_frac",
        *(
            f"{s}_{q}"
            for s in ("area", "bw", "bh", "aspect", "fill")
            for q in _QUANTILES
        ),
    ),
    "heat": (
        *(
            f"{s}_{q}"
            for s in ("fpeak", "fmean", "contrast", "rstd")
            for q in _QUANTILES
        ),
        "hdf_dt_max_med",
        "hdf_dt_max_p90",
        "hdf_dt_mean_med",
    ),
    "time": ("hdf_hour_sin", "hdf_hour_cos", "hdf_month"),
    "sensor": ("hdf_radiometric", "hdf_model_35", "hdf_ffc_frac"),
    "tracker": (
        "hdf_mass_med",
        "hdf_mass_p90",
        "hdf_mass_cv",
        "hdf_box_w_med",
        "hdf_box_h_med",
        "hdf_box_aspect_med",
    ),
    "temperature": ("hdf_t_abs_max_c", "hdf_ambient_c"),
    "labelling": ("n_tracks_clip",),
}
# Old-tracker clips record a blob mass of about 1 (about 28 on newer clips).
OLD_TRACKER_MAX_MASS = 2.0
NOT_IN_SIDE = ("hdf_month", "n_tracks_clip")
SIDE_COLUMNS = tuple(c for c in PHYSICS_COLUMNS if c not in NOT_IN_SIDE)
# Tracker-version artefacts (mass ~1 on old clips) and place/season proxies.
NOT_IN_TOKEN = NOT_IN_SIDE + (
    "hdf_mass_med",
    "hdf_mass_p90",
    "hdf_mass_cv",
    "hdf_box_w_med",
    "hdf_box_h_med",
    "hdf_box_aspect_med",
    "hdf_t_abs_max_c",
    "hdf_ambient_c",
)
TOKEN_COLUMNS = tuple(c for c in PHYSICS_COLUMNS if c not in NOT_IN_TOKEN)


def recorded_token_columns(record: Any) -> tuple[str, ...]:
    """The physics token columns a `*_val_probs.npz` records (() if none)."""
    if "physics_columns" not in record:
        return ()
    return tuple(str(c) for c in record["physics_columns"])


def group_ids(columns: Sequence[str]) -> np.ndarray:
    """Index into `FEATURE_GROUPS` of each column's group."""
    group_of = {
        c: i for i, cols in enumerate(FEATURE_GROUPS.values()) for c in cols
    }
    return np.array([group_of[c] for c in columns])


def old_tracker(features: Any) -> np.ndarray:
    """Tracks from the old tracker, from `hdf_mass_med` (NaN: not old)."""
    mass = np.asarray(features["hdf_mass_med"], dtype=float)
    return np.nan_to_num(mass, nan=np.inf) <= OLD_TRACKER_MAX_MASS


def clip_physics(
    meta: dict[str, Any],
    hdf_path: str | os.PathLike,
    video_dir: str | os.PathLike,
    track_indices: Iterable[int],
) -> dict[int, dict[str, float]]:
    """Reads a clip's HDF5 file and computes `track_physics`.

    An unreadable HDF5 file leaves the heat features out, as a missing one
    does.

    Args:
        meta: The clip's LILA metadata.
        hdf_path: The clip's raw HDF5 file.
        video_dir: Directory holding the clip's MP4s.
        track_indices: Indices into `meta["tracks"]`.

    Returns:
        Track index → feature name → value.
    """
    try:
        clip = hdf5.read_clip(hdf_path)
    except OSError:
        clip = None
    return track_physics(meta, clip, video_dir, track_indices)


def track_physics(
    meta: dict[str, Any],
    clip: hdf5.Clip | None,
    video_dir: str | os.PathLike,
    track_indices: Iterable[int],
    notes: list[str] | None = None,
) -> dict[int, dict[str, float]]:
    """Computes `PHYSICS_COLUMNS` for some of a clip's metadata tracks.

    Features that cannot be computed (no clip or match, unreadable MP4s, too
    few blobs) are left out of a track's dict, so they become NaN in a
    table.

    Args:
        meta: The clip's LILA metadata.
        clip: The clip's raw frames and tracks, or None if unavailable.
        video_dir: Directory holding the clip's MP4s.
        track_indices: Indices into `meta["tracks"]`.
        notes: If given, a message is appended for each skipped input.

    Returns:
        Track index → feature name → value.
    """
    fps = meta["frame_rate"]
    if clip is not None and not len(clip.thermals):
        clip = None
    if clip is not None:
        scale = thermal.kelvin_scale(clip.thermals[0])
        context = heat.clip_context(
            clip.start_time, clip.model, clip.thermals[0]
        )
    try:
        filtered = blobs.read_gray_video(
            os.path.join(video_dir, meta["filtered_video_filename"])
        )
        raw = blobs.read_gray_video(
            os.path.join(video_dir, meta["video_filename"])
        )
    except (av.error.FFmpegError, OSError, ValueError) as e:
        filtered = raw = None
        if notes is not None:
            notes.append(f"mp4: {type(e).__name__}: {e}")
    out = {}
    for i in track_indices:
        points = meta["tracks"][i]["points"]
        f = motion.point_features(points, fps, meta["width"], meta["height"])
        f["n_tracks_clip"] = len(meta["tracks"])
        if filtered is not None:
            f.update(blobs.track_blob_features(filtered, raw, points, fps))
        if clip is not None:
            f.update(context)
            f.update(_heat(clip, points[0], scale))
        out[i] = {k: float(v) for k, v in f.items() if not np.isnan(v)}
    return out


def _heat(
    clip: hdf5.Clip, first_point: list[float], scale: float
) -> dict[str, float]:
    match = hdf5.match_track(clip.tracks, first_point)
    if match is None or len(match.regions) < crops.MIN_CLEAN_FRAMES:
        return {}
    regions = crops.usable_regions(
        match.regions, len(clip.thermals), clip.ffc_frames
    )
    if not len(regions):
        return {}
    return heat.track_heat_features(
        clip.thermals, regions, clip.ffc_frames, scale
    )
