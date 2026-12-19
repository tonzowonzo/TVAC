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
NOT_IN_SIDE = ("hdf_month", "n_tracks_clip")
SIDE_COLUMNS = tuple(c for c in PHYSICS_COLUMNS if c not in NOT_IN_SIDE)
# Tracker-version artefacts (mass is 0 on old clips) and place/season proxies.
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
V8_EXTRA_TOKEN_COLUMNS = (
    "hdf_dt_pre_track",
    "hdf_dt_trend",
    "hdf_area_hf_power",
    "vy_sign_flips",
    "v_body_len",
)
V8_TOKEN_COLUMNS = TOKEN_COLUMNS + V8_EXTRA_TOKEN_COLUMNS


def add_v8_derived(feats: dict[str, float]) -> dict[str, float]:
    """Adds scale-invariant `v_body_len` from `v_med` and box/blob area."""
    v_med = feats.get("v_med", np.nan)
    bw = feats.get("hdf_box_w_med", np.nan)
    bh = feats.get("hdf_box_h_med", np.nan)
    if np.isfinite(v_med) and np.isfinite(bw) and np.isfinite(bh):
        feats["v_body_len"] = float(v_med / np.sqrt(max(bw * bh, 1.0)))
    else:
        feats["v_body_len"] = np.nan
    return feats


def token_columns_for_frame(columns: Iterable[str]) -> tuple[str, ...]:
    """Returns `V8_TOKEN_COLUMNS` if v8 extras exist, else `TOKEN_COLUMNS`."""
    col_set = set(columns)
    if all(c in col_set for c in V8_EXTRA_TOKEN_COLUMNS):
        return V8_TOKEN_COLUMNS
    return TOKEN_COLUMNS


def token_columns_by_count(n_physics: int) -> tuple[str, ...]:
    """Maps a checkpoint's physics input width (0, 71, 76) to column names.

    Raises:
        ValueError: If `n_physics` does not match a known vocabulary.
    """
    if n_physics == 0:
        return ()
    if n_physics == len(TOKEN_COLUMNS):
        return TOKEN_COLUMNS
    if n_physics == len(V8_TOKEN_COLUMNS):
        return V8_TOKEN_COLUMNS
    raise ValueError(f"unsupported physics feature count: {n_physics}")


def recorded_token_columns(record: Any) -> tuple[str, ...]:
    """The physics token columns a `*_val_probs.npz` records (() if none)."""
    if "physics_columns" not in record:
        return ()
    return tuple(str(c) for c in record["physics_columns"])


def augment_physics(
    physics: np.ndarray,
    *,
    noise_std: float = 0.15,
    feature_dropout: float = 0.10,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Applies tracker-invariant Gaussian noise and feature dropout (v9 P5).

    Operates on standardized physics feature vectors `(..., P)` during
    training so the classifier remains robust to tracker motion/scale shifts
    and missing or noisy physics channels.

    Args:
        physics: Standardized physics feature array `(..., P)`.
        noise_std: Std of additive zero-mean Gaussian noise.
        feature_dropout: Per-feature probability of zeroing out a channel.
        rng: Optional NumPy random generator.

    Returns:
        Augmented float32 physics array with the same shape as `physics`.
    """
    arr = np.asarray(physics, dtype=np.float32).copy()
    if noise_std <= 0.0 and feature_dropout <= 0.0:
        return arr
    gen = rng if rng is not None else np.random.default_rng()
    if noise_std > 0.0:
        arr += np.asarray(
            gen.normal(0.0, noise_std, size=arr.shape), dtype=np.float32
        )
    if feature_dropout > 0.0:
        keep = gen.random(arr.shape) >= feature_dropout
        arr = np.where(keep, arr, 0.0).astype(np.float32)
    return arr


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
    videos: tuple[np.ndarray, np.ndarray] | None = None,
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
        videos: The clip's `_filtered` and normal videos, if already
            decoded; read from `video_dir` otherwise.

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
    filtered: np.ndarray | None
    raw: np.ndarray | None
    try:
        filtered, raw = videos or (
            blobs.read_gray_video(
                os.path.join(video_dir, meta["filtered_video_filename"])
            ),
            blobs.read_gray_video(
                os.path.join(video_dir, meta["video_filename"])
            ),
        )
    except (
        av.error.FFmpegError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as e:
        filtered = raw = None
        if notes is not None:
            notes.append(f"mp4: {type(e).__name__}: {e}")
    out = {}
    for i in track_indices:
        points = meta["tracks"][i]["points"]
        f = motion.point_features(points, fps, meta["width"], meta["height"])
        f["n_tracks_clip"] = len(meta["tracks"])
        if filtered is not None and raw is not None:
            f.update(blobs.track_blob_features(filtered, raw, points, fps))
        if clip is not None:
            f.update(context)
            f.update(_heat(clip, points[0], scale))
        out[i] = {k: float(v) for k, v in f.items() if not np.isnan(v)}
    return out


def _heat(
    clip: hdf5.Clip, first_point: list[float], scale: float
) -> dict[str, float]:
    pt = (float(first_point[0]), float(first_point[1]), int(first_point[2]))
    match = hdf5.match_track(clip.tracks, pt)
    if match is None or len(match.regions) < crops.MIN_CLEAN_FRAMES:
        return {}
    in_range = match.regions[
        (match.regions[:, 4] >= 0) & (match.regions[:, 4] < len(clip.thermals))
    ]
    regions = crops.usable_regions(
        match.regions, len(clip.thermals), clip.ffc_frames
    )
    if not len(regions):
        return {}
    feats = heat.track_heat_features(
        clip.thermals, regions, clip.ffc_frames, scale
    )
    if len(in_range):
        feats["hdf_ffc_frac"] = float(
            np.isin(in_range[:, 4], clip.ffc_frames).mean()
        )
    return feats
