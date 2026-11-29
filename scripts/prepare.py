"""Cuts model inputs and computes physics features for every track.

Writes, next to the track table:
  crops.npy      uint8 (n, 32, 48, 48) inference crops, zeros if unmatched;
                 with --inputs v3, (n, 32, 3, 48, 48) and, with --crop-rows
                 official-test, only official-test rows are written
  matched.npy    bool (n,) whether the track has an inference crop (found in
                 its HDF5 file, or with --source mp4 in its MP4s, and in
                 --crop-rows)
  crop_rows.json which tracks got inference crops (--crop-rows), the input
                 kind and the source
  physics.parquet  `PHYSICS_COLUMNS` plus `t` (clip start, UTC seconds)
  tubes.npy, tube_len.npy, tube_rows.npy  training tubes for the pool rows
  prepare_errors.tsv  clips that failed, with the error

With `--source mp4` (v3 inputs only), crops and tubes come from the LILA
MP4s (`tvac.data.mp4`) and no HDF5 file is read: the physics features that
need one are NaN, and so is `t`, since LILA's metadata has no clip times,
which turns visit smoothing off.

Outputs are rewritten from scratch on every run; there is no resume.

Usage:
  python scripts/prepare.py --data data --run runs/b --pool official-train
  python scripts/prepare.py --data data --run runs/m --pool official-train \
      --inputs v3 --crop-rows official-test --source mp4
"""

import argparse
import dataclasses
import json
import multiprocessing
import pathlib

import numpy as np
import pandas as pd

from tvac.data import crops
from tvac.data import hdf5
from tvac.data import metadata
from tvac.data import mp4
from tvac.data import splits
from tvac.data import thermal
from tvac.features import physics
from tvac.models import augment

N_CROP_FRAMES, CROP_SIDE = augment.N_FRAMES, augment.CROP


@dataclasses.dataclass(frozen=True)
class Job:
    """One clip's work: (table row, metadata track index) pairs."""

    data: pathlib.Path
    clip_id: int
    rows: list[tuple[int, int]]
    pool_rows: frozenset[int]
    crop_rows: frozenset[int] | None = None
    inputs: str = "grey"
    physics: bool = True
    source: str = "hdf5"
    min_window: int = crops.V3_MIN_WINDOW


@dataclasses.dataclass(frozen=True)
class Result:
    """Outputs for one track; crop/tube are None when it is unmatched."""

    row: int
    crop: np.ndarray | None
    tube: np.ndarray | None
    features: dict[str, float]
    start: float


def _v3(
    frames: np.ndarray,
    usable: np.ndarray,
    scale: float,
    background: np.ndarray,
    want_crop: bool,
    want_tube: bool,
    min_window: int = crops.V3_MIN_WINDOW,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The v3 inference crop and training tube of one track, as asked."""
    n = min(augment.V3.tube_frames, len(usable))
    full = crops.track_tube_v3(
        frames, usable, scale, background, n, min_window=min_window
    )
    crop = augment.eval_view(full, n, augment.V3).numpy() if want_crop else None
    return crop, full if want_tube else None


def _mp4_inputs(job: Job) -> tuple[list[Result], str | None]:
    """`_inputs` from the clip's MP4s alone."""
    md = metadata.load_clip_metadata(
        job.data / "full" / "individual-metadata", job.clip_id
    )
    video_dir = job.data / "full" / "videos"
    errors: list[str] = []
    try:
        normal, filtered = mp4.read_videos(video_dir, md)
    except Exception as e:  # noqa: BLE001 - any unreadable file is recorded
        normal = filtered = None
        if not job.physics:
            errors.append(f"mp4: {type(e).__name__}: {e}")
    feats = {}
    if job.physics:
        try:
            feats = physics.track_physics(
                md,
                None,
                video_dir,
                [k for _, k in job.rows],
                errors,
                videos=None if normal is None else (filtered, normal),
            )
        except Exception as e:  # noqa: BLE001 - keep crops when physics fails
            errors.append(f"physics: {type(e).__name__}: {e}")
    error = "; ".join(errors)[:300] or None
    if normal is None:
        return [
            Result(i, None, None, feats.get(k, {}), np.nan) for i, k in job.rows
        ], error
    skip = mp4.calibration_frames(md)
    aligned = mp4.align_gain(normal, skip)
    background = crops.clip_background(aligned, skip)
    out = []
    for i, k in job.rows:
        crop = tube = None
        regions = mp4.track_regions(md["tracks"][k]["points"], filtered)
        if len(regions) >= crops.MIN_CLEAN_FRAMES:
            usable = crops.usable_regions(regions, len(aligned), skip)
            want_crop = job.crop_rows is None or i in job.crop_rows
            if len(usable) and (want_crop or i in job.pool_rows):
                crop, tube = _v3(
                    aligned,
                    usable,
                    mp4.GREY_PER_K,
                    background,
                    want_crop,
                    i in job.pool_rows,
                    job.min_window,
                )
        out.append(Result(i, crop, tube, feats.get(k, {}), np.nan))
    return out, error


def _inputs(job: Job) -> tuple[list[Result], str | None]:
    """Crops, tubes and features for one clip, plus an error if one hit."""
    if job.source == "mp4":
        return _mp4_inputs(job)
    md = metadata.load_clip_metadata(
        job.data / "full" / "individual-metadata", job.clip_id
    )
    hdf_path = job.data / "hdf" / f"{job.clip_id}.hdf5"
    errors = []
    try:
        clip = hdf5.read_clip(hdf_path)
        if not len(clip.thermals):
            raise ValueError("no frames")
    except Exception as e:  # noqa: BLE001 - any unreadable file is recorded
        clip = None
        errors.append(f"hdf5: {type(e).__name__}: {e}")
    notes: list[str] = []
    feats = {}
    if job.physics:
        try:
            feats = physics.track_physics(
                md,
                clip,
                job.data / "full" / "videos",
                [k for _, k in job.rows],
                notes,
            )
        except Exception as e:  # noqa: BLE001 - keep crops when videos fail
            errors.append(f"physics: {type(e).__name__}: {e}")
    error = "; ".join(errors + notes)[:300] or None
    if clip is None:
        return [
            Result(i, None, None, feats.get(k, {}), np.nan) for i, k in job.rows
        ], error
    scale = thermal.kelvin_scale(clip.thermals[0])
    start = pd.Timestamp(clip.start_time).tz_convert("UTC").value / 1e9
    background = (
        crops.clip_background(clip.thermals, clip.ffc_frames)
        if job.inputs == "v3"
        else None
    )
    out = []
    for i, k in job.rows:
        match = hdf5.match_track(clip.tracks, md["tracks"][k]["points"][0])
        crop = tube = None
        if match is not None and len(match.regions) >= crops.MIN_CLEAN_FRAMES:
            usable = crops.usable_regions(
                match.regions, len(clip.thermals), clip.ffc_frames
            )
            want_crop = job.crop_rows is None or i in job.crop_rows
            if len(usable) and job.inputs == "v3":
                if want_crop or i in job.pool_rows:
                    crop, tube = _v3(
                        clip.thermals,
                        usable,
                        scale,
                        background,
                        want_crop,
                        i in job.pool_rows,
                        job.min_window,
                    )
            elif len(usable):
                crop = crops.track_crops(
                    clip.thermals, usable, scale, N_CROP_FRAMES, CROP_SIDE
                )
                if i in job.pool_rows:
                    n = min(augment.TUBE_FRAMES, len(usable))
                    tube = crops.track_crops(
                        clip.thermals, usable, scale, n, augment.TUBE_SIDE
                    )
        out.append(Result(i, crop, tube, feats.get(k, {}), start))
    return out, error


def _safe(job: Job) -> tuple[int, list[Result], str | None]:
    try:
        return (job.clip_id, *_inputs(job))
    except Exception as e:  # noqa: BLE001 - recorded, run continues
        return job.clip_id, [], f"{type(e).__name__}: {e}"[:200]


def main() -> None:
    """Prepares inputs for one run directory."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument(
        "--pool", choices=["official-train", "both-train"], required=True
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--inputs",
        choices=sorted(augment.GEOMETRIES),
        default="grey",
        help="grey: the published single-channel ΔT crops and tubes; v3: "
        "three-channel scale-adaptive ones (crops.track_tube_v3)",
    )
    ap.add_argument(
        "--crop-rows",
        choices=["all", "official-test"],
        default="all",
        help="tracks to write inference crops for; official-test keeps a v3 "
        "crops.npy sparse on disk (other rows stay zero)",
    )
    ap.add_argument(
        "--no-physics",
        action="store_true",
        help="skip the physics features (they read the MP4 videos); "
        "physics.parquet then holds only `t`",
    )
    ap.add_argument(
        "--source",
        choices=["hdf5", "mp4"],
        default="hdf5",
        help="mp4: cut v3 crops and tubes from the LILA MP4s, without HDF5",
    )
    ap.add_argument(
        "--min-window",
        type=int,
        default=crops.V3_MIN_WINDOW,
        help="minimum v3 view side in frame pixels (default 48; lower values "
        "zoom in on small/far animals)",
    )
    ap.add_argument(
        "--max-error-frac",
        type=float,
        default=0.01,
        help="exit non-zero if more clips than this fraction fail",
    )
    args = ap.parse_args()
    if args.source == "mp4" and args.inputs != "v3":
        ap.error("--source mp4 needs --inputs v3")
    if args.min_window < 16:
        ap.error("--min-window must be at least 16")
    if args.min_window != crops.V3_MIN_WINDOW and args.inputs != "v3":
        ap.error("--min-window is for --inputs v3")
    subs = ["full/individual-metadata"]
    if args.source == "mp4" or not args.no_physics:
        subs.append("full/videos")
    if args.source == "hdf5":
        subs.append("hdf")
    for sub in subs:
        if not (args.data / sub).is_dir():
            ap.error(f"{args.data / sub} not found; check --data")

    tracks = pd.read_parquet(args.run / "tracks.parquet")
    pool = splits.training_pool(tracks, args.pool)
    tube_index = {int(r): j for j, r in enumerate(pool)}
    n = len(tracks)
    v3 = args.inputs == "v3"
    channels = (3,) if v3 else ()
    crop_mm = np.lib.format.open_memmap(
        args.run / "crops.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n, N_CROP_FRAMES, *channels, CROP_SIDE, CROP_SIDE),
    )
    geometry = augment.GEOMETRIES[args.inputs]
    tube_shape = (
        geometry.tube_frames,
        *channels,
        geometry.tube_side,
        geometry.tube_side,
    )
    crop_rows = (
        None
        if args.crop_rows == "all"
        else frozenset(splits.test_rows(tracks, "official").tolist())
    )
    tube_mm = np.lib.format.open_memmap(
        args.run / "tubes.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(pool), *tube_shape),
    )
    tube_len = np.zeros(len(pool), np.int16)
    matched = np.zeros(n, bool)
    feats: list[dict] = [{}] * n
    starts = np.full(n, np.nan)
    jobs = [
        Job(
            args.data,
            int(c),
            list(zip(g.index, g["track"].astype(int), strict=True)),
            frozenset(set(g.index) & tube_index.keys()),
            None if crop_rows is None else frozenset(set(g.index) & crop_rows),
            args.inputs,
            not args.no_physics,
            args.source,
            args.min_window,
        )
        for c, g in tracks.groupby("clip")
    ]
    errors = []
    with multiprocessing.Pool(args.workers) as p:
        for done, (clip_id, results, error) in enumerate(
            p.imap_unordered(_safe, jobs, 16)
        ):
            if error:
                errors.append((clip_id, error))
            for r in results:
                feats[r.row], starts[r.row] = r.features, r.start
                if r.crop is not None:
                    crop_mm[r.row], matched[r.row] = r.crop, True
                if r.tube is not None:
                    j = tube_index[r.row]
                    tube_mm[j, : len(r.tube)], tube_len[j] = r.tube, len(r.tube)
            if done % 10000 == 0:
                print(f"{done}/{len(jobs)} clips", flush=True)
    crop_mm.flush()
    tube_mm.flush()
    np.save(args.run / "matched.npy", matched)
    (args.run / "crop_rows.json").write_text(
        json.dumps(
            {
                "crop_rows": args.crop_rows,
                "inputs": args.inputs,
                "source": args.source,
                "min_window": args.min_window,
            }
        )
    )
    np.save(args.run / "tube_len.npy", tube_len)
    np.save(args.run / "tube_rows.npy", pool)
    table = pd.DataFrame(feats, columns=list(physics.PHYSICS_COLUMNS))
    table["t"] = starts
    table.to_parquet(args.run / "physics.parquet")
    pd.DataFrame(errors, columns=["clip", "error"]).to_csv(
        args.run / "prepare_errors.tsv", sep="\t", index=False
    )
    n_tubes = int((tube_len > 0).sum())
    print(
        f"matched {matched.mean():.2%} of {n}; tubes {n_tubes}; "
        f"clip errors {len(errors)} (prepare_errors.tsv)"
    )
    if len(errors) > args.max_error_frac * len(jobs):
        raise SystemExit(
            f"{len(errors)} of {len(jobs)} clips had unreadable inputs"
        )


if __name__ == "__main__":
    main()
