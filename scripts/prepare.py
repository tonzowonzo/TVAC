"""Cuts model inputs and computes physics features for every track.

Writes, next to the track table:
  crops.npy      uint8 (n, 32, 48, 48) inference crops, zeros if unmatched
  matched.npy    bool (n,) whether the track was found in its HDF5 file
  physics.parquet  `PHYSICS_COLUMNS` plus `t` (clip start, UTC seconds)
  tubes.npy, tube_len.npy, tube_rows.npy  training tubes for the pool rows
  prepare_errors.tsv  clips that failed, with the error

Outputs are rewritten from scratch on every run; there is no resume.

Usage:
  python scripts/prepare.py --data data --run runs/b --pool official-train
"""

import argparse
import dataclasses
import multiprocessing
import pathlib

import numpy as np
import pandas as pd

from tvac.data import crops
from tvac.data import hdf5
from tvac.data import metadata
from tvac.data import splits
from tvac.data import thermal
from tvac.features import physics
from tvac.models import augment

N_CROP_FRAMES, CROP_SIDE = 32, 48


@dataclasses.dataclass(frozen=True)
class Job:
    """One clip's work: (table row, metadata track index) pairs."""

    data: pathlib.Path
    clip_id: int
    rows: list[tuple[int, int]]
    pool_rows: frozenset[int]


@dataclasses.dataclass(frozen=True)
class Result:
    """Outputs for one track; crop/tube are None when it is unmatched."""

    row: int
    crop: np.ndarray | None
    tube: np.ndarray | None
    features: dict[str, float]
    start: float


def _inputs(job: Job) -> tuple[list[Result], str | None]:
    """Crops, tubes and features for one clip, plus an error if one hit."""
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
    try:
        feats = physics.track_physics(
            md,
            clip,
            job.data / "full" / "videos",
            [k for _, k in job.rows],
            notes,
        )
    except Exception as e:  # noqa: BLE001 - keep crops when videos fail
        feats = {}
        errors.append(f"physics: {type(e).__name__}: {e}")
    error = "; ".join(errors + notes)[:300] or None
    if clip is None:
        return [
            Result(i, None, None, feats.get(k, {}), np.nan) for i, k in job.rows
        ], error
    scale = thermal.kelvin_scale(clip.thermals[0])
    start = pd.Timestamp(clip.start_time).tz_convert("UTC").value / 1e9
    out = []
    for i, k in job.rows:
        match = hdf5.match_track(clip.tracks, md["tracks"][k]["points"][0])
        crop = tube = None
        if match is not None and len(match.regions) >= crops.MIN_CLEAN_FRAMES:
            usable = crops.usable_regions(
                match.regions, len(clip.thermals), clip.ffc_frames
            )
            if len(usable):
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
        "--max-error-frac",
        type=float,
        default=0.01,
        help="exit non-zero if more clips than this fraction fail",
    )
    args = ap.parse_args()
    for sub in ("full/individual-metadata", "full/videos", "hdf"):
        if not (args.data / sub).is_dir():
            ap.error(f"{args.data / sub} not found; check --data")

    tracks = pd.read_parquet(args.run / "tracks.parquet")
    pool = splits.training_pool(tracks, args.pool)
    tube_index = {int(r): j for j, r in enumerate(pool)}
    n = len(tracks)
    crop_mm = np.lib.format.open_memmap(
        args.run / "crops.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n, N_CROP_FRAMES, CROP_SIDE, CROP_SIDE),
    )
    tube_shape = (augment.TUBE_FRAMES, augment.TUBE_SIDE, augment.TUBE_SIDE)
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
