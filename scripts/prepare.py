"""Cuts model inputs and computes physics features for every track.

Writes, next to the track table:
  crops.npy      uint8 (n, 32, 48, 48) inference crops, zeros if unmatched
  matched.npy    bool (n,) whether the track was found in its HDF5 file
  physics.parquet  `PHYSICS_COLUMNS` plus `t` (clip start, UTC seconds)
  tubes.npy, tube_len.npy, tube_rows.npy  training tubes for the pool rows

Usage:
  python scripts/prepare.py --data data --run runs/b --pool official-train
"""

import argparse
import multiprocessing
import pathlib

import numpy as np
import pandas as pd

from tvac.data import crops
from tvac.data import hdf5
from tvac.data import metadata
from tvac.data import thermal
from tvac.features import physics
from tvac.models import augment

N_CROP_FRAMES, CROP_SIDE = 32, 48


def training_pool(tracks: pd.DataFrame, pool: str) -> np.ndarray:
    """Rows a model may train or validate on.

    Args:
        tracks: Track table with `test`, `official` and `label`.
        pool: "official-train" (model B) or "both-train" (model v2: train in
            both splits, plus official-train wallaby, whose sites are all in
            our test half and excluded from its evaluation).

    Returns:
        Row indices.
    """
    official_train = tracks["official"] == "train"
    if pool == "official-train":
        keep = official_train
    elif pool == "both-train":
        keep = (~tracks["test"] & official_train) | (
            (tracks["label"] == "wallaby") & official_train
        )
    else:
        raise ValueError(f"unknown pool {pool}")
    return np.where(keep.to_numpy())[0]


def _clip(job: tuple) -> list[tuple]:
    data, clip_id, rows, pool_rows = job
    out = []
    md = metadata.load_clip_metadata(
        data / "full" / "individual-metadata", clip_id
    )
    hdf_path = data / "hdf" / f"{clip_id}.hdf5"
    try:
        feats = physics.clip_physics(
            md, hdf_path, data / "full" / "videos", [k for _, k in rows]
        )
    except Exception:
        feats = {}
    try:
        clip = hdf5.read_clip(hdf_path)
    except OSError:
        return [(i, None, None, feats.get(k, {}), np.nan) for i, k in rows]
    scale = thermal.kelvin_scale(clip.thermals[0])
    start = pd.Timestamp(clip.start_time).tz_convert("UTC").value / 1e9
    for i, k in rows:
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
                if i in pool_rows:
                    n = min(augment.TUBE_FRAMES, len(usable))
                    tube = crops.track_crops(
                        clip.thermals, usable, scale, n, augment.TUBE_SIDE
                    )
        out.append((i, crop, tube, feats.get(k, {}), start))
    return out


def main() -> None:
    """Prepares inputs for one run directory."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--pool", choices=["official-train", "both-train"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="first N clips only (smoke)")
    args = ap.parse_args()

    tracks = pd.read_parquet(args.run / "tracks.parquet")
    clip_ids = tracks["clip"].unique()
    if args.limit:
        tracks = tracks[tracks["clip"].isin(clip_ids[: args.limit])]
        tracks = tracks.reset_index(drop=True)
        tracks.to_parquet(args.run / "tracks.parquet")
    pool = training_pool(tracks, args.pool)
    tube_index = {r: j for j, r in enumerate(pool)}
    n = len(tracks)
    crop_mm = np.lib.format.open_memmap(
        args.run / "crops.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n, N_CROP_FRAMES, CROP_SIDE, CROP_SIDE),
    )
    tube_mm = np.lib.format.open_memmap(
        args.run / "tubes.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(
            len(pool),
            augment.TUBE_FRAMES,
            augment.TUBE_SIDE,
            augment.TUBE_SIDE,
        ),
    )
    tube_len = np.zeros(len(pool), np.int16)
    matched = np.zeros(n, bool)
    feats: list[dict] = [{}] * n
    starts = np.full(n, np.nan)
    jobs = [
        (
            args.data,
            int(c),
            list(zip(g.index, g["track"].astype(int), strict=True)),
            set(g.index) & tube_index.keys(),
        )
        for c, g in tracks.groupby("clip")
    ]
    with multiprocessing.Pool(args.workers) as p:
        for done, result in enumerate(p.imap_unordered(_clip, jobs, 16)):
            for i, crop, tube, f, start in result:
                feats[i], starts[i] = f, start
                if crop is not None:
                    crop_mm[i], matched[i] = crop, True
                if tube is not None:
                    j = tube_index[i]
                    tube_mm[j, : len(tube)], tube_len[j] = tube, len(tube)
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
    n_tubes = int((tube_len > 0).sum())
    print(f"matched {matched.mean():.2%} of {n}; tubes {n_tubes}")


if __name__ == "__main__":
    main()
