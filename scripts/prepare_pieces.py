"""Model inputs for repaired track pieces labelled by a ledger.

Like `prepare.py`, but the units are the ledger's repaired pieces and the
labels its `new_label` (excluded pieces are dropped). Pieces are rebuilt
with the same repair code and checked against the ledger's frame range and
box count. Only official train and test clips are kept and pieces under
`--min-frames` are dropped, so scores on this table are not comparable
with a track run's. Scores against the original labels were produced by
loading the piece-trained checkpoint and predicting the track run's crops
with the research comparison script; `predict.py` and `evaluate.py` do not
cross run directories.

Writes into the run directory:
  tracks.parquet   one row per piece: clip, track (= piece index), label,
                   orig_label, rule, site, test, official, frame range,
                   n_frames
  crops.npy, matched.npy, tubes.npy, tube_len.npy, tube_rows.npy
  physics.parquet  only `t` (clip start); use `evaluate.py --no-physics`
  prepare_errors.tsv

Usage:
  python scripts/prepare_pieces.py --data data \
      --ledger runs/labels/v2/ledger.parquet --run runs/b_v2 \
      --pool official-train
"""

import argparse
import dataclasses
import multiprocessing
import pathlib

import numpy as np
import pandas as pd

from tvac.data import crops
from tvac.data import hdf5
from tvac.data import splits
from tvac.data import thermal
from tvac.labels import repair
from tvac.labels import transfer
from tvac.models import augment

N_CROP_FRAMES, CROP_SIDE = 32, 48
MIN_FRAMES = 9


def piece_table(ledger: pd.DataFrame, min_frames: int) -> pd.DataFrame:
    """Labelled pieces of both splits' clips, in the track-table schema."""
    keep = (
        ledger["rule"].notna()
        & (ledger["new_label"] != "excluded")
        & (ledger["n_frames"] >= min_frames)
        & ledger["official_split"].isin(["train", "test"])
    )
    pieces = ledger[keep]
    return (
        pd.DataFrame(
            dict(
                clip=pieces["clip"].astype(int),
                track=pieces["piece"].astype(int),
                label=pieces["new_label"],
                orig_label=pieces["orig_label"],
                rule=pieces["rule"],
                site=pieces["site"].astype(int),
                test=pieces["our_split"] == "test",
                official=pieces["official_split"],
                start_frame=pieces["start_frame"].astype(int),
                end_frame=pieces["end_frame"].astype(int),
                n_frames=pieces["n_frames"].astype(int),
            )
        )
        .sort_values(["clip", "track"])
        .reset_index(drop=True)
    )


@dataclasses.dataclass(frozen=True)
class Job:
    """One clip: (table row, piece, start, end, boxes) and the pool rows."""

    data: pathlib.Path
    clip_id: int
    rows: list[tuple[int, int, int, int, int]]
    pool_rows: frozenset[int]


def _inputs(job: Job) -> tuple[int, list[tuple], str | None]:
    clip = hdf5.read_clip(job.data / "hdf" / f"{job.clip_id}.hdf5")
    scale = thermal.kelvin_scale(clip.thermals[0])
    start = pd.Timestamp(clip.start_time).tz_convert("UTC").value / 1e9
    old = transfer.labelled_tracks(clip)
    pieces = repair.repair_clip([o.regions for o in old], clip.thermals, scale)
    out, errors = [], []
    for row, k, first, last, n_boxes in job.rows:
        if k >= len(pieces):
            errors.append(f"piece {k} missing")
            continue
        regions = pieces[k].regions
        rebuilt = (int(regions[0, 4]), int(regions[-1, 4]), len(regions))
        if rebuilt != (first, last, n_boxes):
            errors.append(f"piece {k} frames or boxes differ from the ledger")
            continue
        usable = crops.usable_regions(
            regions, len(clip.thermals), clip.ffc_frames
        )
        if not len(usable):
            continue
        crop = crops.track_crops(
            clip.thermals, usable, scale, N_CROP_FRAMES, CROP_SIDE
        )
        tube = None
        if row in job.pool_rows:
            n = min(augment.TUBE_FRAMES, len(usable))
            tube = crops.track_crops(
                clip.thermals, usable, scale, n, augment.TUBE_SIDE
            )
        out.append((row, crop, tube, start))
    return job.clip_id, out, "; ".join(errors) or None


def _safe(job: Job) -> tuple[int, list[tuple], str | None]:
    try:
        return _inputs(job)
    except Exception as e:  # noqa: BLE001 - recorded, run continues
        return job.clip_id, [], f"{type(e).__name__}: {e}"[:300]


def main() -> None:
    """Writes a run directory of labelled pieces."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    ap.add_argument("--ledger", type=pathlib.Path, required=True)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument(
        "--pool", choices=["official-train", "both-train"], required=True
    )
    ap.add_argument("--min-frames", type=int, default=MIN_FRAMES)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-error-frac", type=float, default=0.01)
    args = ap.parse_args()

    table = piece_table(pd.read_parquet(args.ledger), args.min_frames)
    args.run.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.run / "tracks.parquet")
    pool = splits.training_pool(table, args.pool)
    tube_index = {int(r): j for j, r in enumerate(pool)}
    n = len(table)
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
    starts = np.full(n, np.nan)
    jobs = [
        Job(
            args.data,
            int(c),
            [
                (
                    int(i),
                    int(r.track),
                    int(r.start_frame),
                    int(r.end_frame),
                    int(r.n_frames),
                )
                for i, r in zip(g.index, g.itertuples(), strict=True)
            ],
            frozenset(set(g.index) & tube_index.keys()),
        )
        for c, g in table.groupby("clip")
    ]
    errors = []
    with multiprocessing.Pool(args.workers) as p:
        for done, (clip_id, results, error) in enumerate(
            p.imap_unordered(_safe, jobs, 16)
        ):
            if error:
                errors.append((clip_id, error))
            for row, crop, tube, start in results:
                crop_mm[row], matched[row], starts[row] = crop, True, start
                if tube is not None:
                    j = tube_index[row]
                    tube_mm[j, : len(tube)], tube_len[j] = tube, len(tube)
            if done % 10000 == 0:
                print(f"{done}/{len(jobs)} clips", flush=True)
    crop_mm.flush()
    tube_mm.flush()
    np.save(args.run / "matched.npy", matched)
    np.save(args.run / "tube_len.npy", tube_len)
    np.save(args.run / "tube_rows.npy", pool)
    pd.DataFrame({"t": starts}).to_parquet(args.run / "physics.parquet")
    pd.DataFrame(errors, columns=["clip", "error"]).to_csv(
        args.run / "prepare_errors.tsv", sep="\t", index=False
    )
    print(
        f"{n} pieces, matched {matched.mean():.2%}; pool {len(pool)}, tubes "
        f"{int((tube_len > 0).sum())}; clip errors {len(errors)}"
    )
    if len(errors) > args.max_error_frac * len(jobs):
        raise SystemExit(f"{len(errors)} of {len(jobs)} clips failed")


if __name__ == "__main__":
    main()
