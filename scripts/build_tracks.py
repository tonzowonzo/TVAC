"""Builds the labelled track table with both splits.

With `--hdf5-labels`, also adds `label_hdf5`: Cacophony's own label from the
raw HDF5 human tags, which keep the hierarchical tags ("bird/kiwi") that the
LILA metadata collapses ("bird"). None where the HDF5 file is missing or
unreadable, no HDF5 track matches, or the tags are not a single class.

Usage:
  python scripts/build_tracks.py --data data --out runs/tracks.parquet
  python scripts/build_tracks.py --data data --out runs/tracks.parquet \
      --hdf5-labels
"""

import argparse
import multiprocessing
import pathlib

import pandas as pd

from tvac.data import hdf5
from tvac.data import metadata
from tvac.data import splits

OFFICIAL = "splits_official/new-zealand-wildlife-thermal-imaging-splits.json"
METADATA = "full/individual-metadata"


def _clip_labels(
    job: tuple[pathlib.Path, int, list[int]],
) -> tuple[int, list[str | None]]:
    data, clip_id, track_ids = job
    meta = metadata.load_clip_metadata(data / METADATA, clip_id)
    points = [meta["tracks"][k]["points"][0] for k in track_ids]
    try:
        clip = hdf5.read_clip(data / "hdf" / f"{clip_id}.hdf5", frames=False)
    except OSError:
        return clip_id, [None] * len(track_ids)
    return clip_id, hdf5.tag_labels(clip, points)


def hdf5_labels(
    tracks: pd.DataFrame, data: pathlib.Path, workers: int
) -> pd.Series:
    """`label_hdf5` for every row of the track table."""
    groups = tracks.groupby("clip")
    jobs = [(data, int(c), g["track"].astype(int).tolist()) for c, g in groups]
    out = pd.Series(None, index=tracks.index, dtype=object)
    with multiprocessing.Pool(workers) as p:
        for clip_id, labels in p.imap_unordered(_clip_labels, jobs, 32):
            out.loc[groups.indices[clip_id]] = labels
    return out


def main() -> None:
    """Writes the track table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--hdf5-labels", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    tracks = metadata.track_table(args.data / METADATA)
    tracks = splits.assign_splits(
        tracks, splits.official_split(args.data / OFFICIAL)
    )
    if args.hdf5_labels:
        tracks["label_hdf5"] = hdf5_labels(tracks, args.data, args.workers)
        known = tracks["label_hdf5"].notna()
        moved = known & (tracks["label_hdf5"] != tracks["label"])
        print(
            f"label_hdf5: {int(known.sum())} of {len(tracks)} tracks; "
            f"{int(moved.sum())} differ from the metadata label"
        )
        print(
            tracks[moved]
            .groupby(["label", "label_hdf5"])
            .size()
            .sort_values(ascending=False)
            .head(8)
            .to_string()
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tracks.to_parquet(args.out)
    print(
        f"{len(tracks)} tracks; our test {int(tracks['test'].sum())}; "
        f"official test {int((tracks['official'] == 'test').sum())}"
    )


if __name__ == "__main__":
    main()
