"""Builds the labelled track table with both splits.

With `--hdf5-labels`, also adds `label_hdf5`: Cacophony's own label from the
raw HDF5 human tags, which keep the hierarchical tags ("bird/kiwi") that the
LILA metadata collapses ("bird"). None where the HDF5 file is missing or
unreadable (listed, and the run fails above `--max-error-frac`), no HDF5
track matches, or the tags are not a single class.

Usage:
  python scripts/build_tracks.py --data data --out runs/tracks.parquet
  python scripts/build_tracks.py --data data --out runs/tracks.parquet \
      --hdf5-labels
"""

import argparse
import pathlib

from tvac.data import metadata
from tvac.data import splits

OFFICIAL = "splits_official/new-zealand-wildlife-thermal-imaging-splits.json"
METADATA = "full/individual-metadata"


def main() -> None:
    """Writes the track table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--hdf5-labels", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--max-error-frac",
        type=float,
        default=0.01,
        help="fail if more than this fraction of clips cannot be read",
    )
    args = ap.parse_args()
    tracks = metadata.track_table(args.data / METADATA)
    tracks = splits.assign_splits(
        tracks, splits.official_split(args.data / OFFICIAL)
    )
    if args.hdf5_labels:
        tracks["label_hdf5"], errors = metadata.hdf5_labels(
            tracks, args.data / METADATA, args.data / "hdf", args.workers
        )
        n_clips = tracks["clip"].nunique()
        print(f"label_hdf5: {len(errors)} of {n_clips} clips unreadable")
        for clip_id, error in sorted(errors.items())[:10]:
            print(f"  {clip_id}: {error}")
        if len(errors) > args.max_error_frac * n_clips:
            raise SystemExit(f"{len(errors)} of {n_clips} clips failed")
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
