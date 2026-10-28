"""Builds the labelled track table with both splits.

With `--hdf5-labels`, also adds `label_hdf5`: Cacophony's own label from the
raw HDF5 human tags, which keep the hierarchical tags ("bird/kiwi") that the
LILA metadata collapses ("bird"). None where the HDF5 file is missing or
unreadable (listed, and the run fails above `--max-error-frac`), no HDF5
track matches, or the tags are not a single class. `--tag-file` reads the
same column from a file instead, such as the shipped `labels/hdf5_tags.csv.gz`,
so no HDF5 files are needed; `--write-tag-file` writes one.

Usage:
  python scripts/build_tracks.py --data data --out runs/tracks.parquet
  python scripts/build_tracks.py --data data --out runs/tracks.parquet \
      --hdf5-labels
  python scripts/build_tracks.py --data data --out runs/tracks.parquet \
      --tag-file labels/hdf5_tags.csv.gz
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
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--hdf5-labels", action="store_true")
    source.add_argument("--tag-file", type=pathlib.Path)
    ap.add_argument(
        "--write-tag-file",
        type=pathlib.Path,
        help="with --hdf5-labels, also write label_hdf5 to this file",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--max-error-frac",
        type=float,
        default=0.01,
        help="fail if more than this fraction of clips cannot be read",
    )
    args = ap.parse_args()
    if args.write_tag_file and not args.hdf5_labels:
        ap.error("--write-tag-file needs --hdf5-labels")
    if args.tag_file and not args.tag_file.is_file():
        ap.error(f"no tag file at {args.tag_file}")
    tracks = metadata.track_table(args.data / METADATA)
    tracks = splits.assign_splits(
        tracks, splits.official_split(args.data / OFFICIAL)
    )
    if args.hdf5_labels:
        tags, errors = metadata.hdf5_tags(
            tracks, args.data / METADATA, args.data / "hdf", args.workers
        )
        tracks["label_hdf5"] = metadata.labels_from_tags(tags)
        n_clips = tracks["clip"].nunique()
        print(f"label_hdf5: {len(errors)} of {n_clips} clips unreadable")
        for clip_id, error in sorted(errors.items())[:10]:
            print(f"  {clip_id}: {error}")
        if len(errors) > args.max_error_frac * n_clips:
            raise SystemExit(f"{len(errors)} of {n_clips} clips failed")
        if args.write_tag_file:
            if errors:
                raise SystemExit(
                    f"not writing {args.write_tag_file}: {len(errors)} "
                    "unreadable clips would be listed without tags"
                )
            metadata.write_tag_file(
                tracks.assign(hdf5_tags=tags), args.write_tag_file
            )
    elif args.tag_file:
        tracks["label_hdf5"] = metadata.read_tag_file(args.tag_file, tracks)
    if "label_hdf5" in tracks:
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
