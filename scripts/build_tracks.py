"""Builds the labelled track table with both splits.

Usage: python scripts/build_tracks.py --data data --out runs/tracks.parquet
"""

import argparse
import pathlib

from tvac.data import metadata
from tvac.data import splits

OFFICIAL = "splits_official/new-zealand-wildlife-thermal-imaging-splits.json"


def main() -> None:
    """Writes the track table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    tracks = metadata.track_table(args.data / "full" / "individual-metadata")
    tracks = splits.assign_splits(
        tracks, splits.official_split(args.data / OFFICIAL)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tracks.to_parquet(args.out)
    print(
        f"{len(tracks)} tracks; our test {int(tracks['test'].sum())}; "
        f"official test {int((tracks['official'] == 'test').sum())}"
    )


if __name__ == "__main__":
    main()
