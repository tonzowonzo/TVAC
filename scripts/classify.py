"""Classify tracks in one or more raw Cacophony HDF5 clips.

Usage:
  uv run python scripts/classify.py --checkpoint runs/v7_s0/ft2.pt clip.hdf5
"""

import sys

from tvac import cli


def main() -> None:
    """Delegates to `tvac classify`."""
    cli.main(["classify", *sys.argv[1:]])


if __name__ == "__main__":
    main()
