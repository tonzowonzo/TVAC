"""Pack unlabeled `.cptv` + `.txt` tracks into leak-free v9 SSL `.npz` shards.

Usage:
  uv run python scripts/pack_ssl_shards.py
      --data-dir data/cptv_sample
      --out-dir runs/ssl_shards_smoke
      --exclude-splits data/splits_official/...splits.json
      --shard-size 2048
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from tvac.data import devsplit
from tvac.data import splits
from tvac.data import ssl_shards


def main() -> None:
    """CLI entry point for packing leak-free SSL thermal tube shards."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=pathlib.Path,
        required=True,
        help="Root directory scanned recursively for .cptv + .txt pairs.",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        required=True,
        help="Output directory for shard_*.npz and manifest.json.",
    )
    ap.add_argument("--n-frames", type=int, default=32)
    ap.add_argument("--shard-size", type=int, default=2048)
    ap.add_argument("--max-tracks", type=int, default=None)
    ap.add_argument(
        "--exclude-splits",
        type=pathlib.Path,
        nargs="*",
        default=[],
        help="JSON/CSV/TXT split files whose clip IDs must be excluded.",
    )
    ap.add_argument(
        "--exclude-tracks",
        type=pathlib.Path,
        nargs="*",
        default=[],
        help="JSON/CSV/TXT files (e.g. test-tracks.json) whose track IDs "
        "exclude their parent clips.",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes for clip decoding (default 1).",
    )
    ap.add_argument(
        "--exclude-fingerprints",
        type=pathlib.Path,
        default=None,
        help="Optional .npy file of (M, 768) unit-normalized excluded "
        "background fingerprints.",
    )
    ap.add_argument(
        "--corr-threshold",
        type=float,
        default=devsplit.LINK_CORR,
        help="Background fingerprint correlation threshold (default 0.93).",
    )
    ap.add_argument(
        "--drop-false-positives",
        action="store_true",
        help="Skip tracks explicitly tagged false-positive.",
    )
    ap.add_argument(
        "--no-compress",
        action="store_true",
        help="Write uncompressed .npz shards (faster I/O, ~4x more disk).",
    )
    args = ap.parse_args()

    excluded_ids = set(splits.official_test_dev_clips())
    if args.exclude_splits:
        excluded_ids |= ssl_shards.load_excluded_clip_ids(args.exclude_splits)

    excluded_track_ids = (
        ssl_shards.load_excluded_track_ids(args.exclude_tracks)
        if args.exclude_tracks
        else set()
    )

    excluded_fps = (
        np.load(args.exclude_fingerprints).astype(np.float32)
        if args.exclude_fingerprints is not None
        else None
    )

    manifest = ssl_shards.pack_cptv_dir_to_shards(
        args.data_dir,
        args.out_dir,
        n_frames=args.n_frames,
        shard_size=args.shard_size,
        max_tracks=args.max_tracks,
        excluded_clip_ids=excluded_ids,
        excluded_track_ids=excluded_track_ids,
        excluded_fingerprints=excluded_fps,
        corr_threshold=args.corr_threshold,
        drop_false_positives=args.drop_false_positives,
        compressed=not args.no_compress,
        workers=args.workers,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
