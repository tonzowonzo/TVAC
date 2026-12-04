"""Combines multiple runs' probabilities by log-prob averaging (geometric mean).

Writes a run directory containing the averaged `<checkpoint>_val_probs.npz` and
`<checkpoint>_test_probs.npz` plus symlinks to the shared table/feature files
(`tracks.parquet`, `physics.parquet`, `tube_rows.npy`, `matched.npy`, and
`crop_rows.json` if present), so `evaluate.py` and `compare.py` score the
ensemble directly.

Usage:
  python scripts/ensemble.py --runs runs/v7_s0 runs/v7_s1 runs/v7_s2 \
      --checkpoint ft2 --out runs/v7_ens
"""

import argparse
import pathlib
from collections.abc import Sequence

import numpy as np

from tvac.fusion import fuse
from tvac.fusion import pooling

SHARED_FILES = (
    "tracks.parquet",
    "physics.parquet",
    "crops.npy",
    "tube_rows.npy",
    "matched.npy",
    "crop_rows.json",
)

CONSISTENT_META_KEYS = (
    "labels",
    "inputs",
    "pool",
    "multilayer",
    "backbone",
    "size",
    "physics_token",
    "physics_columns",
)


def average_probs(probs: Sequence[np.ndarray]) -> np.ndarray:
    """Geometric mean of probability arrays `(n, classes)`, renormalised."""
    if not probs:
        raise ValueError("need at least one probability array")
    shape = probs[0].shape
    for p in probs[1:]:
        if p.shape != shape:
            raise ValueError(f"probability shapes differ: {shape} vs {p.shape}")
    if shape[0] == 0:
        return np.zeros(shape, np.float32)
    logp = sum(np.log(p.astype(np.float64) + fuse.EPS) for p in probs) / len(
        probs
    )
    return np.exp(pooling.log_softmax(logp)).astype(np.float32)


def _merge_npz(
    paths: Sequence[pathlib.Path], out: pathlib.Path, *, require_val_rows: bool
) -> int:
    records = []
    for path in paths:
        with np.load(path) as z:
            records.append(dict(z))
    rows = records[0]["rows"]
    for path, rec in zip(paths[1:], records[1:], strict=True):
        if not np.array_equal(rec["rows"], rows):
            raise ValueError(f"{path} has different track rows than {paths[0]}")
        if require_val_rows and not np.array_equal(
            rec["val_rows"], records[0]["val_rows"]
        ):
            raise ValueError(f"{path} has different val_rows than {paths[0]}")
        for key in CONSISTENT_META_KEYS:
            if (key in records[0]) != (key in rec) or (
                key in rec and not np.array_equal(rec[key], records[0][key])
            ):
                raise ValueError(
                    f"{path} has different {key!r} metadata than {paths[0]}"
                )
    merged = dict(records[0])
    merged["P"] = average_probs([r["P"] for r in records])
    merged["ensemble_members"] = np.array(
        [str(p.parent.resolve()) for p in paths], dtype=str
    )
    np.savez(out, **merged)
    return len(rows)


def main(argv: list[str] | None = None) -> None:
    """Writes an ensemble run directory ready for `evaluate.py`."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    if len(args.runs) < 2:
        ap.error("--runs needs at least two run directories")
    args.out.mkdir(parents=True, exist_ok=True)
    first = args.runs[0].resolve()
    for name in SHARED_FILES:
        src = first / name
        dst = args.out / name
        if dst.is_symlink() and not dst.exists():
            dst.unlink()
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
    n_val = _merge_npz(
        [r / f"{args.checkpoint}_val_probs.npz" for r in args.runs],
        args.out / f"{args.checkpoint}_val_probs.npz",
        require_val_rows=True,
    )
    n_test = _merge_npz(
        [r / f"{args.checkpoint}_test_probs.npz" for r in args.runs],
        args.out / f"{args.checkpoint}_test_probs.npz",
        require_val_rows=False,
    )
    print(
        f"ensembled {len(args.runs)} runs -> {args.out} "
        f"({n_val} val, {n_test} test tracks)"
    )


if __name__ == "__main__":
    main()
