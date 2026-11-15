"""Compares two runs' calls on the tracks both scored, with paired intervals.

Reads two `<checkpoint>_preds.parquet` files from `evaluate.py` and, for
each split in both, prints each run's mean recall and macro F1 and the
second minus the first with a 95% interval. The interval resamples camera
units (`tvac.evaluation.cameras`) 300 times, the same resamples for both
runs, so it is the interval of the difference, not of either score.

Usage:
  python scripts/compare.py runs/v6/ft2_preds.parquet runs/x/ft2_preds.parquet
  python scripts/compare.py a.parquet b.parquet --split cacophony-heldout
"""

import argparse
import pathlib

import numpy as np
import pandas as pd

from tvac.evaluation import metrics
from tvac.evaluation import protocol


def compare(a: pd.DataFrame, b: pd.DataFrame, split: str) -> dict:
    """Scores of two runs on one split and the paired difference.

    Args:
        a: One run's `evaluate.py` predictions.
        b: The other's.
        split: Split name both hold.

    Returns:
        Mean recall and macro F1 of each (percent), `b − a` for both with
        its 95% interval, and the tracks and camera units compared.

    Raises:
        ValueError: If a run lacks the split, or the runs did not score
            the same tracks of it under the same labels and camera units.
    """
    a = a[a["split"] == split].sort_values("row")
    b = b[b["split"] == split].sort_values("row")
    if a.empty or b.empty:
        raise ValueError(f"{split} is not in both files")
    for column in ("row", "label", "unit"):
        if not np.array_equal(a[column].to_numpy(), b[column].to_numpy()):
            raise ValueError(f"the runs differ in {column} on {split}")
    labels = a["label"].to_numpy()
    yt, pa, cls, keep = protocol.scored_calls(
        labels, a["pred"].to_numpy(), split
    )
    _, pb, _, _ = protocol.scored_calls(labels, b["pred"].to_numpy(), split)
    units = a["unit"].to_numpy()[keep]
    resamples = metrics.site_bootstrap(units)

    def recall(pred: np.ndarray, i: np.ndarray | slice = slice(None)) -> float:
        return 100 * metrics.mean_recall(yt[i], pred[i], classes=cls)

    def f1(pred: np.ndarray, i: np.ndarray | slice = slice(None)) -> float:
        ys, ps = protocol.without_insect_tracks(yt[i], pred[i], split)
        return 100 * metrics.macro_scores(ys, ps, classes=cls)[2]

    out = {"tracks": int(keep.sum()), "units": len(np.unique(units))}
    for name, stat in (("recall", recall), ("f1", f1)):
        out[name] = (stat(pa), stat(pb))
        out[f"{name}_delta"] = (
            stat(pb) - stat(pa),
            *metrics.paired_delta(
                lambda i, stat=stat: stat(pb, i),
                lambda i, stat=stat: stat(pa, i),
                resamples,
            ),
        )
    return out


def main() -> None:
    """Prints the comparison for every split both runs scored."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a", type=pathlib.Path)
    ap.add_argument("b", type=pathlib.Path)
    ap.add_argument(
        "--split", help="only this split (default: every shared one)"
    )
    args = ap.parse_args()
    a, b = pd.read_parquet(args.a), pd.read_parquet(args.b)
    for name, table in ((args.a, a), (args.b, b)):
        if "unit" not in table:
            ap.error(f"{name} has no camera units; re-run evaluate.py")
    shared = [s for s in pd.unique(a["split"]) if s in set(b["split"])]
    if args.split:
        if args.split not in shared:
            ap.error(f"{args.split} is not in both files ({', '.join(shared)})")
        shared = [args.split]
    if not shared:
        ap.error("the files share no split")
    for split in shared:
        try:
            r = compare(a, b, split)
        except ValueError as e:
            ap.error(str(e))
        print(f"{split}: {r['tracks']} tracks at {r['units']} camera units")
        for name, label in (("recall", "mean recall"), ("f1", "macro F1")):
            d, lo, hi = r[f"{name}_delta"]
            print(
                f"  {label}: {r[name][0]:.1f} -> {r[name][1]:.1f}, "
                f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"
            )


if __name__ == "__main__":
    main()
