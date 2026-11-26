"""Compares two runs' calls on the tracks both scored, with paired intervals.

Reads two `<checkpoint>_preds.parquet` files from `evaluate.py` and, for
each split in both, prints each run's mean recall and macro F1 on the
labelled tracks both scored, and the second minus the first with a 95%
interval. The interval resamples camera units (`tvac.evaluation.cameras`),
the same resamples for both runs, so it is the interval of the difference,
not of either score. Location 0's clip-id batches make it up to 15% too
narrow (docs/results.md, "Intervals on the Cacophony split").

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

KEYS = ["row", "clip"]


def compare(
    a: pd.DataFrame,
    b: pd.DataFrame,
    split: str,
    resamples: int = 300,
    seed: int = 1,
) -> dict:
    """Scores of two runs on one split and the paired difference.

    Tracks are matched by track-table row and clip; only labelled tracks
    both runs scored are compared.

    Args:
        a: One run's `evaluate.py` predictions.
        b: The other's.
        split: Split name both hold.
        resamples: Camera-unit resamples for the interval.
        seed: Their random seed.

    Returns:
        Mean recall and macro F1 of each (percent), `b − a` for both with
        its 95% interval (NaN with fewer than two camera units), the
        tracks and camera units compared, and the labelled tracks only one
        run scored (`only_a`, `only_b`).

    Raises:
        ValueError: If a run lacks the split, the runs share no labelled
            track of it, or a shared track has another label or camera
            unit in the other run.
    """
    a = a[(a["split"] == split) & (a["label"] >= 0)]
    b = b[(b["split"] == split) & (b["label"] >= 0)]
    if a.empty or b.empty:
        raise ValueError(f"{split} has no labelled tracks in both files")
    both = a.merge(b, on=KEYS, suffixes=("_a", "_b")).sort_values(KEYS)
    if both.empty:
        raise ValueError(f"the runs share no labelled track of {split}")
    for column in ("label", "unit"):
        if not (both[f"{column}_a"] == both[f"{column}_b"]).all():
            raise ValueError(f"the runs differ in {column} on {split}")
    labels = both["label_a"].to_numpy()
    yt, pa, cls, _ = protocol.scored_calls(
        labels, both["pred_a"].to_numpy(), split
    )
    _, pb, _, _ = protocol.scored_calls(
        labels, both["pred_b"].to_numpy(), split
    )
    units = both["unit_a"].to_numpy()

    def recall(pred: np.ndarray, i: np.ndarray | slice = slice(None)) -> float:
        return 100 * metrics.mean_recall(yt[i], pred[i], classes=cls)

    def f1(pred: np.ndarray, i: np.ndarray | slice = slice(None)) -> float:
        ys, ps = protocol.without_insect_tracks(yt[i], pred[i], split)
        return 100 * metrics.macro_scores(ys, ps, classes=cls)[2]

    n_units = len(np.unique(units))
    draws = (
        metrics.site_bootstrap(units, resamples, seed) if n_units > 1 else []
    )
    out = {
        "tracks": len(both),
        "units": n_units,
        "only_a": len(a) - len(both),
        "only_b": len(b) - len(both),
    }
    for name, stat in (("recall", recall), ("f1", f1)):
        out[name] = (stat(pa), stat(pb))
        bounds = (
            metrics.paired_delta(
                lambda i, stat=stat: stat(pb, i),
                lambda i, stat=stat: stat(pa, i),
                draws,
            )
            if draws
            else (float("nan"), float("nan"))
        )
        out[f"{name}_delta"] = (stat(pb) - stat(pa), *bounds)
    return out


def _signed(value: float) -> str:
    return f"{round(value, 1) + 0.0:+.1f}"


def main() -> None:
    """Prints the comparison for every split both runs scored."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a", type=pathlib.Path)
    ap.add_argument("b", type=pathlib.Path)
    ap.add_argument(
        "--split", help="only this split (default: every shared one)"
    )
    ap.add_argument(
        "--resamples",
        type=int,
        default=300,
        help="camera-unit resamples (300 as in evaluate.py; more steadies "
        "the interval's ends)",
    )
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.resamples < 1:
        ap.error("--resamples must be 1 or more")
    a, b = pd.read_parquet(args.a), pd.read_parquet(args.b)
    for name, table in ((args.a, a), (args.b, b)):
        if "unit" not in table:
            ap.error(f"{name} has no camera units; re-run evaluate.py")
    in_b = set(b["split"])
    shared = [s for s in pd.unique(a["split"]) if s in in_b]
    if args.split:
        if args.split not in shared:
            ap.error(f"{args.split} is not in both files ({', '.join(shared)})")
        shared = [args.split]
    if not shared:
        ap.error("the files share no split")
    dev_tuned = any(
        "tuned_on" in t and (t["tuned_on"] == "dev").any() for t in (a, b)
    )
    for split in shared:
        try:
            r = compare(a, b, split, args.resamples, args.seed)
        except ValueError as e:
            ap.error(str(e))
        notes = []
        if r["only_a"] or r["only_b"]:
            notes.append(
                f"{r['only_a']} and {r['only_b']} more tracks scored by only "
                "the first and only the second"
            )
        if (
            dev_tuned
            and protocol.on_cacophony(split)
            and (split != "cacophony-heldout")
        ):
            notes.append("includes dev-tuned tracks; report cacophony-heldout")
        print(
            f"{split}: {r['tracks']} tracks at {r['units']} camera units"
            + "".join(f" ({n})" for n in notes)
        )
        for name, label in (("recall", "mean recall"), ("f1", "macro F1")):
            d, lo, hi = r[f"{name}_delta"]
            print(
                f"  {label}: {r[name][0]:.1f} -> {r[name][1]:.1f}, "
                f"{_signed(d)} [{_signed(lo)}, {_signed(hi)}]"
            )


if __name__ == "__main__":
    main()
