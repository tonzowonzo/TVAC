"""Scores every full-frame tubelet with the animal-ness probe.

The probe only ever trains on clips in the training part of both splits.
Their own tubelets are scored out-of-fold by camera site; every other clip
is scored by a probe fitted on all of them.

Writes a parquet with one row per tubelet: clip, k (original-track index in
HDF5 order), tub, p.

Usage:
  python scripts/score_animalness.py --data data \
      --features runs/fullframe --out runs/fullframe/animalness.parquet
"""

import argparse
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tvac.data import classes
from tvac.data import metadata
from tvac.data import splits
from tvac.tracking import animalness
from tvac.tracking import fullframe

OFFICIAL = "splits_official/new-zealand-wildlife-thermal-imaging-splits.json"
CHUNK = 200_000


def _target(label: str) -> int:
    if label in classes.ANIMALS:
        return 1
    return 0 if label == "false-positive" else -1


def main() -> None:
    """Scores and writes the tubelet table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    ap.add_argument("--features", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    official = splits.official_split(args.data / OFFICIAL)
    ours = splits.our_split_sites()
    md_dir = args.data / "full" / "individual-metadata"
    keys, feats, targets, groups, in_train = [], [], [], [], []
    paths = sorted(args.features.glob("*.npz"))
    for path in (p for p in paths if not p.name.endswith(".partial.npz")):
        clip_id = int(path.stem)
        site = metadata.load_clip_metadata(md_dir, clip_id)["location"]
        train_clip = splits.in_both_train(
            official.get(clip_id, "none"), ours.get(site, "test")
        )
        for k, (steps, f, label) in fullframe.load_trajectories(path).items():
            n = len(steps)
            keys.append(
                np.stack([np.full(n, clip_id), np.full(n, k), steps], 1)
            )
            feats.append(f)
            targets.append(np.full(n, _target(label), np.int8))
            groups.append(np.full(n, site))
            in_train.append(np.full(n, train_clip))
    keys = np.concatenate(keys)
    x = np.concatenate(feats)
    y = np.concatenate(targets)
    g = np.concatenate(groups)
    train = np.concatenate(in_train)
    print(
        f"{len(x)} tubelets; in training clips {train.mean():.0%}; "
        f"labelled {np.mean(y >= 0):.0%}",
        flush=True,
    )

    p = np.full(len(x), np.nan, np.float32)
    tr = np.where(train)[0]
    p[tr] = animalness.out_of_fold(x[tr], y[tr], g[tr])
    labelled = tr[y[tr] >= 0]
    sub = labelled[animalness.subsample(len(labelled))]
    probe = animalness.make_probe().fit(x[sub], y[sub])
    rest = np.where(~train)[0]
    for lo in range(0, len(rest), CHUNK):
        idx = rest[lo : lo + CHUNK]
        p[idx] = probe.predict_proba(x[idx])[:, 1]

    pd.DataFrame(keys, columns=["clip", "k", "tub"]).assign(p=p).to_parquet(
        args.out
    )
    for name, part in (("training, out-of-fold", train), ("other", ~train)):
        m = part & (y >= 0)
        if len(np.unique(y[m])) == 2:
            auc = roc_auc_score(y[m], p[m])
            print(f"tubelet AUC animal vs false-positive ({name}): {auc:.3f}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
