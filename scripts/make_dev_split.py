"""Builds the camera-disjoint dev / held-out halves of the official test split.

Fingerprints every official-test clip from its raw HDF5 file, links clips into
camera groups (`devsplit.camera_groups`) and assigns whole groups to a half,
balancing labelled tracks per class, Lepton 3.5 and location-less tracks.
Clips listed in `--force-dev-clips` (cameras already studied on the whole test
set) go to dev, so the held-out half stays the cleaner one.

Usage (the frozen split was built with):
  python scripts/make_dev_split.py --run runs/v3 --hdf-dir data/hdf \
      --force-dev-clips \
      tvac/data/split_files/official_test_dev_forced_clips.csv.gz
"""

import argparse
import multiprocessing
import pathlib

import h5py
import numpy as np
import pandas as pd

from tvac.data import classes
from tvac.data import devsplit
from tvac.data import metadata

OUT = (
    pathlib.Path(__file__).parent.parent
    / "tvac"
    / "data"
    / "split_files"
    / "official_test_dev_clips.csv.gz"
)
WEIGHTS = {"_lepton35": 3.0, "_site0": 3.0}


def _fingerprint(path: pathlib.Path) -> np.ndarray | None:
    try:
        with h5py.File(path, "r") as f:
            frames = f["frames"]["thermals"]
            return devsplit.fingerprint(frames[0], frames[len(frames) - 1])
    except (OSError, KeyError):
        return None


def main() -> None:
    """Writes the dev clip list and prints the balance and leakage report."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--hdf-dir", type=pathlib.Path, required=True)
    ap.add_argument("--force-dev-clips", type=pathlib.Path)
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args()

    tracks = pd.read_parquet(args.run / "tracks.parquet")
    feats = pd.read_parquet(
        args.run / "physics.parquet", columns=["t", "hdf_model_35"]
    )
    test = (tracks["official"] == "test").to_numpy()
    t = tracks[test].assign(
        y=metadata.label_indices(tracks, "hdf5")[test],
        start=feats["t"].to_numpy()[test],
        lepton35=feats["hdf_model_35"].to_numpy()[test] == 1,
    )
    clips = np.sort(t["clip"].unique())
    with multiprocessing.Pool(args.workers) as pool:
        fps = pool.map(
            _fingerprint, [args.hdf_dir / f"{c}.hdf5" for c in clips], 64
        )
    missing = sum(f is None for f in fps)
    fp = np.stack(
        [
            np.zeros(np.prod(devsplit.FP_SIZE), np.float32) if f is None else f
            for f in fps
        ]
    )
    per_clip = t.groupby("clip")[["site", "start"]].first().loc[clips]
    group = pd.Series(
        devsplit.camera_groups(
            fp, per_clip["site"].to_numpy(), per_clip["start"].to_numpy()
        ),
        index=clips,
    )
    t["group"] = t["clip"].map(group)
    names = [c for c in classes.CLASSES if c != "insect"]
    lab = t[t["y"] >= 0]
    counts = pd.crosstab(
        lab["group"], lab["y"].map(classes.CLASSES.__getitem__)
    )
    counts = counts.reindex(index=group.unique(), columns=names, fill_value=0)
    counts["_lepton35"] = t.groupby("group")["lepton35"].sum()
    counts["_site0"] = t.groupby("group")["site"].apply(
        lambda s: (s == 0).sum()
    )
    counts = counts.fillna(0)
    forced = set()
    if args.force_dev_clips:
        forced_clips = pd.read_csv(args.force_dev_clips)["clip"]
        forced = set(group.reindex(forced_clips).dropna().astype(int))
    side, err = devsplit.assign_halves(counts, WEIGHTS, args.seeds, forced)
    dev = group.map(side).to_numpy() == 0
    best = np.concatenate(
        [
            (fp[dev][s : s + devsplit.CHUNK] @ fp[~dev].T).max(1)
            for s in range(0, int(dev.sum()), devsplit.CHUNK)
        ]
    )
    pd.DataFrame({"clip": clips[dev]}).to_csv(
        args.out, index=False, compression="gzip"
    )
    per_half = counts.groupby(counts.index.map(side)).sum().T
    per_half.columns = ["dev", "held-out"]
    print(
        f"{len(clips)} clips ({missing} without a fingerprint), "
        f"{group.nunique()} groups, {int(dev.sum())} dev clips; "
        f"weighted RMS dev-share error {100 * err:.1f} pts; dev clips with a "
        f"held-out fingerprint >= 0.90: {100 * np.mean(best >= 0.90):.1f}%"
    )
    print(per_half.astype(int).to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
