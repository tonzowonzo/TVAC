"""Audit a new Cacophony HDF5 drop before training TVAC v8.

Inspects camera models, frame resolutions, radiometric scaling, class/tag
counts (flagging any raw human tags not in `tvac.data.classes`), and checks
for clip-ID overlap with LILA's official test split (`cacophony-dev` and
`cacophony-heldout`) to prevent any data leakage.

Usage:
  uv run python scripts/audit_drop.py --hdf-dir /tmp/cacophony_peek
  uv run python scripts/audit_drop.py --hdf-dir data_2026/hdf \
      --lila-tracks runs/v7_s0/tracks.parquet --out audit_2026.json
"""

import argparse
import collections
import concurrent.futures
import json
import pathlib
from typing import Any

import h5py
import pandas as pd
from cptv import CPTVReader

from tvac.data import classes
from tvac.data import cptv
from tvac.data import hdf5
from tvac.data import splits
from tvac.data import thermal


def inspect_one_clip(
    path: pathlib.Path,
    *,
    class_set: tuple[str, ...] = classes.CLASSES,
) -> dict[str, Any]:
    """Reads lightweight metadata, frame shape, and track tags from one clip."""
    try:
        if path.suffix.lower() == ".cptv":
            with path.open("rb") as f:
                reader = CPTVReader(f)
                first = None
                n_frames = 0
                for fr in reader:
                    if getattr(fr, "background_frame", False):
                        continue
                    if first is None:
                        first = fr.pix
                    n_frames += 1
                shape = (
                    (n_frames, int(first.shape[0]), int(first.shape[1]))
                    if first is not None
                    else (0, 0, 0)
                )
                radiometric = (
                    bool(thermal.kelvin_scale(first) == thermal.CENTI_K_PER_K)
                    if first is not None
                    else False
                )
            clip = cptv.read_clip(path, frames=False)
        else:
            with h5py.File(path, "r") as f:
                shape = tuple(int(s) for s in f["frames/thermals"].shape)
                first = f["frames/thermals"][0] if shape[0] > 0 else None
                radiometric = (
                    bool(thermal.kelvin_scale(first) == thermal.CENTI_K_PER_K)
                    if first is not None
                    else False
                )
            clip = hdf5.read_clip(path, frames=False)
    except Exception as exc:  # noqa: BLE001
        return {"path": str(path), "error": f"{type(exc).__name__}: {exc}"}

    mapped_labels: list[str] = []
    unmapped_tags: list[str] = []
    for tr in clip.tracks:
        if not tr.human_tags:
            mapped_labels.append("<unlabelled>")
            continue
        lbl = classes.track_class(tr.human_tags, class_set=class_set)
        if lbl is not None:
            mapped_labels.append(lbl)
        else:
            mapped_labels.append("<unmapped>")
            unmapped_tags.extend(tr.human_tags)

    return {
        "clip_id": clip.id,
        "model": clip.model or "<missing>",
        "resolution": f"{shape[1]}x{shape[2]}" if len(shape) == 3 else "?",
        "n_frames": shape[0] if shape else 0,
        "radiometric": radiometric,
        "n_tracks": len(clip.tracks),
        "labels": mapped_labels,
        "unmapped_tags": unmapped_tags,
    }


def inspect_one_hdf5(path: pathlib.Path) -> dict[str, Any]:
    """Backwards-compatible alias for `inspect_one_clip`."""
    return inspect_one_clip(path)


def audit_directory(
    hdf_dir: pathlib.Path,
    *,
    lila_tracks: pathlib.Path | None = None,
    workers: int = 8,
    limit: int | None = None,
    class_set: tuple[str, ...] = classes.CLASSES,
) -> dict[str, Any]:
    """Audits all `.hdf5` / `.cptv` files under `hdf_dir` for test leakage."""
    files = sorted(
        p
        for p in hdf_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".hdf5", ".cptv"}
    )
    if limit is not None:
        files = files[:limit]

    dev_clips = set(splits.official_test_dev_clips())
    heldout_clips: set[int] = set()
    lila_train_clips: set[int] = set()
    if lila_tracks is not None and lila_tracks.is_file():
        df = pd.read_parquet(lila_tracks, columns=["clip", "official"])
        official_test = set(
            df.loc[df["official"] == "test", "clip"].astype(int).tolist()
        )
        heldout_clips = official_test - dev_clips
        lila_train_clips = set(
            df.loc[df["official"] == "train", "clip"].astype(int).tolist()
        )

    models: collections.Counter[str] = collections.Counter()
    resolutions: collections.Counter[str] = collections.Counter()
    label_counts: collections.Counter[str] = collections.Counter()
    unmapped_counts: collections.Counter[str] = collections.Counter()
    radiometric_n = 0
    total_tracks = 0
    errors: list[dict[str, str]] = []
    overlap_dev: list[int] = []
    overlap_heldout: list[int] = []
    overlap_train: list[int] = []

    def _inspect(p: pathlib.Path) -> dict[str, Any]:
        return inspect_one_clip(p, class_set=class_set)

    if workers <= 1 or len(files) <= 4:
        results = [_inspect(p) for p in files]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_inspect, files))

    for rec in results:
        if "error" in rec:
            errors.append(rec)
            continue
        cid = int(rec["clip_id"])
        models[rec["model"]] += 1
        resolutions[rec["resolution"]] += 1
        radiometric_n += int(rec["radiometric"])
        total_tracks += int(rec["n_tracks"])
        label_counts.update(rec["labels"])
        unmapped_counts.update(rec["unmapped_tags"])
        if cid in dev_clips:
            overlap_dev.append(cid)
        if cid in heldout_clips:
            overlap_heldout.append(cid)
        if cid in lila_train_clips:
            overlap_train.append(cid)

    return {
        "hdf_dir": str(hdf_dir),
        "n_files": len(files),
        "n_ok": len(files) - len(errors),
        "n_errors": len(errors),
        "n_radiometric": radiometric_n,
        "total_tracks": total_tracks,
        "models": dict(models.most_common()),
        "resolutions": dict(resolutions.most_common()),
        "labels": dict(label_counts.most_common()),
        "unmapped_tags": dict(unmapped_counts.most_common(30)),
        "leakage": {
            "overlap_cacophony_dev": len(overlap_dev),
            "overlap_cacophony_heldout": len(overlap_heldout),
            "overlap_lila_train": len(overlap_train),
            "heldout_clip_ids_sample": sorted(overlap_heldout)[:20],
        },
        "errors_sample": errors[:10],
    }


def main() -> None:
    """Runs the Phase 0 HDF5 drop audit and prints a summary."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hdf-dir", type=pathlib.Path, required=True)
    ap.add_argument(
        "--lila-tracks",
        type=pathlib.Path,
        help="Optional LILA tracks.parquet to check train/held-out overlap",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--limit",
        type=int,
        help="Optional cap on number of files to inspect (for quick peeks)",
    )
    ap.add_argument(
        "--v8-classes",
        action="store_true",
        help="Use 19-class v8 vocabulary (adds chicken and weka)",
    )
    ap.add_argument("--out", type=pathlib.Path, help="Optional JSON output")
    args = ap.parse_args()

    class_set = classes.V8_CLASSES if args.v8_classes else classes.CLASSES
    report = audit_directory(
        args.hdf_dir,
        lila_tracks=args.lila_tracks,
        workers=args.workers,
        limit=args.limit,
        class_set=class_set,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["leakage"]["overlap_cacophony_heldout"] > 0:
        print(
            "WARNING: overlapping cacophony-heldout clip IDs detected — "
            "exclude them before training!"
        )


if __name__ == "__main__":
    main()
