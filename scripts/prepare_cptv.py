"""Build a TVAC v8 run directory directly from Cacophony `.cptv` + `.txt` files.

Performs two memory-safe passes:
  1. Metadata pass: scans companion `.txt`/`.json` files to build
     `tracks.parquet` and `classes.json`, enforcing strict leakage exclusion
     against The Cacophony Project's `test-tracks.json` and LILA's
     `cacophony-dev` / `cacophony-heldout` clip IDs.
  2. Frame pass: decodes `.cptv` clips in parallel (`ProcessPoolExecutor`)
     and writes `tubes.npy` (training pool, including unlabelled tracks for
     semi-supervised distillation), `crops.npy` (inference views), and
     `physics.parquet` (`physics.TOKEN_COLUMNS`) directly to disk memmaps.

Usage:
  uv run python scripts/prepare_cptv.py \
      --cptv-dir data/cptv_sample --run runs/cptv_smoke \
      --test-tracks /tmp/cacophony_peek/test-tracks.json \
      --lila-tracks runs/v7_s0/tracks.parquet --workers 8
"""

import argparse
import concurrent.futures
import json
import pathlib
from typing import Any

import numpy as np
import pandas as pd

from tvac.data import classes
from tvac.data import cptv
from tvac.data import crops
from tvac.data import splits
from tvac.data import thermal
from tvac.features import physics
from tvac.models import augment
from tvac.models import classify

TUBE_FRAMES = augment.V3.tube_frames
TUBE_SIDE = augment.V3.tube_side
N_CROP_FRAMES = augment.N_FRAMES
CROP_SIDE = augment.CROP


def _scan_one_meta(
    args: tuple[pathlib.Path, tuple[str, ...]],
) -> tuple[list[dict[str, Any]], str | None]:
    cptv_path, class_set = args
    try:
        meta_path = cptv._find_metadata(cptv_path)
        meta: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path is not None
            else {}
        )
        clip_id = cptv._parse_clip_id(meta, cptv_path)
        site_raw = meta.get("stationId")
        if site_raw is None:
            site_raw = meta.get("deviceId")
        site = int(site_raw) if site_raw is not None else 0
        device = str(meta.get("deviceName") or meta.get("deviceId") or "")
        model = str(meta.get("model") or "")
        tracks = cptv._parse_tracks(meta)
        rows: list[dict[str, Any]] = []
        for idx, tr in enumerate(tracks):
            lbl = classes.track_class(tr.human_tags, class_set=class_set)
            rows.append(
                {
                    "clip": clip_id,
                    "track": idx,
                    "track_id": tr.id,
                    "label": lbl,
                    "label_hdf5": lbl,
                    "site": site,
                    "device": device,
                    "model": model,
                    "n_tracks_clip": len(tracks),
                    "cptv_path": str(cptv_path),
                }
            )
        return rows, None
    except Exception as exc:  # noqa: BLE001
        return [], f"{cptv_path}: {type(exc).__name__}: {exc}"


def _process_one_clip(
    job: tuple[
        str,
        list[tuple[int, int, bool, bool]],
        int,
    ],
) -> tuple[
    list[tuple[int, np.ndarray | None, np.ndarray | None, int, np.ndarray]],
    str | None,
]:
    cptv_path, track_jobs, min_window = job
    try:
        clip = cptv.read_clip(cptv_path, frames=True)
        if not len(clip.thermals):
            raise ValueError("no frames")
    except Exception as exc:  # noqa: BLE001
        return [], f"{cptv_path}: {type(exc).__name__}: {exc}"

    scale = thermal.kelvin_scale(clip.thermals[0])
    bg = crops.clip_background(clip.thermals, clip.ffc_frames)
    results: list[
        tuple[int, np.ndarray | None, np.ndarray | None, int, np.ndarray]
    ] = []
    for row_idx, tr_idx, want_tube, want_crop in track_jobs:
        if tr_idx >= len(clip.tracks):
            continue
        tr = clip.tracks[tr_idx]
        if len(tr.regions) < crops.MIN_CLEAN_FRAMES:
            continue
        usable = crops.usable_regions(
            tr.regions, len(clip.thermals), clip.ffc_frames
        )
        if not len(usable):
            continue
        n = min(TUBE_FRAMES, len(usable))
        full = crops.track_tube_v3(
            clip.thermals, usable, scale, bg, n, min_window=min_window
        )
        tube = full if want_tube else None
        crop = (
            augment.eval_view(full, n, augment.V3).numpy()
            if want_crop
            else None
        )
        phys = classify.track_physics_vector(
            clip,
            usable,
            scale,
            classify.DEFAULT_FPS,
            columns=physics.V8_TOKEN_COLUMNS,
        )
        results.append((row_idx, tube, crop, n, phys))
    return results, None


def _load_test_track_ids(path: pathlib.Path | None) -> set[int]:
    if path is None or not path.is_file():
        return set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: set[int] = set()
    for item in raw:
        if isinstance(item, dict) and "track_id" in item:
            out.add(int(item["track_id"]))
        elif isinstance(item, int):
            out.add(item)
    return out


def _load_lila_test_clips(path: pathlib.Path | None) -> set[int]:
    if path is None or not path.is_file():
        return set()
    df = pd.read_parquet(path, columns=["clip", "official"])
    test_ids = set(
        df.loc[df["official"] == "test", "clip"].astype(int).tolist()
    )
    test_ids.update(splits.official_test_dev_clips())
    return test_ids


def main() -> None:
    """Prepares a TVAC run directory directly from `.cptv` + `.txt` files."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cptv-dir", type=pathlib.Path, required=True)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument(
        "--test-tracks",
        type=pathlib.Path,
        help="Optional Cacophony test-tracks.json (marks entire clip as test)",
    )
    ap.add_argument(
        "--lila-tracks",
        type=pathlib.Path,
        help="Optional LILA tracks.parquet (marks dev/heldout clips as test)",
    )
    ap.add_argument(
        "--v7-classes",
        action="store_true",
        help="Use 17-class LILA/v7 vocabulary instead of 19-class V8_CLASSES",
    )
    ap.add_argument(
        "--crop-rows",
        choices=["all", "official-test"],
        default="official-test",
        help="Write crops.npy for all tracks or official-test only",
    )
    ap.add_argument("--min-window", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="Optional max CPTV files")
    args = ap.parse_args()

    class_set = classes.CLASSES if args.v7_classes else classes.V8_CLASSES
    cptv_files = sorted(args.cptv_dir.rglob("*.cptv"))
    if args.limit is not None:
        cptv_files = cptv_files[: args.limit]
    if not cptv_files:
        raise SystemExit(f"no .cptv files found under {args.cptv_dir}")

    print(
        f"[1/2] Scanning metadata for {len(cptv_files)} CPTV clips "
        f"({len(class_set)} classes)...",
        flush=True,
    )
    all_rows: list[dict[str, Any]] = []
    meta_errors: list[str] = []
    scan_jobs = [(p, class_set) for p in cptv_files]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rows, err in ex.map(_scan_one_meta, scan_jobs, chunksize=256):
            all_rows.extend(rows)
            if err:
                meta_errors.append(err)

    if not all_rows:
        raise SystemExit("no tracks found in CPTV metadata")

    tracks = pd.DataFrame(all_rows)
    test_track_ids = _load_test_track_ids(args.test_tracks)
    lila_test_clips = _load_lila_test_clips(args.lila_tracks)

    tracks["cacophony_test"] = tracks["track_id"].isin(test_track_ids)
    cac_test_clips = set(
        tracks.loc[tracks["cacophony_test"], "clip"].astype(int).tolist()
    )
    all_test_clips = cac_test_clips | lila_test_clips
    is_test = tracks["clip"].astype(int).isin(all_test_clips)
    tracks["official"] = np.where(is_test, "test", "train")
    tracks["test"] = is_test.to_numpy()

    args.run.mkdir(parents=True, exist_ok=True)
    tracks.to_parquet(args.run / "tracks.parquet")
    (args.run / "classes.json").write_text(
        json.dumps(list(class_set), indent=2) + "\n"
    )

    n_total = len(tracks)
    train_mask = ~is_test.to_numpy()
    tube_rows = np.where(train_mask)[0].astype(np.int64)
    row_to_tube = {int(r): idx for idx, r in enumerate(tube_rows)}
    n_tubes = len(tube_rows)
    n_test = int(is_test.sum())
    n_labelled_tr = int(tracks.loc[train_mask, "label_hdf5"].notna().sum())
    print(
        f"tracks.parquet: {n_total} tracks | train={n_tubes} "
        f"(labelled={n_labelled_tr}, unlabelled={n_tubes - n_labelled_tr}) | "
        f"test={n_test} (cacophony_test={int(tracks['cacophony_test'].sum())})",
        flush=True,
    )

    tubes_mm = np.lib.format.open_memmap(
        args.run / "tubes.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n_tubes, TUBE_FRAMES, 3, TUBE_SIDE, TUBE_SIDE),
    )
    crops_mm = np.lib.format.open_memmap(
        args.run / "crops.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n_total, N_CROP_FRAMES, 3, CROP_SIDE, CROP_SIDE),
    )
    tube_len = np.zeros(n_tubes, dtype=np.int64)
    matched = np.zeros(n_total, dtype=bool)
    phys_arr = np.full(
        (n_total, len(physics.V8_TOKEN_COLUMNS)), np.nan, dtype=np.float32
    )

    by_clip: dict[str, list[tuple[int, int, bool, bool]]] = {}
    for row_idx, row in enumerate(tracks.itertuples(index=False)):
        want_tube = row_idx in row_to_tube
        want_crop = args.crop_rows == "all" or bool(row.test)
        if not (want_tube or want_crop):
            continue
        by_clip.setdefault(str(row.cptv_path), []).append(
            (row_idx, int(row.track), want_tube, want_crop)
        )

    clip_jobs = [(p, tj, args.min_window) for p, tj in by_clip.items()]
    print(
        f"[2/2] Extracting v3 tubes/crops & physics from {len(clip_jobs)} "
        f"clips with {args.workers} workers...",
        flush=True,
    )
    errors = list(meta_errors)
    done = 0
    if args.workers <= 1:
        iterator = map(_process_one_clip, clip_jobs)
        for res_list, err in iterator:
            if err:
                errors.append(err)
            for row_idx, tube, crop, n_valid, phys_vec in res_list:
                matched[row_idx] = True
                phys_arr[row_idx] = phys_vec
                if crop is not None:
                    crops_mm[row_idx] = crop
                if tube is not None:
                    ti = row_to_tube[row_idx]
                    tubes_mm[ti, :n_valid] = tube
                    tube_len[ti] = n_valid
            done += 1
            if done % 1000 == 0 or done == len(clip_jobs):
                print(f"  {done}/{len(clip_jobs)} clips", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers
        ) as ex:
            for res_list, err in ex.map(
                _process_one_clip, clip_jobs, chunksize=32
            ):
                if err:
                    errors.append(err)
                for row_idx, tube, crop, n_valid, phys_vec in res_list:
                    matched[row_idx] = True
                    phys_arr[row_idx] = phys_vec
                    if crop is not None:
                        crops_mm[row_idx] = crop
                    if tube is not None:
                        ti = row_to_tube[row_idx]
                        tubes_mm[ti, :n_valid] = tube
                        tube_len[ti] = n_valid
                done += 1
                if done % 1000 == 0 or done == len(clip_jobs):
                    print(f"  {done}/{len(clip_jobs)} clips", flush=True)

    tubes_mm.flush()
    crops_mm.flush()
    np.save(args.run / "tube_len.npy", tube_len)
    np.save(args.run / "tube_rows.npy", tube_rows)
    np.save(args.run / "matched.npy", matched)
    pd.DataFrame(phys_arr, columns=list(physics.V8_TOKEN_COLUMNS)).to_parquet(
        args.run / "physics.parquet"
    )
    (args.run / "crop_rows.json").write_text(
        json.dumps(
            {
                "source": "cptv",
                "mode": args.crop_rows,
                "min_window": args.min_window,
            },
            indent=2,
        )
        + "\n"
    )
    (args.run / "prepare_errors.tsv").write_text(
        "error\n" + "\n".join(errors) + ("\n" if errors else "")
    )
    print(
        f"Done! matched={int(matched.sum())}/{n_total} tracks, "
        f"valid_tubes={int((tube_len > 0).sum())}/{n_tubes}, "
        f"errors={len(errors)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
