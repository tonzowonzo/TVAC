"""In-place patcher for tracks corrupted by CPTV bit_width=16 endianness.

Finds rows in `physics.parquet` whose `hdf_dt_max_med` exceeds `--dt-threshold`
(default 100 K — diagnostic of byte-swapped 16-bit delta frames from late-2024
/ 2025 TC2 firmware), re-extracts only those clips with TVAC's auto-endianness
`tvac.data.cptv.CPTVReader`, and patches `tubes.npy`, `tube_len.npy`,
`crops.npy`, and `physics.parquet` in place.
"""

import argparse
import concurrent.futures
import os
import pathlib
import time

import numpy as np
import pandas as pd

from scripts import prepare_cptv
from tvac.features import physics


def _resolve_path(raw: str, cptv_root: pathlib.Path | None) -> str:
    p = pathlib.Path(raw)
    if p.is_file() or cptv_root is None:
        return raw
    # Re-anchor `<shard>/<file>.cptv` under an alternative CPTV root directory.
    if len(p.parts) >= 2:
        cand = cptv_root / p.parts[-2] / p.parts[-1]
        if cand.is_file():
            return str(cand)
    cand = cptv_root / p.name
    return str(cand) if cand.is_file() else raw


def affected_rows(
    phys: pd.DataFrame,
    threshold_k: float = 100.0,
) -> np.ndarray:
    """Returns 0-based row indices with `hdf_dt_max_med > threshold_k`."""
    vals = phys["hdf_dt_max_med"].to_numpy(dtype=np.float64)
    return np.flatnonzero(np.isfinite(vals) & (vals > threshold_k))


def main() -> None:
    """Patches corrupted bit_width=16 tracks in an existing v8 run dir."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run",
        type=pathlib.Path,
        required=True,
        help="Run directory containing tracks.parquet, physics.parquet, etc.",
    )
    ap.add_argument(
        "--cptv-root",
        type=pathlib.Path,
        default=None,
        help="Optional root directory to re-anchor cptv_path entries.",
    )
    ap.add_argument(
        "--dt-threshold",
        type=float,
        default=100.0,
        help="Re-extract tracks with hdf_dt_max_med above this Kelvin cutoff.",
    )
    ap.add_argument(
        "--min-window",
        type=int,
        default=32,
        help="Minimum crop window side in frame pixels (default 32).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=min(16, os.cpu_count() or 4),
        help="Parallel CPU workers for clip decoding.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Report affected tracks and unique clips without writing files.",
    )
    args = ap.parse_args()

    tracks = pd.read_parquet(args.run / "tracks.parquet")
    phys = pd.read_parquet(args.run / "physics.parquet")
    bad_rows = affected_rows(phys, threshold_k=args.dt_threshold)
    if not len(bad_rows):
        print("no affected tracks found; nothing to patch")
        return

    tube_rows_path = args.run / "tube_rows.npy"
    tubes_path = args.run / "tubes.npy"
    crops_path = args.run / "crops.npy"
    tube_len_path = args.run / "tube_len.npy"

    has_tubes = tubes_path.is_file() and tube_rows_path.is_file()
    has_crops = crops_path.is_file()
    row_to_tube: dict[int, int] = {}
    if has_tubes:
        tube_rows = np.load(tube_rows_path)
        row_to_tube = {int(r): int(i) for i, r in enumerate(tube_rows)}

    by_clip: dict[str, list[tuple[int, int, bool, bool]]] = {}
    missing_clips = 0
    for r in bad_rows:
        ri = int(r)
        raw_p = str(tracks.iloc[ri]["cptv_path"])
        resolved = _resolve_path(raw_p, args.cptv_root)
        if not pathlib.Path(resolved).is_file():
            missing_clips += 1
            continue
        want_tube = has_tubes and (ri in row_to_tube)
        want_crop = has_crops
        by_clip.setdefault(resolved, []).append(
            (ri, int(tracks.iloc[ri]["track"]), want_tube, want_crop)
        )

    print(
        f"affected tracks: {len(bad_rows)} across {len(by_clip)} clips "
        f"(missing files: {missing_clips})",
        flush=True,
    )
    if args.dry_run or not by_clip:
        return

    tubes_mm = np.load(tubes_path, mmap_mode="r+") if has_tubes else None
    crops_mm = np.load(crops_path, mmap_mode="r+") if has_crops else None
    tube_len = (
        np.load(tube_len_path).copy()
        if (has_tubes and tube_len_path.is_file())
        else None
    )

    jobs = [(p, tj, args.min_window) for p, tj in by_clip.items()]
    t0 = time.time()
    patched = 0
    errors = 0
    col_indices = [
        phys.columns.get_loc(c)
        for c in physics.V8_TOKEN_COLUMNS
        if c in phys.columns
    ]
    phys_vals = phys.to_numpy(dtype=np.float32, copy=True)

    def _apply(
        res_list: list[
            tuple[int, np.ndarray | None, np.ndarray | None, int, np.ndarray]
        ],
        err: str | None,
    ) -> None:
        nonlocal patched, errors
        if err:
            errors += 1
        for row_idx, tube, crop, n_valid, phys_vec in res_list:
            for j, col_i in enumerate(col_indices):
                phys_vals[row_idx, col_i] = phys_vec[j]
            if crops_mm is not None and crop is not None:
                crops_mm[row_idx] = crop
            if tubes_mm is not None and tube is not None:
                ti = row_to_tube[row_idx]
                tubes_mm[ti] = 0
                tubes_mm[ti, :n_valid] = tube
                if tube_len is not None:
                    tube_len[ti] = n_valid
            patched += 1

    if args.workers <= 1:
        for done, (res_list, err) in enumerate(
            map(prepare_cptv._process_one_clip, jobs), 1
        ):
            _apply(res_list, err)
            if done % 500 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} clips ({time.time() - t0:.1f}s)")
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers
        ) as ex:
            for done, (res_list, err) in enumerate(
                ex.map(prepare_cptv._process_one_clip, jobs, chunksize=8), 1
            ):
                _apply(res_list, err)
                if done % 500 == 0 or done == len(jobs):
                    print(
                        f"  {done}/{len(jobs)} clips ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

    if tubes_mm is not None:
        tubes_mm.flush()
    if crops_mm is not None:
        crops_mm.flush()
    if tube_len is not None:
        np.save(tube_len_path, tube_len)
    out_phys = pd.DataFrame(phys_vals, columns=phys.columns)
    out_phys.to_parquet(args.run / "physics.parquet", index=False)
    remaining = len(affected_rows(out_phys, threshold_k=args.dt_threshold))
    print(
        f"patched {patched} tracks in {time.time() - t0:.1f}s "
        f"(errors={errors}, remaining >{args.dt_threshold:.0f}K: {remaining})",
        flush=True,
    )


if __name__ == "__main__":
    main()
