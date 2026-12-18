"""Distill V-JEPA Teacher Tracker into 2 ms 5-Frame Temporal ThermalCenterNet.

Runs the trained `V-JEPA 2.1 + VJEPASkipDecoder` teacher over strictly non-test
CPTV clips to generate clean whole-animal pseudo-GT boxes (while preserving
zero-box targets on pure `false-positive`/`water` clips), persists all teacher
pseudo-labels to `teacher_pseudo_labels.parquet`, trains the fast 7-channel
5-frame Temporal `ThermalCenterNet` edge student, and exports `detector.pt`,
`detector.safetensors`, and dynamic-batch `detector.onnx`.

Uses bounded-chunk multi-process CPU CPTV decoding (preventing result-queue
OOMs), sampled 32-frame windows per animal clip, and batched GPU V-JEPA
inference to saturate A100/H100 GPUs within <15 GB RAM.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import time
from concurrent import futures
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from tvac import device as device_lib
from tvac.data import cptv
from tvac.data import crops
from tvac.data import thermal
from tvac.detect import centernet
from tvac.detect import metrics
from tvac.detect import tracker
from tvac.detect import vjepa_teacher
from tvac.models import classify

NON_ANIMAL = metrics.NON_ANIMAL_TAGS


def _worker_init() -> None:
    """Limits BLAS/OpenMP threads per worker to avoid CPU oversubscription."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _list_non_test_clips(
    cptv_dir: pathlib.Path,
    test_tracks: pathlib.Path,
    max_clips: int,
    seed: int,
) -> list[pathlib.Path]:
    """Lists strictly non-test `.cptv` paths using fast `os.walk`."""
    test_df = pd.read_parquet(test_tracks, columns=["clip", "device", "test"])
    if "test" in test_df.columns:
        test_df = test_df[test_df["test"]]
    test_clips = set(test_df["clip"].astype(int))
    test_devs = set(test_df["device"].dropna().astype(str))

    paths: list[pathlib.Path] = []
    for root, _dirs, files in os.walk(cptv_dir):
        fset = set(files)
        root_p = pathlib.Path(root)
        for name in files:
            if not name.endswith(".cptv") or f"{name[:-5]}.txt" not in fset:
                continue
            stem = name[:-5]
            first = stem.split("-")[0]
            cid = int(first) if first.isdigit() else -1
            if cid in test_clips:
                continue
            if any(d and d in stem for d in test_devs):
                continue
            paths.append(root_p / name)
    paths.sort()
    rng = np.random.default_rng(seed)
    rng.shuffle(paths)  # type: ignore[arg-type]
    return paths[:max_clips]


def _build_window_3ch(
    thermals: np.ndarray,
    start: int,
    end: int,
    bg_zero: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Builds a `(32, 3, H, W)` float16 tensor matching `build_clip_3ch`."""
    h, w = thermals.shape[1:]
    sc = max(float(scale), 1.0)
    win_len = end - start
    out = np.empty((32, 3, h, w), dtype=np.float32)
    for wi in range(win_len):
        fi = start + wi
        f_cur = thermals[fi].astype(np.float32)
        f_cur = f_cur - float(np.median(f_cur))
        f_prv = thermals[max(fi - 1, 0)].astype(np.float32)
        f_prv = f_prv - float(np.median(f_prv))
        out[wi, 0] = np.clip((f_cur - bg_zero) / (4.0 * sc), -2.0, 6.0)
        out[wi, 1] = np.clip((f_cur - f_prv) / (2.0 * sc), -4.0, 4.0)
        out[wi, 2] = np.clip(f_cur / (6.0 * sc), -3.0, 5.0)
    if win_len < 32:
        out[win_len:] = out[win_len - 1 : win_len]
    return out.astype(np.float16)


def _prep_distill_clip(
    task: tuple[str, int, int],
) -> dict[str, Any] | None:
    """Decodes one CPTV clip on CPU for FP sampling or batched teacher."""
    path_str, fp_frames_per_clip, max_windows = task
    try:
        clip = cptv.read_clip(pathlib.Path(path_str))
    except Exception:
        return None
    n_f = len(clip.thermals)
    if n_f < 6 or clip.thermals.shape[1:] != (120, 160):
        return None
    scale = thermal.kelvin_scale(clip.thermals[0])
    bg = crops.clip_background(clip.thermals, clip.ffc_frames)
    bg_zero = bg - float(np.median(bg))
    ffc_set = {int(i) for i in clip.ffc_frames}

    has_animal_gt = False
    has_fp_only = True
    fallback_boxes: dict[int, list[tuple[float, float, float, float]]] = {}
    for tr in clip.tracks:
        if tr.human_tags and any(
            t.lower() not in NON_ANIMAL for t in tr.human_tags
        ):
            has_animal_gt = True
            has_fp_only = False
            for r in tr.regions:
                f = int(r[4])
                if 0 <= f < n_f and f not in ffc_set:
                    fallback_boxes.setdefault(f, []).append(
                        (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                    )

    if has_animal_gt:
        # Sample up to `max_windows` 32-frame windows covering the active track.
        if fallback_boxes:
            active_f = sorted(fallback_boxes)
            lo_f, hi_f = active_f[0], active_f[-1]
            span = max(hi_f - lo_f + 1, 1)
            n_win = min(max_windows, max(1, (span + 31) // 32))
            centers = np.linspace(lo_f, hi_f, n_win).round().astype(int)
            starts = sorted(
                {max(0, min(int(c) - 16, max(0, n_f - 32))) for c in centers}
            )
        else:
            starts = [0]

        windows: list[np.ndarray] = []
        win_starts: list[int] = []
        win_lengths: list[int] = []
        for start in starts:
            end = min(start + 32, n_f)
            windows.append(
                _build_window_3ch(clip.thermals, start, end, bg_zero, scale)
            )
            win_starts.append(start)
            win_lengths.append(end - start)
        return {
            "kind": "animal",
            "stem": pathlib.Path(path_str).stem,
            "thermals": clip.thermals,
            "bg_zero": bg_zero.astype(np.float32),
            "scale": float(scale),
            "ffc_set": ffc_set,
            "windows": windows,
            "win_starts": win_starts,
            "win_lengths": win_lengths,
            "fallback_boxes": fallback_boxes,
        }

    if has_fp_only:
        valid = [f for f in range(n_f) if f not in ffc_set]
        if not valid:
            return None
        n_fp = min(fp_frames_per_clip, len(valid))
        pick = np.linspace(0, len(valid) - 1, n_fp).round().astype(int)
        fp_frames = [valid[int(idx)] for idx in np.unique(pick)]
        fp_xs = [
            centernet.build_temporal_frame_tensor(
                clip.thermals, f, bg_zero, scale
            )
            for f in fp_frames
        ]
        return {
            "kind": "fp",
            "stem": pathlib.Path(path_str).stem,
            "fp_frames": fp_frames,
            "fp_xs": fp_xs,
        }

    return None


def main() -> None:
    """Runs teacher pseudo-labelling and trains 5-frame `ThermalCenterNet`."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cptv-dir", type=pathlib.Path, required=True)
    ap.add_argument("--test-tracks", type=pathlib.Path, required=True)
    ap.add_argument("--vjepa-ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--teacher-decoder", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--max-clips", type=int, default=80000)
    ap.add_argument("--frames-per-clip", type=int, default=3)
    ap.add_argument("--fp-frames-per-clip", type=int, default=3)
    ap.add_argument("--max-windows-per-clip", type=int, default=3)
    ap.add_argument("--chunk-clips", type=int, default=64)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--enc-batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--export-onnx", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    dev = device_lib.default()
    use_bf16 = dev == "cuda"
    enc_bs = max(1, args.enc_batch_size if dev == "cuda" else 1)

    loaded = classify.load_model(args.vjepa_ckpt, device=dev)
    enc: torch.nn.Module = loaded.encoder.eval()
    if args.compile and dev == "cuda":
        enc = torch.compile(enc)  # type: ignore[assignment]
    dec = vjepa_teacher.load_vjepa_skip_decoder(
        args.teacher_decoder, device=dev
    )
    res = loaded.res
    grid = res // 16
    mean = torch.tensor(vjepa_teacher.IMAGENET_MEAN, device=dev).view(
        1, 3, 1, 1, 1
    )
    std = torch.tensor(vjepa_teacher.IMAGENET_STD, device=dev).view(
        1, 3, 1, 1, 1
    )

    paths = _list_non_test_clips(
        args.cptv_dir, args.test_tracks, args.max_clips, args.seed
    )
    print(
        f"Distilling V-JEPA Teacher Tracker over {len(paths)} non-test clips "
        f"(dev={dev}, bf16={use_bf16}, enc_bs={enc_bs}, "
        f"workers={args.num_workers}, max_win={args.max_windows_per_clip})...",
        flush=True,
    )

    xs: list[np.ndarray] = []
    hms: list[np.ndarray] = []
    whs: list[np.ndarray] = []
    offs: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    label_rows: list[tuple[str, int, float, float, float, float, str]] = []

    empty_hm, empty_wh, empty_off, empty_msk = centernet.make_targets([])

    animal_buf: list[dict[str, Any]] = []
    buf_windows = 0

    def _flush_animals(clips: list[dict[str, Any]]) -> None:
        if not clips:
            return
        all_wins: list[np.ndarray] = []
        clip_spans: list[tuple[int, int]] = []
        for it in clips:
            s = len(all_wins)
            all_wins.extend(it["windows"])
            clip_spans.append((s, len(all_wins)))

        win_dets: list[list[list[tracker.Detection]]] = []
        for w0 in range(0, len(all_wins), enc_bs):
            sub = all_wins[w0 : w0 + enc_bs]
            b = len(sub)
            arr = np.stack(sub, axis=0)
            pad_b = (
                enc_bs - b
                if (args.compile and dev == "cuda" and b < enc_bs)
                else 0
            )
            if pad_b > 0:
                arr = np.concatenate(
                    [arr, np.repeat(arr[-1:], pad_b, axis=0)], axis=0
                )
            b_run = arr.shape[0]
            with torch.no_grad():
                raw_t = torch.from_numpy(arr).to(
                    dev, dtype=torch.float32, non_blocking=True
                )
                t_in = F.interpolate(
                    raw_t.view(b_run * 32, 3, 120, 160),
                    size=(res, res),
                    mode="bilinear",
                    align_corners=False,
                )
                t_in = (
                    t_in.view(b_run, 32, 3, res, res).permute(0, 2, 1, 3, 4)
                    - mean
                ) / std
                with torch.autocast(
                    device_type="cuda" if use_bf16 else "cpu",
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    tok_b = (
                        enc(t_in)[:b]
                        .view(b, 16, grid, grid, -1)
                        .permute(0, 1, 4, 2, 3)
                        .repeat_interleave(2, dim=1)
                    )
                    tok_flat = tok_b.reshape(b * 32, -1, grid, grid).float()
                    raw_flat = raw_t[:b].reshape(b * 32, 3, 120, 160)
                    phm, pwh, poff = dec(tok_flat, raw_flat)
                dets_flat = centernet.decode_peaks(
                    phm.float(),
                    pwh.float(),
                    poff.float(),
                    score_thresh=0.12,
                    height=120,
                    width=160,
                )
            for bi in range(b):
                win_dets.append(dets_flat[bi * 32 : (bi + 1) * 32])

        for it, (s, e) in zip(clips, clip_spans, strict=True):
            thermals = it["thermals"]
            n_f = len(thermals)
            ffc_set = it["ffc_set"]
            fboxes: dict[int, list[tuple[float, float, float, float]]] = {}
            for wi, wstart, wlen in zip(
                range(s, e), it["win_starts"], it["win_lengths"], strict=True
            ):
                hi_pf: list[list[tracker.Detection]] = [[] for _ in range(wlen)]
                lo_pf: list[list[tracker.Detection]] = [[] for _ in range(wlen)]
                for df_i in range(wlen):
                    fi = wstart + df_i
                    if fi in ffc_set:
                        continue
                    dl = win_dets[wi][df_i]
                    hi_pf[df_i] = [d for d in dl if d.score >= 0.30]
                    lo_pf[df_i] = [d for d in dl if d.score < 0.30]
                w_tracks = tracker.associate_detections(
                    hi_pf,
                    low_per_frame=lo_pf,
                    max_age=8,
                    min_hits=3,
                    stitch=True,
                )
                for tr in w_tracks:
                    for r in tr.regions:
                        fi = wstart + int(r[4])
                        if 0 <= fi < n_f and fi not in ffc_set:
                            fboxes.setdefault(fi, []).append(
                                (
                                    float(r[0]),
                                    float(r[1]),
                                    float(r[2]),
                                    float(r[3]),
                                )
                            )

            src = "vjepa_teacher"
            if not fboxes:
                fboxes = it["fallback_boxes"]
                src = "txt_fallback"
            stem = str(it["stem"])
            for f_i, bxs in fboxes.items():
                for x1, y1, x2, y2 in bxs:
                    label_rows.append((stem, f_i, x1, y1, x2, y2, src))
            if fboxes:
                pos_f = sorted(fboxes)
                n_pick = min(args.frames_per_clip, len(pos_f))
                pick = (
                    np.linspace(0, len(pos_f) - 1, n_pick).round().astype(int)
                )
                bg_zero = it["bg_zero"]
                scale = float(it["scale"])
                for idx in np.unique(pick):
                    f = pos_f[int(idx)]
                    x = centernet.build_temporal_frame_tensor(
                        thermals, f, bg_zero, scale
                    )
                    hm, wh, off, msk = centernet.make_targets(fboxes[f])
                    xs.append(x.astype(np.float16))
                    hms.append(hm)
                    whs.append(wh)
                    offs.append(off)
                    masks.append(msk)

    tasks = [
        (str(p), args.fp_frames_per_clip, args.max_windows_per_clip)
        for p in paths
    ]
    n_done = 0
    next_log = 1000

    def _handle_item(item: dict[str, Any] | None) -> None:
        nonlocal buf_windows, n_done, next_log
        n_done += 1
        if item is not None:
            if item["kind"] == "fp":
                stem = str(item["stem"])
                for f_i, x in zip(
                    item["fp_frames"], item["fp_xs"], strict=True
                ):
                    xs.append(x.astype(np.float16))
                    hms.append(empty_hm)
                    whs.append(empty_wh)
                    offs.append(empty_off)
                    masks.append(empty_msk)
                    label_rows.append(
                        (stem, int(f_i), -1.0, -1.0, -1.0, -1.0, "fp_empty")
                    )
            else:
                animal_buf.append(item)
                buf_windows += len(item["windows"])
                if buf_windows >= enc_bs * 2:
                    _flush_animals(animal_buf)
                    animal_buf.clear()
                    buf_windows = 0
        if n_done >= next_log or n_done == len(paths):
            if animal_buf:
                _flush_animals(animal_buf)
                animal_buf.clear()
                buf_windows = 0
            dt = time.perf_counter() - t0
            print(
                f"  teacher-labelled {n_done}/{len(paths)} clips "
                f"({len(xs)} frames, {n_done / max(dt, 1e-3):.1f} clips/s, "
                f"{dt:.0f}s)",
                flush=True,
            )
            while next_log <= n_done:
                next_log += 1000

    # Process in bounded chunks of `chunk_clips` so worker result queues never
    # outrun the GPU and exhaust container cgroup memory.
    chunk_sz = max(1, args.chunk_clips)
    if args.num_workers > 1:
        with futures.ProcessPoolExecutor(
            max_workers=args.num_workers, initializer=_worker_init
        ) as ex:
            for c0 in range(0, len(tasks), chunk_sz):
                sub_tasks = tasks[c0 : c0 + chunk_sz]
                for item in ex.map(_prep_distill_clip, sub_tasks, chunksize=4):
                    _handle_item(item)
                if animal_buf:
                    _flush_animals(animal_buf)
                    animal_buf.clear()
                    buf_windows = 0
    else:
        for t in tasks:
            _handle_item(_prep_distill_clip(t))
    if animal_buf:
        _flush_animals(animal_buf)
        animal_buf.clear()

    loaded.encoder.to("cpu")
    dec.to("cpu")
    if dev == "cuda":
        torch.cuda.empty_cache()

    args.out.mkdir(parents=True, exist_ok=True)
    if label_rows:
        lbl_df = pd.DataFrame(
            label_rows,
            columns=["stem", "frame", "x1", "y1", "x2", "y2", "source"],
        )
        lbl_path = args.out / "teacher_pseudo_labels.parquet"
        lbl_df.to_parquet(lbl_path, index=False)
        print(
            f"Saved {len(lbl_df)} teacher pseudo-label rows to {lbl_path} "
            f"({lbl_path.stat().st_size / 1e6:.2f} MB)",
            flush=True,
        )

    x_all = torch.from_numpy(np.stack(xs))
    hm_all = torch.from_numpy(np.stack(hms))
    wh_all = torch.from_numpy(np.stack(whs))
    off_all = torch.from_numpy(np.stack(offs))
    msk_all = torch.from_numpy(np.stack(masks))
    print(
        f"Training 5-frame Temporal ThermalCenterNet (base={args.base}) on "
        f"{len(x_all)} teacher-cleaned frames ({int(msk_all.sum())} boxes)...",
        flush=True,
    )

    student = centernet.ThermalCenterNet(base=args.base, in_channels=7).to(dev)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_all, hm_all, wh_all, off_all, msk_all),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=use_bf16,
    )

    t_tr = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        student.train()
        tot_loss, nb = 0.0, 0
        for xb, hmb, whb, offb, mskb in loader:
            xb = xb.to(dev, dtype=torch.float32, non_blocking=True)
            hmb = hmb.to(dev, non_blocking=True)
            whb = whb.to(dev, non_blocking=True)
            offb = offb.to(dev, non_blocking=True)
            mskb = mskb.to(dev, non_blocking=True)
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[-1])
                hmb = torch.flip(hmb, dims=[-1])
                whb = torch.flip(whb, dims=[-1])
                offb = torch.flip(offb, dims=[-1])
                mskb = torch.flip(mskb, dims=[-1])
                offb[:, 0] = (1.0 - offb[:, 0]) * mskb[:, 0]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda" if use_bf16 else "cpu",
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                phm, pwh, poff = student(xb)
            loss, _ = centernet.centernet_loss(
                phm.float(), pwh.float(), poff.float(), hmb, whb, offb, mskb
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()
        print(
            f"  ep {ep:2d}/{args.epochs} | loss={tot_loss / max(nb, 1):.4f} | "
            f"elapsed={time.perf_counter() - t_tr:.1f}s",
            flush=True,
        )

    stu_cpu = student.to("cpu").eval()
    pt_path = args.out / "detector.pt"
    torch.save(
        {
            "model": stu_cpu.state_dict(),
            "base": args.base,
            "in_channels": 7,
        },
        pt_path,
    )
    print(f"Saved {pt_path} ({pt_path.stat().st_size / 1e6:.2f} MB)")

    try:
        from safetensors.torch import save_file

        st_path = args.out / "detector.safetensors"
        save_file(stu_cpu.state_dict(), str(st_path))
        print(f"Saved {st_path} ({st_path.stat().st_size / 1e6:.2f} MB)")
    except ImportError:
        pass

    if args.export_onnx:
        onnx_path = vjepa_teacher.export_centernet_onnx(
            stu_cpu, args.out / "detector.onnx"
        )
        print(f"Saved {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
