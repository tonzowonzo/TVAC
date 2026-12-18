"""Train TVAC v8.5 V-JEPA 2.1 + Stride-4 Skip Teacher Tracker.

Extracts dense 16x16 spatiotemporal tokens from a frozen thermal-finetuned
V-JEPA 2.1 ViT-L checkpoint (`v8_L_ft3/ft3.pt`) over strictly non-test CPTV
clips (with hard-negative `false-positive`/`water` clips and feathered-bird
upsampling), then trains `VJEPASkipDecoder` (~0.29M params) with CenterNet
focal + box losses.

Uses multi-process CPU CPTV decoding, batched GPU V-JEPA inference, and
disk-backed shard flushing so peak RAM stays under ~6 GB regardless of clip
count (preventing container cgroup OOMs at 20k-100k clips).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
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
from tvac.detect import vjepa_teacher
from tvac.models import classify

NON_ANIMAL = metrics.NON_ANIMAL_TAGS
FEATHERED_TAGS = frozenset({"bird", "kiwi", "kakapo", "weka", "penguin"})


def _worker_init() -> None:
    """Limits BLAS/OpenMP threads per worker to avoid CPU oversubscription."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _list_cptv_pairs(cptv_dir: pathlib.Path) -> list[pathlib.Path]:
    """Lists `.cptv` files that have a sibling `.txt` using fast `os.walk`."""
    out: list[pathlib.Path] = []
    for root, _dirs, files in os.walk(cptv_dir):
        fset = set(files)
        root_p = pathlib.Path(root)
        for name in files:
            if name.endswith(".cptv") and f"{name[:-5]}.txt" in fset:
                out.append(root_p / name)
    out.sort()
    return out


def _load_non_test_paths(
    cptv_dir: pathlib.Path,
    test_tracks: pathlib.Path,
    max_clips: int,
    seed: int,
) -> list[pathlib.Path]:
    """Lists strictly non-test `.cptv` paths (excluding test clips/devices)."""
    test_df = pd.read_parquet(test_tracks, columns=["clip", "device", "test"])
    if "test" in test_df.columns:
        test_df = test_df[test_df["test"]]
    test_clips = set(test_df["clip"].astype(int))
    test_devs = set(test_df["device"].dropna().astype(str))

    paths: list[pathlib.Path] = []
    for p in _list_cptv_pairs(cptv_dir):
        first = p.stem.split("-")[0]
        cid = int(first) if first.isdigit() else -1
        if cid in test_clips:
            continue
        if any(d and d in p.stem for d in test_devs):
            continue
        paths.append(p)

    rng = np.random.default_rng(seed)
    rng.shuffle(paths)  # type: ignore[arg-type]
    return paths[:max_clips]


def _prep_teacher_clip(path_str: str) -> dict[str, Any] | None:
    """Decodes one CPTV clip on CPU and builds its 32-frame 3-ch window."""
    try:
        clip = cptv.read_clip(pathlib.Path(path_str))
    except Exception:
        return None
    n_f = len(clip.thermals)
    if n_f < 16 or clip.thermals.shape[1:] != (120, 160):
        return None
    ffc = {int(i) for i in clip.ffc_frames}
    fboxes: dict[int, list[tuple[float, float, float, float]]] = {}
    fp_only = True
    is_feathered = False
    for tr in clip.tracks:
        tags_l = [t.lower() for t in tr.human_tags]
        if any(t in FEATHERED_TAGS for t in tags_l):
            is_feathered = True
        if tags_l and any(t not in NON_ANIMAL for t in tags_l):
            fp_only = False
            for r in tr.regions:
                f = int(r[4])
                if 0 <= f < n_f and f not in ffc:
                    fboxes.setdefault(f, []).append(
                        (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                    )
    if not fboxes and not fp_only:
        return None

    if fboxes:
        mid_f = sorted(fboxes)[len(fboxes) // 2]
        start = max(0, min(mid_f - 16, n_f - 32))
    else:
        start = 0
    end = min(start + 32, n_f)

    sc = thermal.kelvin_scale(clip.thermals[0])
    bg = crops.clip_background(clip.thermals, clip.ffc_frames)
    bg_z = bg - float(np.median(bg))

    win_len = end - start
    chunk = np.empty((32, 3, 120, 160), dtype=np.float32)
    for wi in range(win_len):
        fi = start + wi
        prev_i = max(0, fi - 1)
        f_cur = clip.thermals[fi].astype(np.float32)
        f_cur = f_cur - float(np.median(f_cur))
        f_prev = clip.thermals[prev_i].astype(np.float32)
        f_prev = f_prev - float(np.median(f_prev))
        chunk[wi, 0] = np.clip((f_cur - bg_z) / (4.0 * sc), -2.0, 6.0)
        chunk[wi, 1] = np.clip((f_cur - f_prev) / (2.0 * sc), -4.0, 4.0)
        chunk[wi, 2] = np.clip(f_cur / (6.0 * sc), -3.0, 5.0)
    if win_len < 32:
        chunk[win_len:] = chunk[win_len - 1 : win_len]

    return {
        "chunk": chunk.astype(np.float16),
        "start": start,
        "end": end,
        "ffc": ffc,
        "fboxes": fboxes,
        "fp_only": fp_only,
        "is_feathered": is_feathered,
    }


def _save_shard(
    cache_dir: pathlib.Path,
    idx: int,
    j_l: list[np.ndarray],
    r_l: list[np.ndarray],
    hm_l: list[np.ndarray],
    wh_l: list[np.ndarray],
    off_l: list[np.ndarray],
    msk_l: list[np.ndarray],
) -> pathlib.Path:
    """Flushes buffered frames to an uncompressed `.pt` shard on disk."""
    path = cache_dir / f"shard_{idx:04d}.pt"
    torch.save(
        {
            "j": torch.from_numpy(np.stack(j_l)),
            "r": torch.from_numpy(np.stack(r_l)),
            "hm": torch.from_numpy(np.stack(hm_l)),
            "wh": torch.from_numpy(np.stack(wh_l)),
            "off": torch.from_numpy(np.stack(off_l)),
            "msk": torch.from_numpy(np.stack(msk_l)),
        },
        path,
    )
    j_l.clear()
    r_l.clear()
    hm_l.clear()
    wh_l.clear()
    off_l.clear()
    msk_l.clear()
    return path


def main() -> None:
    """Trains `VJEPASkipDecoder` on frozen `v8_L` V-JEPA tokens and saves."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cptv-dir", type=pathlib.Path, required=True)
    ap.add_argument("--test-tracks", type=pathlib.Path, required=True)
    ap.add_argument("--vjepa-ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--max-clips", type=int, default=50000)
    ap.add_argument("--tubelets-per-clip", type=int, default=4)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--enc-batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--shard-frames", type=int, default=4000)
    ap.add_argument("--cache-dir", type=pathlib.Path, default=None)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = device_lib.default()
    use_bf16 = dev == "cuda"
    enc_bs = max(1, args.enc_batch_size if dev == "cuda" else 1)

    cache_dir = args.cache_dir or (args.out.parent / "_tmp_teacher_shards")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    loaded = classify.load_model(args.vjepa_ckpt, device=dev)
    enc: torch.nn.Module = loaded.encoder.eval()
    if args.compile and dev == "cuda":
        enc = torch.compile(enc)  # type: ignore[assignment]
    res = loaded.res
    grid = res // 16
    mean = torch.tensor(vjepa_teacher.IMAGENET_MEAN, device=dev).view(
        1, 3, 1, 1, 1
    )
    std = torch.tensor(vjepa_teacher.IMAGENET_STD, device=dev).view(
        1, 3, 1, 1, 1
    )

    cands = _load_non_test_paths(
        args.cptv_dir, args.test_tracks, args.max_clips * 2, args.seed
    )
    print(
        f"Caching V-JEPA tokens for up to {args.max_clips} non-test clips "
        f"(dev={dev}, bf16={use_bf16}, enc_bs={enc_bs}, "
        f"workers={args.num_workers}, cands={len(cands)})...",
        flush=True,
    )

    j_l: list[np.ndarray] = []
    r_l: list[np.ndarray] = []
    hm_l: list[np.ndarray] = []
    wh_l: list[np.ndarray] = []
    off_l: list[np.ndarray] = []
    msk_l: list[np.ndarray] = []
    shard_paths: list[pathlib.Path] = []
    tot_frames = 0
    tot_boxes = 0
    d_jepa = 0

    step = max(1, 16 // max(1, args.tubelets_per_clip))
    n_used = 0
    next_log = 1000
    pending: list[dict[str, Any]] = []

    def _flush_batch(items: list[dict[str, Any]]) -> None:
        nonlocal n_used, next_log, tot_frames, tot_boxes, d_jepa
        if not items:
            return
        b = len(items)
        arr = np.stack([it["chunk"] for it in items], axis=0)
        pad_b = (
            enc_bs - b if (args.compile and dev == "cuda" and b < enc_bs) else 0
        )
        if pad_b > 0:
            arr = np.concatenate(
                [arr, np.repeat(arr[-1:], pad_b, axis=0)], axis=0
            )
        b_run = arr.shape[0]
        with torch.no_grad():
            t_in = torch.from_numpy(arr).to(
                dev, dtype=torch.float32, non_blocking=True
            )
            t_in = F.interpolate(
                t_in.view(b_run * 32, 3, 120, 160),
                size=(res, res),
                mode="bilinear",
                align_corners=False,
            )
            t_in = (
                t_in.view(b_run, 32, 3, res, res).permute(0, 2, 1, 3, 4) - mean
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
                    .cpu()
                    .to(torch.float16)
                    .numpy()
                )
        d_jepa = int(tok_b.shape[2])

        for it, tok in zip(items, tok_b, strict=True):
            start = int(it["start"])
            end = int(it["end"])
            ffc = it["ffc"]
            fboxes = it["fboxes"]
            fp_only = bool(it["fp_only"])
            is_feathered = bool(it["is_feathered"])
            chunk_f16 = it["chunk"]
            cur_step = max(1, step // 2) if (is_feathered or fp_only) else step
            for ti in range(0, 16, cur_step):
                fi = start + ti * 2
                if fi >= end or fi in ffc:
                    continue
                bxs = fboxes.get(fi, [])
                if fboxes and not bxs and float(rng.random()) > 0.25:
                    continue
                hm, wh, off, msk = centernet.make_targets(bxs)
                j_l.append(tok[ti])
                r_l.append(chunk_f16[ti * 2])
                hm_l.append(hm)
                wh_l.append(wh)
                off_l.append(off)
                msk_l.append(msk)
                tot_frames += 1
                tot_boxes += int(msk.sum())
            n_used += 1

        if len(j_l) >= args.shard_frames:
            shard_paths.append(
                _save_shard(
                    cache_dir,
                    len(shard_paths),
                    j_l,
                    r_l,
                    hm_l,
                    wh_l,
                    off_l,
                    msk_l,
                )
            )

        if n_used >= next_log or n_used >= args.max_clips:
            dt = time.perf_counter() - t0
            print(
                f"  cached {n_used}/{args.max_clips} clips "
                f"({tot_frames} frames, {len(shard_paths)} shards, "
                f"{n_used / max(dt, 1e-3):.1f} clips/s, {dt:.0f}s)",
                flush=True,
            )
            while next_log <= n_used:
                next_log += 1000

    cand_strs = [str(p) for p in cands]
    if args.num_workers > 1:
        with futures.ProcessPoolExecutor(
            max_workers=args.num_workers, initializer=_worker_init
        ) as ex:
            for item in ex.map(_prep_teacher_clip, cand_strs, chunksize=8):
                if item is None:
                    continue
                pending.append(item)
                if len(pending) >= enc_bs:
                    _flush_batch(pending)
                    pending = []
                if n_used >= args.max_clips:
                    break
    else:
        for ps in cand_strs:
            item = _prep_teacher_clip(ps)
            if item is None:
                continue
            pending.append(item)
            if len(pending) >= enc_bs:
                _flush_batch(pending)
                pending = []
            if n_used >= args.max_clips:
                break
    if pending and n_used < args.max_clips:
        _flush_batch(pending[: args.max_clips - n_used])
    if j_l:
        shard_paths.append(
            _save_shard(
                cache_dir, len(shard_paths), j_l, r_l, hm_l, wh_l, off_l, msk_l
            )
        )

    # Offload frozen ViT-L encoder from GPU before decoder training.
    loaded.encoder.to("cpu")
    if dev == "cuda":
        torch.cuda.empty_cache()

    print(
        f"Prepared {tot_frames} frames across {len(shard_paths)} shards "
        f"({tot_boxes} boxes, d_jepa={d_jepa}) in "
        f"{time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    dec = vjepa_teacher.VJEPASkipDecoder(
        d_jepa=d_jepa, channels=args.channels
    ).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    t_tr = time.perf_counter()
    try:
        for ep in range(1, args.epochs + 1):
            dec.train()
            tot_loss, nb = 0.0, 0
            order = rng.permutation(len(shard_paths))
            for si in order:
                sh = torch.load(shard_paths[int(si)], weights_only=True)
                ds = torch.utils.data.TensorDataset(
                    sh["j"], sh["r"], sh["hm"], sh["wh"], sh["off"], sh["msk"]
                )
                loader = torch.utils.data.DataLoader(
                    ds,
                    batch_size=args.batch_size,
                    shuffle=True,
                    pin_memory=use_bf16,
                )
                for jb, rb, hmb, whb, offb, mskb in loader:
                    jb = jb.to(dev, dtype=torch.float32, non_blocking=True)
                    rb = rb.to(dev, dtype=torch.float32, non_blocking=True)
                    hmb = hmb.to(dev, non_blocking=True)
                    whb = whb.to(dev, non_blocking=True)
                    offb = offb.to(dev, non_blocking=True)
                    mskb = mskb.to(dev, non_blocking=True)
                    if torch.rand(1).item() < 0.5:
                        jb = torch.flip(jb, dims=[-1])
                        rb = torch.flip(rb, dims=[-1])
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
                        phm, pwh, poff = dec(jb, rb)
                    loss, _ = centernet.centernet_loss(
                        phm.float(),
                        pwh.float(),
                        poff.float(),
                        hmb,
                        whb,
                        offb,
                        mskb,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(dec.parameters(), 5.0)
                    opt.step()
                    tot_loss += float(loss.item())
                    nb += 1
                del sh, ds, loader
            sched.step()
            print(
                f"  ep {ep:2d}/{args.epochs} | "
                f"loss={tot_loss / max(nb, 1):.4f} | "
                f"elapsed={time.perf_counter() - t_tr:.1f}s",
                flush=True,
            )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    args.out.mkdir(parents=True, exist_ok=True)
    dec_cpu = dec.to("cpu").eval()
    pt_path = args.out / "vjepa_skip_decoder.pt"
    torch.save(
        {
            "decoder": dec_cpu.state_dict(),
            "d_jepa": d_jepa,
            "channels": args.channels,
        },
        pt_path,
    )
    print(f"Saved {pt_path} ({pt_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
