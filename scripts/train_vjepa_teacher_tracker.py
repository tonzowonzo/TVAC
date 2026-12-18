"""Train TVAC v8.5 V-JEPA 2.1 + Stride-4 Skip Teacher Tracker.

Extracts dense 16x16 spatiotemporal tokens from a frozen thermal-finetuned
V-JEPA 2.1 ViT-L checkpoint (`v8_L_ft3/ft3.pt`) over strictly non-test CPTV
clips (with hard-negative `false-positive`/`water` clips and feathered-bird
upsampling), then trains `VJEPASkipDecoder` (~0.29M params) with CenterNet
focal + box losses.
"""

from __future__ import annotations

import argparse
import pathlib
import time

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
    for p in sorted(cptv_dir.rglob("*.cptv")):
        if not p.with_suffix(".txt").is_file():
            continue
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
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = device_lib.default()
    use_bf16 = dev == "cuda"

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
        f"(dev={dev}, bf16={use_bf16})...",
        flush=True,
    )

    j_l: list[np.ndarray] = []
    r_l: list[np.ndarray] = []
    hm_l: list[np.ndarray] = []
    wh_l: list[np.ndarray] = []
    off_l: list[np.ndarray] = []
    msk_l: list[np.ndarray] = []

    step = max(1, 16 // max(1, args.tubelets_per_clip))
    n_used = 0
    for p in cands:
        if n_used >= args.max_clips:
            break
        try:
            clip = cptv.read_clip(p)
        except Exception:
            continue
        if len(clip.thermals) < 16 or clip.thermals.shape[1:] != (120, 160):
            continue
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
                    if 0 <= f < len(clip.thermals) and f not in ffc:
                        fboxes.setdefault(f, []).append(
                            (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                        )
        if not fboxes and not fp_only:
            continue

        if fboxes:
            mid_f = sorted(fboxes)[len(fboxes) // 2]
            start = max(0, min(mid_f - 16, len(clip.thermals) - 32))
        else:
            start = 0
        end = min(start + 32, len(clip.thermals))
        sc = thermal.kelvin_scale(clip.thermals[0])
        bg = crops.clip_background(clip.thermals, clip.ffc_frames)
        bg_z = bg - float(np.median(bg))
        f3 = vjepa_teacher.build_clip_3ch(clip, len(clip.thermals), bg_z, sc)
        chunk = f3[start:end]
        if len(chunk) < 32:
            pad = np.repeat(chunk[-1:], 32 - len(chunk), axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)

        with torch.no_grad():
            t_in = F.interpolate(
                torch.from_numpy(chunk).to(dev),
                size=(res, res),
                mode="bilinear",
                align_corners=False,
            )
            t_in = (t_in.permute(1, 0, 2, 3).unsqueeze(0) - mean) / std
            with torch.autocast(
                device_type="cuda" if use_bf16 else "cpu",
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                tok = (
                    enc(t_in)
                    .view(16, grid, grid, -1)
                    .permute(0, 3, 1, 2)
                    .cpu()
                    .to(torch.float16)
                    .numpy()
                )

        # Sample denser tubelets on feathered birds & hard-neg FP clips.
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
            r_l.append(f3[fi].astype(np.float16))
            hm_l.append(hm)
            wh_l.append(wh)
            off_l.append(off)
            msk_l.append(msk)
        n_used += 1
        if n_used % 2000 == 0 or n_used == args.max_clips:
            dt = time.perf_counter() - t0
            print(
                f"  cached {n_used}/{args.max_clips} clips ({len(j_l)} frames, "
                f"{n_used / max(dt, 1e-3):.1f} clips/s, {dt:.0f}s)",
                flush=True,
            )

    j_all = torch.from_numpy(np.stack(j_l))
    r_all = torch.from_numpy(np.stack(r_l))
    hm_all = torch.from_numpy(np.stack(hm_l))
    wh_all = torch.from_numpy(np.stack(wh_l))
    off_all = torch.from_numpy(np.stack(off_l))
    msk_all = torch.from_numpy(np.stack(msk_l))
    d_jepa = int(j_all.shape[1])
    print(
        f"Prepared {len(j_all)} frames ({int(msk_all.sum().item())} boxes, "
        f"d_jepa={d_jepa}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    dec = vjepa_teacher.VJEPASkipDecoder(
        d_jepa=d_jepa, channels=args.channels
    ).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            j_all, r_all, hm_all, wh_all, off_all, msk_all
        ),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=use_bf16,
    )

    t_tr = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        dec.train()
        tot_loss, nb = 0.0, 0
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
                phm.float(), pwh.float(), poff.float(), hmb, whb, offb, mskb
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec.parameters(), 5.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()
        print(
            f"  ep {ep:2d}/{args.epochs} | loss={tot_loss / max(nb, 1):.4f} | "
            f"elapsed={time.perf_counter() - t_tr:.1f}s",
            flush=True,
        )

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
