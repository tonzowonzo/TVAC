"""Train TVAC v8.3 `ThermalCenterNet` auto-tracker on CPTV archives."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import pathlib
import time

import numpy as np
import pandas as pd
import torch

from tvac import device as device_lib
from tvac.data import cptv
from tvac.data import crops
from tvac.data import thermal
from tvac.detect import centernet
from tvac.detect import metrics

NON_ANIMAL = metrics.NON_ANIMAL_TAGS


def _extract_clip(
    args: tuple[str, int, int, bool],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    path_str, pos_frames_n, fp_frames_n, use_temporal = args
    try:
        clip = cptv.read_clip(pathlib.Path(path_str))
    except Exception:
        return []
    if len(clip.thermals) < 4 or clip.thermals.shape[1:] != (120, 160):
        return []
    scale = thermal.kelvin_scale(clip.thermals[0])
    bg = crops.clip_background(clip.thermals, clip.ffc_frames)
    bg_zero = bg - float(np.median(bg))
    ffc_set = {int(i) for i in clip.ffc_frames}

    frame_boxes: dict[int, list[tuple[float, float, float, float]]] = {}
    has_fp_only = True
    for tr in clip.tracks:
        is_animal = bool(tr.human_tags) and any(
            t.lower() not in NON_ANIMAL for t in tr.human_tags
        )
        if not is_animal:
            continue
        has_fp_only = False
        for r in tr.regions:
            f = int(r[4])
            if 0 <= f < len(clip.thermals) and f not in ffc_set:
                frame_boxes.setdefault(f, []).append(
                    (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                )

    samples: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    build_fn = (
        centernet.build_temporal_frame_tensor
        if use_temporal
        else centernet.build_frame_tensor
    )
    if frame_boxes:
        pos_frames = sorted(frame_boxes.keys())
        n_pick = min(pos_frames_n, len(pos_frames))
        pick = np.linspace(0, len(pos_frames) - 1, n_pick).round().astype(int)
        for idx in np.unique(pick):
            f = pos_frames[int(idx)]
            x = build_fn(clip.thermals, f, bg_zero, scale)
            hm, wh, off, mask = centernet.make_targets(frame_boxes[f])
            samples.append((x, hm, wh, off, mask))
    elif has_fp_only:
        valid = [f for f in range(len(clip.thermals)) if f not in ffc_set]
        if valid:
            n_fp = min(fp_frames_n, len(valid))
            pick_fp = np.linspace(0, len(valid) - 1, n_fp).round().astype(int)
            for idx in np.unique(pick_fp):
                f = valid[int(idx)]
                x = build_fn(clip.thermals, f, bg_zero, scale)
                hm, wh, off, mask = centernet.make_targets([])
                samples.append((x, hm, wh, off, mask))
    return samples


def main() -> None:
    """Extracts non-test CPTV frames, trains `ThermalCenterNet`, and saves."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cptv-dir", type=pathlib.Path, required=True)
    ap.add_argument("--test-tracks", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--max-train-clips", type=int, default=260000)
    ap.add_argument("--frames-per-clip", type=int, default=2)
    ap.add_argument("--fp-frames-per-clip", type=int, default=3)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument(
        "--temporal-5",
        action="store_true",
        help="Use 7-channel 5-frame temporal stack (t-4, t-2, t, t+2, t+4).",
    )
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    test_df = pd.read_parquet(args.test_tracks)
    if "test" in test_df.columns:
        test_df = test_df[test_df["test"]]
    test_clips = set(test_df["clip"].astype(int))
    test_devices = set(test_df["device"].dropna().astype(str))

    all_cptvs = sorted(args.cptv_dir.rglob("*.cptv"))
    train_paths: list[pathlib.Path] = []
    for p in all_cptvs:
        if not p.with_suffix(".txt").is_file():
            continue
        parts = p.stem.split("-")
        cid = int(parts[0]) if parts[0].isdigit() else -1
        if cid in test_clips:
            continue
        if any(d and d in p.stem for d in test_devices):
            continue
        train_paths.append(p)

    rng = np.random.default_rng(args.seed)
    rng.shuffle(train_paths)  # type: ignore[arg-type]
    train_paths = train_paths[: args.max_train_clips]
    print(
        f"Extracting frames from {len(train_paths)} strictly non-test clips "
        f"({args.workers} workers)...",
        flush=True,
    )

    t0 = time.perf_counter()
    xs, hms, whs, offs, masks = [], [], [], [], []
    jobs = [
        (
            str(p),
            args.frames_per_clip,
            args.fp_frames_per_clip,
            bool(args.temporal_5),
        )
        for p in train_paths
    ]
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i_clip, res in enumerate(
            ex.map(_extract_clip, jobs, chunksize=64), 1
        ):
            for x, hm, wh, off, mask in res:
                xs.append(x)
                hms.append(hm)
                whs.append(wh)
                offs.append(off)
                masks.append(mask)
            if i_clip % 20000 == 0 or i_clip == len(jobs):
                dt = time.perf_counter() - t0
                print(
                    f"  extracted {i_clip}/{len(jobs)} clips "
                    f"({len(xs)} frames, {i_clip / dt:.0f} clips/s, {dt:.0f}s)",
                    flush=True,
                )

    x_all = torch.from_numpy(np.stack(xs))
    hm_all = torch.from_numpy(np.stack(hms))
    wh_all = torch.from_numpy(np.stack(whs))
    off_all = torch.from_numpy(np.stack(offs))
    msk_all = torch.from_numpy(np.stack(masks))
    print(
        f"Prepared {len(x_all)} frames ({int(msk_all.sum().item())} boxes) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    dev = device_lib.default()
    in_ch = 7 if args.temporal_5 else 3
    model = centernet.ThermalCenterNet(base=args.base, in_channels=in_ch).to(
        dev
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_bf16 = dev == "cuda"

    ds = torch.utils.data.TensorDataset(x_all, hm_all, wh_all, off_all, msk_all)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=min(8, args.workers),
        pin_memory=use_bf16,
        drop_last=False,
    )

    t_train = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss, nb = 0.0, 0
        for xb, hmb, whb, offb, mskb in loader:
            xb = xb.to(dev, non_blocking=True)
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
                phm, pwh, poff = model(xb)
            loss, _ = centernet.centernet_loss(
                phm.float(), pwh.float(), poff.float(), hmb, whb, offb, mskb
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()
        print(
            f"  ep {ep:2d}/{args.epochs} | loss={tot_loss / nb:.4f} | "
            f"elapsed={time.perf_counter() - t_train:.1f}s",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    pt_path = args.out / "detector.pt"
    torch.save(
        {
            "model": model_cpu.state_dict(),
            "base": args.base,
            "in_channels": in_ch,
        },
        pt_path,
    )
    print(f"Saved {pt_path} ({pt_path.stat().st_size / 1e6:.2f} MB)")

    try:
        from safetensors.torch import save_file

        st_path = args.out / "detector.safetensors"
        save_file(model_cpu.state_dict(), str(st_path))
        print(f"Saved {st_path} ({st_path.stat().st_size / 1e6:.2f} MB)")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
