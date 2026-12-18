"""Distill V-JEPA Teacher Tracker into 2 ms 5-Frame Temporal ThermalCenterNet.

Runs the trained `V-JEPA 2.1 + VJEPASkipDecoder` teacher over strictly non-test
CPTV clips to generate clean whole-animal pseudo-GT boxes (while preserving
zero-box targets on pure `false-positive`/`water` clips), trains the fast
7-channel 5-frame Temporal `ThermalCenterNet` edge student, and exports
`detector.pt`, `detector.safetensors`, and dynamic-batch `detector.onnx`.
"""

from __future__ import annotations

import argparse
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
from tvac.detect import vjepa_teacher
from tvac.models import classify

NON_ANIMAL = metrics.NON_ANIMAL_TAGS


def _list_non_test_clips(
    cptv_dir: pathlib.Path,
    test_tracks: pathlib.Path,
    max_clips: int,
    seed: int,
) -> list[pathlib.Path]:
    test_df = pd.read_parquet(test_tracks, columns=["clip", "device", "test"])
    if "test" in test_df.columns:
        test_df = test_df[test_df["test"]]
    test_clips = set(test_df["clip"].astype(int))
    test_devs = set(test_df["device"].dropna().astype(str))
    paths = [
        p
        for p in sorted(cptv_dir.rglob("*.cptv"))
        if p.with_suffix(".txt").is_file()
        and (
            int(p.stem.split("-")[0]) if p.stem.split("-")[0].isdigit() else -1
        )
        not in test_clips
        and not any(d and d in p.stem for d in test_devs)
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(paths)  # type: ignore[arg-type]
    return paths[:max_clips]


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
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--export-onnx", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    dev = device_lib.default()
    use_bf16 = dev == "cuda"

    loaded = classify.load_model(args.vjepa_ckpt, device=dev)
    enc: torch.nn.Module = loaded.encoder.eval()
    if args.compile and dev == "cuda":
        enc = torch.compile(enc)  # type: ignore[assignment]
    dec = vjepa_teacher.load_vjepa_skip_decoder(
        args.teacher_decoder, device=dev
    )

    paths = _list_non_test_clips(
        args.cptv_dir, args.test_tracks, args.max_clips, args.seed
    )
    print(
        f"Distilling V-JEPA Teacher Tracker over {len(paths)} non-test clips "
        f"(dev={dev}, bf16={use_bf16})...",
        flush=True,
    )

    xs: list[np.ndarray] = []
    hms: list[np.ndarray] = []
    whs: list[np.ndarray] = []
    offs: list[np.ndarray] = []
    masks: list[np.ndarray] = []

    for i_clip, p in enumerate(paths, 1):
        try:
            clip = cptv.read_clip(p)
        except Exception:
            continue
        if len(clip.thermals) < 6 or clip.thermals.shape[1:] != (120, 160):
            continue
        scale = thermal.kelvin_scale(clip.thermals[0])
        bg = crops.clip_background(clip.thermals, clip.ffc_frames)
        bg_zero = bg - float(np.median(bg))
        ffc_set = {int(i) for i in clip.ffc_frames}

        has_animal_gt = False
        has_fp_only = True
        for tr in clip.tracks:
            if tr.human_tags and any(
                t.lower() not in NON_ANIMAL for t in tr.human_tags
            ):
                has_animal_gt = True
                has_fp_only = False

        if has_animal_gt:
            teacher_tracks = vjepa_teacher.detect_clip_with_vjepa_teacher(
                clip,
                enc,
                dec,
                dev,
                res=loaded.res,
                use_bf16=use_bf16,
            )
            fboxes: dict[int, list[tuple[float, float, float, float]]] = {}
            for tr in teacher_tracks:
                for r in tr.regions:
                    f = int(r[4])
                    if 0 <= f < len(clip.thermals) and f not in ffc_set:
                        fboxes.setdefault(f, []).append(
                            (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                        )
            # Fall back to human .txt boxes if teacher emitted nothing.
            if not fboxes:
                for tr in clip.tracks:
                    if tr.human_tags and any(
                        t.lower() not in NON_ANIMAL for t in tr.human_tags
                    ):
                        for r in tr.regions:
                            f = int(r[4])
                            if 0 <= f < len(clip.thermals) and f not in ffc_set:
                                fboxes.setdefault(f, []).append(
                                    (
                                        float(r[0]),
                                        float(r[1]),
                                        float(r[2]),
                                        float(r[3]),
                                    )
                                )
            if fboxes:
                pos_f = sorted(fboxes)
                n_pick = min(args.frames_per_clip, len(pos_f))
                pick = (
                    np.linspace(0, len(pos_f) - 1, n_pick).round().astype(int)
                )
                for idx in np.unique(pick):
                    f = pos_f[int(idx)]
                    x = centernet.build_temporal_frame_tensor(
                        clip.thermals, f, bg_zero, scale
                    )
                    hm, wh, off, msk = centernet.make_targets(fboxes[f])
                    xs.append(x)
                    hms.append(hm)
                    whs.append(wh)
                    offs.append(off)
                    masks.append(msk)
        elif has_fp_only:
            valid = [f for f in range(len(clip.thermals)) if f not in ffc_set]
            if valid:
                n_fp = min(args.fp_frames_per_clip, len(valid))
                pick = np.linspace(0, len(valid) - 1, n_fp).round().astype(int)
                for idx in np.unique(pick):
                    f = valid[int(idx)]
                    x = centernet.build_temporal_frame_tensor(
                        clip.thermals, f, bg_zero, scale
                    )
                    hm, wh, off, msk = centernet.make_targets([])
                    xs.append(x)
                    hms.append(hm)
                    whs.append(wh)
                    offs.append(off)
                    masks.append(msk)

        if i_clip % 2000 == 0 or i_clip == len(paths):
            dt = time.perf_counter() - t0
            print(
                f"  teacher-labelled {i_clip}/{len(paths)} clips "
                f"({len(xs)} frames, {i_clip / max(dt, 1e-3):.1f} clips/s, "
                f"{dt:.0f}s)",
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

    args.out.mkdir(parents=True, exist_ok=True)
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
