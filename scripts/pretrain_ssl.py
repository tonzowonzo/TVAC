"""Pretrain ThermalJEPA (v9 Pillar 1) on packed leak-free `.npz` tube shards.

Supports single-GPU RTX 3090 (bf16 + gradient accumulation), Apple Silicon MPS
(local smoke tests), exact checkpoint resume (`last.pt`), collapse telemetry
(`target_std`, `eff_rank`), and periodic EMA encoder snapshots
(`ema_step_<N>.pt`).

Usage:
  uv run python scripts/pretrain_ssl.py
      --shards runs/ssl_shards
      --out runs/v9_ssl_pilot
      --size small --steps 10000 --batch-size 64 --accumulate 4
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import time

import torch
from torch.utils.data import DataLoader

from tvac import device as device_lib
from tvac.data import ssl_shards
from tvac.models import ssl as ssl_lib
from tvac.models import vjepa_ssl


def _save_last(
    model: ssl_lib.ThermalJEPA,
    opt: torch.optim.Optimizer,
    step: int,
    size: str,
    patch_hw: int,
    out_dir: pathlib.Path,
) -> None:
    tmp = out_dir / "last.pt.tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "size": size,
            "patch_hw": patch_hw,
        },
        tmp,
    )
    tmp.replace(out_dir / "last.pt")


def _save_ema(
    model: ssl_lib.ThermalJEPA,
    size: str,
    patch_hw: int,
    step: int,
    out_dir: pathlib.Path,
) -> pathlib.Path:
    path = out_dir / f"ema_step_{step}.pt"
    torch.save(
        {
            "ema_encoder": {
                k: v.detach().cpu()
                for k, v in model.target_encoder.state_dict().items()
            },
            "size": size,
            "patch_hw": patch_hw,
            "step": step,
        },
        path,
    )
    return path


def main() -> None:
    """Runs ThermalJEPA SSL pretraining over packed `.npz` shards."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument(
        "--size", choices=sorted(ssl_lib.SSL_CONFIGS), default="small"
    )
    ap.add_argument(
        "--patch-hw",
        type=int,
        default=8,
        help="Spatial patch size dividing 48 (e.g. 8 -> 6x6, 6 -> 8x8).",
    )
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--accumulate", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--mask-ratio", type=float, default=0.75)
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--context-loss-weight", type=float, default=0.25)
    ap.add_argument("--sigreg-weight", type=float, default=0.1)
    ap.add_argument("--ema-start", type=float, default=0.996)
    ap.add_argument("--ema-end", type=float, default=0.9995)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device(args.device or device_lib.default())
    args.out.mkdir(parents=True, exist_ok=True)

    ds = ssl_shards.ShardTubeDataset(args.shards, max_cached_shards=2)
    sampler = ssl_shards.ShardShuffleSampler(
        ds, window_shards=2, seed=args.seed
    )
    loader = DataLoader(
        ds,
        batch_size=min(args.batch_size, len(ds)),
        sampler=sampler,
        num_workers=args.workers,
        drop_last=len(ds) >= args.batch_size,
        pin_memory=dev.type == "cuda",
    )

    base_cfg = ssl_lib.SSL_CONFIGS[args.size]
    if base_cfg.side % args.patch_hw != 0:
        ap.error(f"--patch-hw {args.patch_hw} must divide {base_cfg.side}")
    cfg = dataclasses.replace(base_cfg, patch_hw=args.patch_hw)
    model = ssl_lib.ThermalJEPA(
        cfg,
        context_loss_weight=args.context_loss_weight,
        sigreg_weight=args.sigreg_weight,
    ).to(dev)
    params = [
        p
        for p in (
            list(model.context_encoder.parameters())
            + list(model.predictor.parameters())
        )
        if p.requires_grad
    ]
    opt = torch.optim.AdamW(
        params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    start_step = 0
    last_ckpt = args.out / "last.pt"
    if last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=dev, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        print(f"Resumed from {last_ckpt} at step {start_step}")

    (args.out / "config.json").write_text(
        json.dumps(
            {
                "size": args.size,
                "patch_hw": cfg.patch_hw,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "accumulate": args.accumulate,
                "lr": args.lr,
                "mask_ratio": args.mask_ratio,
                "context_loss_weight": args.context_loss_weight,
                "sigreg_weight": args.sigreg_weight,
                "total_tracks": len(ds),
            },
            indent=2,
        )
    )

    use_bf16 = args.bf16 and dev.type == "cuda"
    log_path = args.out / "pretrain.log"
    data_iter = iter(loader)
    t0 = time.monotonic()
    tracks_seen = 0

    for step in range(start_step + 1, args.steps + 1):
        lr_scale = vjepa_ssl.wsd(step - 1, args.steps, max(1, args.warmup))
        cur_lr = args.lr * lr_scale
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        acc_pred = 0.0
        acc_ctx = 0.0
        acc_sigreg = 0.0
        last_std = 0.0
        last_rank = 0.0

        for _ in range(args.accumulate):
            try:
                batch_u8 = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch_u8 = next(data_iter)
            x_raw = batch_u8.to(dev, dtype=torch.float32).div_(255.0)
            x_ctx, x_tgt = ssl_lib.augment_thermal_pair(x_raw)
            tracks_seen += int(x_raw.shape[0])

            with torch.autocast(
                device_type=dev.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                out = model(
                    x_ctx,
                    x_target=x_tgt,
                    mask_ratio=args.mask_ratio,
                    n_blocks=args.n_blocks,
                )
                scaled_loss = out.loss / args.accumulate

            if not torch.isfinite(scaled_loss):
                raise RuntimeError(
                    f"Non-finite SSL loss at step {step}: {out.loss.item()}"
                )
            scaled_loss.backward()
            acc_loss += float(out.loss.item()) / args.accumulate
            acc_pred += float(out.pred_loss.item()) / args.accumulate
            acc_ctx += float(out.context_loss.item()) / args.accumulate
            acc_sigreg += float(out.sigreg_loss.item()) / args.accumulate
            last_std = out.target_std
            last_rank = out.eff_rank

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step()

        ema_m = vjepa_ssl.ema_decay(
            step - 1, args.steps, start=args.ema_start, end=args.ema_end
        )
        model.update_ema(ema_m)

        if (
            step % args.log_every == 0
            or step == args.steps
            or step == start_step + 1
        ):
            elapsed = max(1e-6, time.monotonic() - t0)
            rec = {
                "step": step,
                "loss": round(acc_loss, 5),
                "pred_loss": round(acc_pred, 5),
                "context_loss": round(acc_ctx, 5),
                "sigreg_loss": round(acc_sigreg, 5),
                "target_std": round(last_std, 4),
                "eff_rank": round(last_rank, 2),
                "lr": round(cur_lr, 7),
                "ema_m": round(ema_m, 6),
                "tracks_per_sec": round(tracks_seen / elapsed, 1),
            }
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec))

        if step % args.save_every == 0 or step == args.steps:
            _save_last(model, opt, step, args.size, cfg.patch_hw, args.out)
            _save_ema(model, args.size, cfg.patch_hw, step, args.out)


if __name__ == "__main__":
    main()
