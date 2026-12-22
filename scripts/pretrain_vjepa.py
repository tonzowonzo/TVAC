"""Continued V-JEPA 2.1 SSL pretraining on a run's v3 thermal tubes.

Initialises from Meta's pretrained V-JEPA 2.1 weights (never from scratch)
and adapts the encoder to LWIR thermal track tubes via 3D multi-block masked
latent prediction with an EMA target encoder and narrow Transformer predictor.

Tubes of official-test tracks are refused via `vjepa_ssl.pretraining_rows`, so
nothing scored later is ever seen during SSL.

Writes to `--out`:
  - `config.json`: recorded hyperparameters (must match on resume).
  - `last.pt`: full resumable training state (encoder, target_encoder,
    predictor, optimiser, step).
  - `step_<N>.pt`: `{"ema_encoder": ..., "size": ..., "step": ...}` loadable
    directly by `scripts/train.py --backbone vjepa2.1 --backbone-checkpoint`.
  - `pretrain.log`: JSONL step log with smooth-L1 loss and EMA target std.

Usage:
  uv run python scripts/pretrain_vjepa.py --run runs/v8_L --out runs/v8_ssl
      --size large --steps 10000 --batch-size 16 --accumulate 4 --compile
"""

import argparse
import copy
import json
import pathlib
import time

import numpy as np
import pandas as pd
import torch

from tvac import device as device_lib
from tvac.data import ssl_shards
from tvac.models import augment
from tvac.models import ssl as ssl_lib
from tvac.models import vjepa
from tvac.models import vjepa_ssl

UNRECORDED = {
    "run",
    "shards",
    "out",
    "log_every",
    "save_every",
    "workers",
    "device",
    "compile",
    "no_grad_ckpt",
}


def _config_dict(args: argparse.Namespace) -> dict[str, object]:
    return {
        k: str(v) if isinstance(v, pathlib.Path) else v
        for k, v in vars(args).items()
        if k not in UNRECORDED
    }


def _save_ema(
    target_encoder: torch.nn.Module,
    size: str,
    step: int,
    out_dir: pathlib.Path,
) -> pathlib.Path:
    path = out_dir / f"step_{step}.pt"
    torch.save(
        {
            "ema_encoder": {
                k: v.detach().cpu()
                for k, v in target_encoder.state_dict().items()
            },
            "size": size,
            "step": step,
        },
        path,
    )
    return path


def _save_last(
    encoder: torch.nn.Module,
    target_encoder: torch.nn.Module,
    predictor: torch.nn.Module,
    opt: torch.optim.Optimizer,
    step: int,
    out_dir: pathlib.Path,
) -> None:
    tmp = out_dir / "last.pt.tmp"
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
        },
        tmp,
    )
    tmp.replace(out_dir / "last.pt")


def main() -> None:
    """Runs continued V-JEPA 2.1 masked latent prediction on thermal tubes."""
    ap = argparse.ArgumentParser(description=__doc__)
    src_group = ap.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--run", type=pathlib.Path, default=None)
    src_group.add_argument("--shards", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument(
        "--size", choices=sorted(vjepa.CHECKPOINTS), default="large"
    )
    ap.add_argument(
        "--init-checkpoint",
        type=pathlib.Path,
        default=None,
        help="Optional V-JEPA 2.1 checkpoint (defaults to Meta's official one)",
    )
    ap.add_argument("--res", type=int, default=vjepa.INPUT_RES)
    ap.add_argument("--mask-ratio", type=float, default=0.75)
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--pred-dim", type=int, default=384)
    ap.add_argument("--pred-depth", type=int, default=6)
    ap.add_argument("--pred-heads", type=int, default=6)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.04)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--ema-start", type=float, default=0.996)
    ap.add_argument("--ema-end", type=float, default=0.9995)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accumulate", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=device_lib.default())
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument(
        "--augment",
        action="store_true",
        help="Apply random H-flip, +-6 px spatial shift, and context-only "
        "radiometric jitter to prevent center-vignette shortcuts.",
    )
    ap.add_argument(
        "--fg-min-weight",
        type=float,
        default=0.0,
        help="Foreground+motion token loss floor in (0, 1] (0 disables).",
    )
    ap.add_argument(
        "--llrd",
        type=float,
        default=1.0,
        help="Layer-wise LR decay per ViT block (e.g. 0.80; 1.0 disables).",
    )
    ap.add_argument(
        "--stem-warmup",
        type=int,
        default=0,
        help="Steps to freeze ViT blocks while patch_embed + predictor adapt.",
    )
    ap.add_argument(
        "--future-mask-prob",
        type=float,
        default=0.0,
        help="Probability of causal future-frame masking per clip.",
    )
    ap.add_argument(
        "--byol-weight",
        type=float,
        default=0.0,
        help="Direct cross-time BYOL cosine predictor weight (0 disables).",
    )
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = _config_dict(args)
    cfg_path = args.out / "config.json"
    if cfg_path.exists():
        prev = json.loads(cfg_path.read_text())
        if prev != cfg:
            ap.error(
                f"{cfg_path} differs from current flags; use a new --out dir"
            )
    else:
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    amp_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    use_amp = dev.type == "cuda"

    if args.shards is not None:
        shard_ds = ssl_shards.ShardTubeDataset(args.shards, max_cached_shards=2)
        sampler = ssl_shards.ShardShuffleSampler(
            shard_ds, window_shards=2, seed=args.seed
        )
        loader: torch.utils.data.DataLoader[torch.Tensor] = (
            torch.utils.data.DataLoader(
                shard_ds,
                batch_size=min(args.batch_size, len(shard_ds)),
                sampler=sampler,
                drop_last=len(shard_ds) >= args.batch_size,
                num_workers=args.workers,
                pin_memory=dev.type == "cuda",
            )
        )
    else:
        assert args.run is not None
        tracks = pd.read_parquet(args.run / "tracks.parquet")
        tube_rows = np.load(args.run / "tube_rows.npy")
        vjepa_ssl.pretraining_rows(tracks, tube_rows)
        tubes = np.load(args.run / "tubes.npy", mmap_mode="r")
        lengths = np.load(args.run / "tube_len.npy")
        valid = np.flatnonzero(lengths > 0)
        if len(valid) < args.batch_size:
            ap.error(
                f"only {len(valid)} valid tubes, fewer than batch "
                f"{args.batch_size}"
            )

        ds = vjepa_ssl.TubeClips(tubes, lengths, valid)
        gen = torch.Generator().manual_seed(args.seed)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=args.workers,
            pin_memory=dev.type == "cuda",
            generator=gen,
        )

    encoder = vjepa.build_encoder(
        args.size, trainable=True, grad_checkpoint=not args.no_grad_ckpt
    )
    init_path = args.init_checkpoint or vjepa.checkpoint_path(args.size)
    vjepa.load_pretrained(encoder, init_path)
    target_encoder = copy.deepcopy(encoder).eval()
    for p in target_encoder.parameters():
        p.requires_grad_(False)

    use_byol = args.byol_weight > 0.0
    n_tubelets = (
        (augment.N_FRAMES // 2) // vjepa.TUBELET
        if use_byol
        else augment.N_FRAMES // vjepa.TUBELET
    )
    grid = args.res // vjepa.PATCH
    embed_dim = int(encoder.embed_dim)  # type: ignore[arg-type]
    predictor = vjepa_ssl.MaskedLatentPredictor(
        embed_dim=embed_dim,
        n_tubelets=n_tubelets,
        grid=grid,
        pred_dim=args.pred_dim,
        depth=args.pred_depth,
        num_heads=args.pred_heads,
    )
    clip_pred = vjepa_ssl.ClipPredictor(embed_dim).to(dev) if use_byol else None

    encoder = encoder.to(dev)
    target_encoder = target_encoder.to(dev)
    predictor = predictor.to(dev)

    blocks = getattr(encoder, "blocks", [])
    n_blocks = len(blocks)
    param_groups: list[dict[str, object]] = []
    block_groups: dict[int, list[torch.nn.Parameter]] = {
        i: [] for i in range(n_blocks)
    }
    stem_and_head: list[torch.nn.Parameter] = []
    for name, param in encoder.named_parameters():
        if name.startswith("blocks."):
            b_idx = int(name.split(".")[1])
            block_groups[b_idx].append(param)
        else:
            stem_and_head.append(param)
    if stem_and_head:
        param_groups.append(
            {
                "params": stem_and_head,
                "lr": args.lr,
                "lr_mult": 1.0,
                "is_block": False,
            }
        )
    for b_idx in range(n_blocks):
        if block_groups[b_idx]:
            mult = float(args.llrd ** (n_blocks - 1 - b_idx))
            param_groups.append(
                {
                    "params": block_groups[b_idx],
                    "lr": args.lr * mult,
                    "lr_mult": mult,
                    "is_block": True,
                }
            )
    head_extra = list(predictor.parameters()) + (
        list(clip_pred.parameters()) if clip_pred is not None else []
    )
    param_groups.append(
        {
            "params": head_extra,
            "lr": args.lr * 3.0,
            "lr_mult": 3.0,
            "is_block": False,
        }
    )
    opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    step = 0
    last_path = args.out / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=dev, weights_only=True)
        encoder.load_state_dict(state["encoder"])
        target_encoder.load_state_dict(state["target_encoder"])
        predictor.load_state_dict(state["predictor"])
        opt.load_state_dict(state["optimizer"])
        step = int(state["step"])
        print(f"Resumed continued V-JEPA SSL at step {step}/{args.steps}")

    run_enc = torch.compile(encoder) if args.compile else encoder
    run_tgt = torch.compile(target_encoder) if args.compile else target_encoder
    run_pred = torch.compile(predictor) if args.compile else predictor

    mask_gen = torch.Generator().manual_seed(args.seed + 1337 + step)
    it = iter(loader)
    t0 = time.time()
    log_path = args.out / "pretrain.log"

    while step < args.steps:
        lr_scale = vjepa_ssl.wsd(step, args.steps, args.warmup)
        in_stem_warmup = step < args.stem_warmup
        for pg in opt.param_groups:
            if in_stem_warmup and pg.get("is_block", False):
                pg["lr"] = 0.0
            else:
                pg["lr"] = args.lr * float(pg["lr_mult"]) * lr_scale
        opt.zero_grad(set_to_none=True)

        acc_loss = 0.0
        acc_std = 0.0
        for _ in range(args.accumulate):
            try:
                clips = next(it)
            except StopIteration:
                it = iter(loader)
                clips = next(it)
            if use_byol:
                assert clip_pred is not None
                v1_u8, v2_u8 = vjepa_ssl.sample_multiview_pair(
                    clips.to(dev, non_blocking=True)
                )
                v1 = vjepa.input_clips(v1_u8, args.res, dev).permute(
                    0, 2, 1, 3, 4
                )
                v2 = vjepa.input_clips(v2_u8, args.res, dev).permute(
                    0, 2, 1, 3, 4
                )
                ctx1, tgt1 = vjepa_ssl.sample_tubelet_masks(
                    len(v1),
                    n_tubelets,
                    grid,
                    mask_ratio=args.mask_ratio,
                    n_blocks=args.n_blocks,
                    generator=mask_gen,
                    device=dev,
                )
                ctx2, tgt2 = vjepa_ssl.sample_tubelet_masks(
                    len(v2),
                    n_tubelets,
                    grid,
                    mask_ratio=args.mask_ratio,
                    n_blocks=args.n_blocks,
                    generator=mask_gen,
                    device=dev,
                )
                w1 = (
                    vjepa_ssl.foreground_token_weights(
                        v1_u8,
                        n_tubelets,
                        grid,
                        min_weight=args.fg_min_weight,
                    )
                    if args.fg_min_weight > 0.0
                    else None
                )
                w2 = (
                    vjepa_ssl.foreground_token_weights(
                        v2_u8,
                        n_tubelets,
                        grid,
                        min_weight=args.fg_min_weight,
                    )
                    if args.fg_min_weight > 0.0
                    else None
                )
                with torch.autocast(
                    device_type=dev.type, dtype=amp_dtype, enabled=use_amp
                ):
                    loss, tgt_std, _ = vjepa_ssl.byol_vjepa_loss(
                        run_enc,
                        run_tgt,
                        run_pred,
                        clip_pred,
                        v1,
                        v2,
                        ctx1,
                        tgt1,
                        ctx2,
                        tgt2,
                        byol_weight=args.byol_weight,
                        w1=w1,
                        w2=w2,
                    )
            else:
                if args.augment:
                    x_f = clips.to(dev, non_blocking=True).float().div_(255.0)
                    x_ctx_f, x_tgt_f = ssl_lib.augment_thermal_pair(
                        x_f, flip_prob=0.5, shift_px=6
                    )
                    x_ctx_u8 = (x_ctx_f * 255.0).round().clamp_(0, 255).byte()
                    x_tgt_u8 = (x_tgt_f * 255.0).round().clamp_(0, 255).byte()
                    x = vjepa.input_clips(x_ctx_u8, args.res, dev).permute(
                        0, 2, 1, 3, 4
                    )
                    x_tgt = vjepa.input_clips(x_tgt_u8, args.res, dev).permute(
                        0, 2, 1, 3, 4
                    )
                    raw_for_w = x_tgt_u8
                else:
                    x = vjepa.input_clips(clips, args.res, dev).permute(
                        0, 2, 1, 3, 4
                    )
                    x_tgt = None
                    raw_for_w = clips.to(dev, non_blocking=True)
                tok_w = (
                    vjepa_ssl.foreground_token_weights(
                        raw_for_w,
                        n_tubelets,
                        grid,
                        min_weight=args.fg_min_weight,
                    )
                    if args.fg_min_weight > 0.0
                    else None
                )
                ctx_idx, tgt_idx = vjepa_ssl.sample_tubelet_masks(
                    len(x),
                    n_tubelets,
                    grid,
                    mask_ratio=args.mask_ratio,
                    n_blocks=args.n_blocks,
                    future_prob=args.future_mask_prob,
                    generator=mask_gen,
                    device=dev,
                )
                with torch.autocast(
                    device_type=dev.type, dtype=amp_dtype, enabled=use_amp
                ):
                    loss, tgt_std = vjepa_ssl.ssl_loss(
                        run_enc,
                        run_tgt,
                        run_pred,
                        x,
                        ctx_idx,
                        tgt_idx,
                        target_clips_bcthw=x_tgt,
                        token_weights=tok_w,
                    )
            (loss / args.accumulate).backward()
            acc_loss += float(loss.detach()) / args.accumulate
            acc_std += float(tgt_std.detach()) / args.accumulate

        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + head_extra,
            args.clip_grad,
        )
        opt.step()

        decay = vjepa_ssl.ema_decay(
            step, args.steps, args.ema_start, args.ema_end
        )
        with torch.no_grad():
            torch._foreach_lerp_(
                list(target_encoder.parameters()),
                [p.detach() for p in encoder.parameters()],
                1.0 - decay,
            )
        step += 1

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            rec = {
                "step": step,
                "loss": round(acc_loss, 5),
                "target_std": round(acc_std, 4),
                "lr": round(opt.param_groups[0]["lr"], 8),
                "ema_decay": round(decay, 6),
                "elapsed_s": round(time.time() - t0, 1),
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {step}/{args.steps}] loss={rec['loss']:.4f} "
                f"tgt_std={rec['target_std']:.3f} lr={rec['lr']:.2e}",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            _save_last(encoder, target_encoder, predictor, opt, step, args.out)
            saved = _save_ema(target_encoder, args.size, step, args.out)
            print(f"Saved EMA checkpoint -> {saved}", flush=True)


if __name__ == "__main__":
    main()
