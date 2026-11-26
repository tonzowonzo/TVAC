"""Pretrains a LeVJEPA encoder on a run's v3 training tubes, without labels.

Writes to `--out`: `config.json`, the settings, which a re-run must match;
`last.pt`, the full state, which a re-run resumes from; `step_<N>.pt`, the
EMA encoder every `--save-every` steps and at the end, for `train.py
--backbone levjepa`; and `pretrain.log`, one JSON line per logged step, with
the held-out tubes' loss terms and the EMA encoder's readout spread on them
(a spread falling towards 0 means collapse).

Tubes of official-test tracks are refused, so nothing scored later is seen.

Usage:
  python scripts/pretrain_levjepa.py --run runs/v6 --out runs/levjepa_a
  python scripts/pretrain_levjepa.py --run runs/v6 --out runs/levjepa_b \
      --keep 0.25 --local-scale 0.1 0.5
"""

import argparse
import json
import pathlib
import time
import zlib

import numpy as np
import pandas as pd
import torch

from tvac import device as device_lib
from tvac.models import augment
from tvac.models import ema as ema_lib
from tvac.models import levjepa
from tvac.models import pretrain

# Settings that do not change what a run trains, so a resume may change them.
UNRECORDED = {
    "run", "out", "log_every", "eval_every", "save_every", "workers", "device",
    "compile", "checkpointing",
}  # fmt: skip
# SIGReg grows with the batch; --lam is its weight at LeVJEPA's default batch.
SIGREG_BATCH = 64


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses the command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--size", choices=sorted(levjepa.SIZES), default="base")
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--weight-decay", type=float, default=0.04)
    ap.add_argument("--warmup", type=int, default=5000)
    ap.add_argument("--decay-frac", type=float, default=0.1)
    ap.add_argument(
        "--lam",
        type=float,
        default=0.06,
        help=f"SIGReg weight at batch {SIGREG_BATCH}, scaled by {SIGREG_BATCH} "
        "/ --batch-size, since the SIGReg statistic grows with the batch",
    )
    ap.add_argument(
        "--keep",
        type=float,
        default=0.05,
        help="share of each view's patch tokens the encoder sees",
    )
    ap.add_argument("--num-local", type=int, default=4)
    ap.add_argument("--global-scale", type=float, nargs=2, default=(0.8, 1.0))
    ap.add_argument("--local-scale", type=float, nargs=2, default=(0.02, 0.4))
    ap.add_argument(
        "--ema",
        type=float,
        default=0.9998,
        help="EMA decay, constant from the first step (lower it for short "
        "smoke runs)",
    )
    ap.add_argument(
        "--holdout",
        type=int,
        default=1024,
        help="tubes kept out of training to watch for collapse (0: none)",
    )
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--device",
        default=device_lib.default(),
        help="torch device (default: cuda, else mps, else cpu)",
    )
    ap.add_argument("--compile", action="store_true")
    ap.add_argument(
        "--checkpointing",
        action="store_true",
        help="recompute encoder activations in the backward pass (less memory)",
    )
    return ap.parse_args(argv)


def config(args: argparse.Namespace) -> dict:
    """The settings a run is defined by; a resume must match them."""
    return {
        k: list(v) if isinstance(v, tuple) else v
        for k, v in vars(args).items()
        if k not in UNRECORDED
    } | {"run": str(args.run.resolve())}


def param_groups(modules: list[torch.nn.Module], weight_decay: float) -> list:
    """AdamW groups: no weight decay on biases, norms and other vectors."""
    params = [p for m in modules for p in m.parameters()]
    return [
        {"params": [p for p in params if p.ndim >= 2]},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]


def ema_state(encoder: torch.nn.Module, ema: ema_lib.Ema) -> dict:
    """The encoder's state dict with the EMA weights."""
    names = {id(p): n for n, p in encoder.named_parameters()}
    return {
        names[id(p)]: s.detach().cpu()
        for p, s in zip(ema.params, ema.shadow, strict=True)
    }


def holdout_clips(
    tubes: np.ndarray, lengths: np.ndarray, index: np.ndarray, batch_size: int
) -> torch.Tensor:
    """uint8 (n, N_FRAMES, 3, CROP, CROP) evenly spaced frames per tube.

    Only whole batches of `batch_size` (or one batch, if fewer tubes) are
    kept, since the SIGReg statistic depends on the batch size.
    """
    keep = len(index) // batch_size * batch_size or len(index)
    clips = []
    for i in index[:keep]:
        n = int(lengths[i])
        pos = np.linspace(0, n - 1, augment.N_FRAMES).round().astype(int)
        clips.append(pretrain.centre(np.asarray(tubes[i, :n])[pos]))
    return torch.from_numpy(np.stack(clips))


@torch.no_grad()
def holdout_stats(
    encoder: torch.nn.Module,
    ema: ema_lib.Ema,
    projector: torch.nn.Module,
    sigreg: torch.nn.Module,
    views: pretrain.ThermalViews,
    clips: torch.Tensor,
    keeps: tuple[int, int],
    lam: float,
    batch_size: int,
    seed: int,
) -> dict:
    """Held-out loss terms and EMA readout spread, with fixed random draws.

    The loss terms come from the trained encoder (projector in eval mode),
    so they compare with the training ones; the spread comes from the EMA
    encoder, which is what the snapshots hold.
    """
    device = next(encoder.parameters()).device
    accelerated = device.type != "cpu"
    inv, sig, reads = [], [], []
    with torch.random.fork_rng(
        devices=[device] if accelerated else [],
        device_type=device.type if accelerated else None,
    ):
        torch.manual_seed(seed)
        for lo in range(0, len(clips), batch_size):
            g, loc = views(clips[lo : lo + batch_size].to(device))
            parts = pretrain.loss(
                encoder, projector, sigreg, g, loc, *keeps, lam
            )
            inv.append(parts.invariance.item())
            sig.append(parts.sigreg.item())
            with ema.swapped():
                read, _, _ = encoder(g, keep_per_frame=keeps[0], iid=True)
            reads.append(read.float())
    return {
        "hold_inv": float(np.mean(inv)),
        "hold_sig": float(np.mean(sig)),
        "hold_readout_std": torch.cat(reads).std(0).mean().item(),
    }


def main(argv: list[str] | None = None) -> None:
    """Runs or resumes pretraining."""
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    tracks = pd.read_parquet(args.run / "tracks.parquet")
    rows = pretrain.pretraining_rows(
        tracks, np.load(args.run / "tube_rows.npy")
    )
    lengths = np.load(args.run / "tube_len.npy")
    tubes = np.load(args.run / "tubes.npy", mmap_mode="r")
    usable = np.flatnonzero(lengths > 0)
    rng = np.random.default_rng(args.seed)
    n_hold = min(args.holdout, len(usable) // 10)
    hold = np.sort(rng.choice(usable, n_hold, replace=False))
    train_index = np.setdiff1d(usable, hold)
    print(f"{len(rows)} tubes: {len(train_index)} train, {n_hold} held out")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = config(args)
    cfg_file = args.out / "config.json"
    if cfg_file.exists() and json.loads(cfg_file.read_text()) != cfg:
        raise SystemExit(
            f"{args.out} holds a run with other settings; use another --out"
        )
    cfg_file.write_text(json.dumps(cfg, indent=1) + "\n")

    view_cfg = pretrain.Views(
        num_local=args.num_local,
        global_scale=tuple(args.global_scale),
        local_scale=tuple(args.local_scale),
    )
    keeps = (
        pretrain.keep_tokens(args.keep, view_cfg.global_size),
        pretrain.keep_tokens(args.keep, view_cfg.local_size),
    )
    encoder = levjepa.build_encoder(
        args.size, checkpointing=args.checkpointing
    ).to(device)
    projector = levjepa.build_projector(encoder.embed_dim).to(device)
    sigreg = levjepa.build_sigreg().to(device)
    views = pretrain.ThermalViews(view_cfg).to(device)
    opt = torch.optim.AdamW(
        param_groups([encoder, projector], args.weight_decay),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    ema = ema_lib.Ema(encoder.parameters(), args.ema, warmup=False)
    lam = args.lam * SIGREG_BATCH / args.batch_size

    step = 0
    last = args.out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise SystemExit(
                f"{last} was written with other settings; use another --out"
            )
        encoder.load_state_dict(state["encoder"])
        projector.load_state_dict(state["projector"])
        opt.load_state_dict(state["optimizer"])
        names = {id(p): n for n, p in encoder.named_parameters()}
        with torch.no_grad():
            for p, s in zip(ema.params, ema.shadow, strict=True):
                s.copy_(state["ema_encoder"][names[id(p)]])
        step = state["step"]
        print(f"resumed at step {step}")
    if step >= args.steps:
        print(f"already done at step {step}")
        return
    # Draws after a resume differ from an uninterrupted run's, not repeat it.
    draw_seed = zlib.crc32(f"{args.seed}:{step}".encode())
    torch.manual_seed(draw_seed)

    hold_clips = (
        holdout_clips(tubes, lengths, hold, args.batch_size) if n_hold else None
    )
    run_encoder = torch.compile(encoder) if args.compile else encoder
    sampler = torch.utils.data.RandomSampler(
        train_index,
        replacement=True,
        num_samples=(args.steps - step) * args.batch_size,
        generator=torch.Generator().manual_seed(draw_seed),
    )
    loader = torch.utils.data.DataLoader(
        pretrain.TubeClips(tubes, lengths, train_index),
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        generator=torch.Generator().manual_seed(draw_seed + 1),
    )
    autocast = torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type != "cpu"
    )
    params = [p for g in opt.param_groups for p in g["params"]]

    def save_state() -> None:
        torch.save(
            {
                "encoder": encoder.state_dict(),
                "projector": projector.state_dict(),
                "optimizer": opt.state_dict(),
                "ema_encoder": ema_state(encoder, ema),
                "step": step,
                "config": cfg,
            },
            str(last) + ".tmp",
        )
        pathlib.Path(str(last) + ".tmp").replace(last)

    def save_snapshot() -> None:
        dst = args.out / f"step_{step}.pt"
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(
            {
                "ema_encoder": ema_state(encoder, ema),
                "step": step,
                "config": cfg,
            },
            tmp,
        )
        tmp.replace(dst)

    encoder.train()
    projector.train()
    tick, seen = time.time(), 0
    with open(args.out / "pretrain.log", "a") as log:
        for clips in loader:
            for g in opt.param_groups:
                g["lr"] = args.lr * pretrain.wsd(
                    step, args.steps, args.warmup, decay_frac=args.decay_frac
                )
            clips = clips.to(device, non_blocking=True)
            with autocast:
                g_view, l_views = views(clips)
                parts = pretrain.loss(
                    run_encoder,
                    projector,
                    sigreg,
                    g_view,
                    l_views,
                    *keeps,
                    lam,
                )
            opt.zero_grad(set_to_none=True)
            parts.total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            ema.update(step)
            step += 1
            seen += len(clips)
            record = {}
            if step % args.log_every == 0 or step == args.steps:
                now = time.time()
                record = {
                    "step": step,
                    "loss": parts.total.item(),
                    "inv": parts.invariance.item(),
                    "sig": parts.sigreg.item(),
                    "lr": opt.param_groups[0]["lr"],
                    "clips_per_s": seen / (now - tick),
                }
                tick, seen = now, 0
            evaluate = step % args.eval_every == 0 or step == args.steps
            if evaluate and hold_clips is not None:
                encoder.eval()
                projector.eval()
                with autocast:
                    record |= {"step": step} | holdout_stats(
                        encoder,
                        ema,
                        projector,
                        sigreg,
                        views,
                        hold_clips,
                        keeps,
                        lam,
                        args.batch_size,
                        args.seed,
                    )
                encoder.train()
                projector.train()
            if record:
                print(json.dumps(record), file=log, flush=True)
            if step % args.save_every == 0 or step == args.steps:
                save_snapshot()
                save_state()
    print(f"done at step {step}; EMA encoder in {args.out}/step_{step}.pt")


if __name__ == "__main__":
    main()
