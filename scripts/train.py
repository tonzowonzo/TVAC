"""Runs one training phase (one epoch) and scores it on validation.

Phases: `lp1` trains the head on frozen tokens (flat learning rate); `ft1`
starts from lp1's head and also fine-tunes the top encoder blocks; `ftN`
resumes ft(N-1) mid-way through the cosine schedule. Continue to the next
ft phase only while the validation score still rises by at least 0.005.

Usage:
  python scripts/train.py --run runs/b --val frozen-b --phase lp1
  python scripts/train.py --run runs/b --val frozen-b --phase ft1
"""

import argparse
import json
import pathlib

import numpy as np
import pandas as pd
import torch

from tvac.data import classes
from tvac.data import splits
from tvac.evaluation import metrics
from tvac.models import augment
from tvac.models import head as head_lib
from tvac.models import infer
from tvac.models import train
from tvac.models import vjepa

MIN_VAL_TRACKS = 30
PHASES = ("lp1",)


def _val_mask(tracks: pd.DataFrame, rows: np.ndarray, val: str) -> np.ndarray:
    pool = tracks.iloc[rows]
    if val.startswith("frozen-"):
        keys = splits.frozen_val_tracks(val.removeprefix("frozen-"))
        pairs = zip(pool["clip"], pool["track"], strict=True)
        return np.array([p in keys for p in pairs])
    return splits.balanced_val_split(pool) == "val"


def main() -> None:
    """Trains one phase."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--phase", required=True)
    ap.add_argument(
        "--val", default="balanced", help="frozen-v2|frozen-b|balanced"
    )
    ap.add_argument("--size", default="base")
    ap.add_argument("--max-steps", type=int, help="cap steps (smoke)")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = train.TrainConfig()
    tracks = pd.read_parquet(args.run / "tracks.parquet")
    rows = np.load(args.run / "tube_rows.npy")
    lengths = np.load(args.run / "tube_len.npy")
    tubes = np.load(args.run / "tubes.npy", mmap_mode="r")
    labels = tracks["label"].map(classes.CLASSES.index).to_numpy()[rows]
    sites = tracks["site"].to_numpy()[rows]
    is_val = _val_mask(tracks, rows, args.val)
    tr = np.where(~is_val & (lengths > 0))[0]
    va = np.where(is_val & (lengths > 0))[0]

    if args.phase not in PHASES and not args.phase.startswith("ft"):
        ap.error(f"unknown phase {args.phase}")
    fine_tune = args.phase.startswith("ft")
    epoch = int(args.phase[2:])
    encoder = vjepa.build_encoder(args.size, trainable=fine_tune)
    if args.size == "base":
        vjepa.load_pretrained(encoder, vjepa.checkpoint_path())
    n_tokens = augment.N_FRAMES // vjepa.TUBELET * (cfg.res // 32) ** 2
    head = head_lib.TokenHead(len(classes.CLASSES), n_tokens, encoder.embed_dim)
    encoder, head = encoder.to(device), head.to(device)
    if args.phase == "ft1":
        train.load_for_inference(str(args.run / "lp1.pt"), encoder, head)
    state = train.make_state(encoder, head, cfg, fine_tune)
    if fine_tune and epoch >= 2:
        train.load(str(args.run / f"ft{epoch - 1}.pt"), encoder, head, state)

    ds = train.TubeDataset(tubes, lengths, labels, tr, True)
    sampler = torch.utils.data.WeightedRandomSampler(
        train.sampling_weights(labels[tr], sites[tr]), len(tr), replacement=True
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
    )
    steps_epoch = len(loader) // cfg.accumulate
    total = (
        None
        if args.phase.startswith("lp")
        else steps_epoch * cfg.planned_epochs
    )
    steps = min(steps_epoch, args.max_steps or steps_epoch)
    loss_fn = train.make_loss(cfg, labels[tr], len(classes.CLASSES)).to(device)
    with open(args.run / f"{args.phase}.log", "a") as log:

        def report(step: int, loss: float) -> None:
            if step % 50 == 0 or args.max_steps:
                print(
                    f"[{args.phase}] step {step} loss {loss:.3f}",
                    file=log,
                    flush=True,
                )

        train.train_steps(
            encoder,
            head,
            loader,
            state,
            cfg,
            loss_fn,
            n_steps=steps,
            total_steps=total,
            on_step=report,
        )
        train.save(str(args.run / f"{args.phase}.pt"), encoder, head, state)

        side = augment.CROP
        val_crops = np.zeros((len(va), augment.N_FRAMES, side, side), np.uint8)
        for j, i in enumerate(va):
            val_crops[j] = augment.eval_view(tubes[i], int(lengths[i])).numpy()
        with state.ema.swapped():
            p = infer.predict_proba(encoder, head, val_crops, res=cfg.res)
        y = labels[va]
        found, counts = np.unique(y, return_counts=True)
        score = metrics.mean_recall(
            y, p.argmax(1), classes=found[counts >= MIN_VAL_TRACKS]
        )
        np.savez(args.run / f"{args.phase}_val_probs.npz", P=p, rows=rows[va])
        result = {"phase": args.phase, "steps": steps, "val_mean_recall": score}
        print(json.dumps(result), file=log, flush=True)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
