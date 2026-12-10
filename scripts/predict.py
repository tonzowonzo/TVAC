"""Class probabilities for the test tracks of one run, from EMA weights.

Usage: python scripts/predict.py --run runs/b --checkpoint ft2 --split both
"""

import argparse
import pathlib

import numpy as np
import pandas as pd
import torch

from tvac import device as device_lib
from tvac.data import splits
from tvac.features import physics
from tvac.models import augment
from tvac.models import backbone
from tvac.models import head as head_lib
from tvac.models import infer
from tvac.models import train
from tvac.models import vjepa

CHUNK = 4096


def main() -> None:
    """Writes `<checkpoint>_test_probs.npz` with P and rows."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument(
        "--split", choices=["official", "ours", "both"], default="both"
    )
    ap.add_argument(
        "--device",
        default=device_lib.default(),
        help="torch device (default: cuda, else mps, else cpu)",
    )
    ap.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile the encoder and head for faster GPU inference",
    )
    args = ap.parse_args()

    device = args.device
    cfg = train.TrainConfig()
    tracks = pd.read_parquet(args.run / "tracks.parquet")
    matched = np.load(args.run / "matched.npy")
    crops = np.load(args.run / "crops.npy", mmap_mode="r")
    val_file = args.run / f"{args.checkpoint}_val_probs.npz"
    recorded = ()
    if val_file.exists():
        with np.load(val_file) as z:
            inputs = str(z["inputs"]) if "inputs" in z else "grey"
            recorded = physics.recorded_token_columns(z)
        if crops.ndim != (5 if inputs == "v3" else 4):
            ap.error(
                f"crops.npy has shape {crops.shape}; {args.checkpoint} "
                f"was trained on {inputs} inputs"
            )
    rows = splits.test_rows(tracks, args.split)
    rows = rows[matched[rows]]
    ckpt = torch.load(
        args.run / f"{args.checkpoint}.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    ckpt_head = ckpt["head"]
    try:
        encoder = backbone.from_checkpoint(ckpt)
    except ValueError as e:
        ap.error(f"{args.checkpoint}: {e}")
    n_tokens = ckpt_head["pos"].shape[1]
    pools = [
        p
        for p in vjepa.POOLING
        if vjepa.n_cells(augment.N_FRAMES, cfg.res, p) == n_tokens
    ]
    if not pools:
        ap.error(
            f"{args.checkpoint} has {n_tokens} tokens; no pooling layout fits"
        )
    pool = pools[0]
    phys = None
    if "phys_center" in ckpt_head:
        if not val_file.exists():
            ap.error(
                f"{val_file.name} is required to verify physics token "
                f"features for {args.checkpoint}"
            )
        feats = pd.read_parquet(args.run / "physics.parquet")
        n_ckpt_phys = int(ckpt_head["phys_center"].shape[0])
        expected_cols = physics.token_columns_by_count(n_ckpt_phys)
        cols = list(expected_cols)
        if recorded != expected_cols:
            ap.error(
                f"{args.checkpoint} was trained on another physics token "
                f"feature set ({n_ckpt_phys} features); retrain it"
            )
        if len(feats) != len(tracks):
            ap.error("physics.parquet does not match the track table")
        if any(c not in feats for c in cols):
            ap.error("physics.parquet is missing required physics columns")
        phys = feats[cols].to_numpy(np.float32)
    n_layers = (
        int(ckpt_head["layer_logits"].shape[0])
        if "layer_logits" in ckpt_head
        else 1
    )
    n_classes = int(ckpt_head["head.2.weight"].shape[0])
    head = head_lib.TokenHead(
        n_classes,
        n_tokens,
        encoder.embed_dim,
        n_physics=0 if phys is None else phys.shape[1],
        n_layers=n_layers,
    )
    train.load_for_inference(
        str(args.run / f"{args.checkpoint}.pt"), encoder, head
    )
    encoder, head = encoder.to(device), head.to(device)
    if args.compile:
        encoder = torch.compile(encoder)
        head = torch.compile(head)
    if len(rows) == 0:
        p = np.zeros((0, n_classes), np.float32)
    else:
        p = np.concatenate(
            [
                infer.predict_proba(
                    encoder,
                    head,
                    crops[chunk],
                    res=cfg.res,
                    physics=None if phys is None else phys[chunk],
                    pool=pool,
                    multilayer=n_layers > 1,
                )
                for chunk in np.array_split(rows, max(1, len(rows) // CHUNK))
            ]
        )
    np.savez(args.run / f"{args.checkpoint}_test_probs.npz", P=p, rows=rows)
    print(f"{len(rows)} test tracks scored")


if __name__ == "__main__":
    main()
