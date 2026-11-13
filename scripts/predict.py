"""Class probabilities for the test tracks of one run, from EMA weights.

Usage: python scripts/predict.py --run runs/b --checkpoint ft2 --split both
"""

import argparse
import pathlib

import numpy as np
import pandas as pd
import torch

from tvac import device as device_lib
from tvac.data import classes
from tvac.data import splits
from tvac.features import physics
from tvac.models import augment
from tvac.models import head as head_lib
from tvac.models import infer
from tvac.models import levjepa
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
    args = ap.parse_args()

    device = args.device
    cfg = train.TrainConfig()
    tracks = pd.read_parquet(args.run / "tracks.parquet")
    matched = np.load(args.run / "matched.npy")
    crops = np.load(args.run / "crops.npy", mmap_mode="r")
    val_file = args.run / f"{args.checkpoint}_val_probs.npz"
    if val_file.exists():
        with np.load(val_file) as z:
            inputs = str(z["inputs"]) if "inputs" in z else "grey"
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
    d_in = ckpt_head["inp.0.weight"].shape[0]
    if "readout" in ckpt["encoder"]:
        try:
            encoder = levjepa.build_encoder(levjepa.size_for_width(d_in))
        except ValueError as e:
            ap.error(f"{args.checkpoint}: {e}")
    else:
        sizes = [s for s, d in vjepa.EMBED_DIMS.items() if d == d_in]
        if not sizes:
            ap.error(
                f"{args.checkpoint} has a {d_in}-wide head; no encoder fits"
            )
        encoder = vjepa.build_encoder(sizes[0])
    n_tokens = augment.N_FRAMES // vjepa.TUBELET * (cfg.res // 32) ** 2
    phys = None
    if "phys_center" in ckpt_head:
        feats = pd.read_parquet(args.run / "physics.parquet")
        cols = list(physics.TOKEN_COLUMNS)
        val_file = args.run / f"{args.checkpoint}_val_probs.npz"
        recorded = ()
        if val_file.exists():
            with np.load(val_file) as z:
                recorded = physics.recorded_token_columns(z)
        if recorded != physics.TOKEN_COLUMNS:
            ap.error(
                f"{args.checkpoint} was trained on another physics token "
                f"feature set ({ckpt_head['phys_center'].shape[0]} features, "
                f"now {len(cols)}); retrain it"
            )
        if len(feats) != len(tracks):
            ap.error("physics.parquet does not match the track table")
        phys = feats[cols].to_numpy(np.float32)
    head = head_lib.TokenHead(
        len(classes.CLASSES),
        n_tokens,
        encoder.embed_dim,
        n_physics=0 if phys is None else phys.shape[1],
    )
    train.load_for_inference(
        str(args.run / f"{args.checkpoint}.pt"), encoder, head
    )
    encoder, head = encoder.to(device), head.to(device)
    p = np.concatenate(
        [
            infer.predict_proba(
                encoder,
                head,
                crops[chunk],
                res=cfg.res,
                physics=None if phys is None else phys[chunk],
            )
            for chunk in np.array_split(rows, max(1, len(rows) // CHUNK))
        ]
    )
    np.savez(args.run / f"{args.checkpoint}_test_probs.npz", P=p, rows=rows)
    print(f"{len(rows)} test tracks scored")


if __name__ == "__main__":
    main()
