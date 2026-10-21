"""Class probabilities for the test tracks of one run, from EMA weights.

Usage: python scripts/predict.py --run runs/b --checkpoint ft2 --split official
"""

import argparse
import pathlib

import numpy as np
import pandas as pd
import torch

from tvac.data import classes
from tvac.models import augment
from tvac.models import head as head_lib
from tvac.models import infer
from tvac.models import train
from tvac.models import vjepa

CHUNK = 4096


def test_rows(tracks: pd.DataFrame, split: str) -> np.ndarray:
    """Rows scored on: "official", "ours" or "both" test sets."""
    official = (tracks["official"] == "test").to_numpy()
    ours = tracks["test"].to_numpy()
    mask = {"official": official, "ours": ours, "both": official | ours}[split]
    return np.where(mask)[0]


def main() -> None:
    """Writes `<checkpoint>_test_probs.npz` with P and rows."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument(
        "--split", choices=["official", "ours", "both"], default="both"
    )
    ap.add_argument("--size", default="base")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = train.TrainConfig()
    tracks = pd.read_parquet(args.run / "tracks.parquet")
    matched = np.load(args.run / "matched.npy")
    crops = np.load(args.run / "crops.npy", mmap_mode="r")
    rows = test_rows(tracks, args.split)
    rows = rows[matched[rows]]
    encoder = vjepa.build_encoder(args.size)
    n_tokens = augment.N_FRAMES // vjepa.TUBELET * (cfg.res // 32) ** 2
    head = head_lib.TokenHead(len(classes.CLASSES), n_tokens, encoder.embed_dim)
    train.load_for_inference(
        str(args.run / f"{args.checkpoint}.pt"), encoder, head
    )
    encoder, head = encoder.to(device), head.to(device)
    p = np.concatenate(
        [
            infer.predict_proba(encoder, head, crops[chunk], res=cfg.res)
            for chunk in np.array_split(rows, max(1, len(rows) // CHUNK))
        ]
    )
    np.savez(args.run / f"{args.checkpoint}_test_probs.npz", P=p, rows=rows)
    print(f"{len(rows)} test tracks scored")


if __name__ == "__main__":
    main()
