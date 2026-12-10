"""Cache averaged teacher logits over training tracks for offline distillation.

Runs one or more trained V-JEPA / TVAC teacher checkpoints over a run's
training tubes (including unlabelled tracks if present) and saves
`teacher_logits.npz` (`logits` float16 `(N, 17)`, `rows` int64), so student
distillation never needs to keep the teacher in VRAM.

Usage:
  uv run python scripts/dump_teacher_logits.py \
      --runs runs/v8_L runs/v8_s0 --checkpoint ft2 --out runs/v8_teacher
"""

import argparse
import pathlib

import numpy as np
import pandas as pd
import torch

from tvac import device as device_lib
from tvac.models import augment
from tvac.models import backbone
from tvac.models import classify as classify_lib
from tvac.models import vjepa

CHUNK = 256


@torch.no_grad()
def _predict_logits_chunked(
    model: classify_lib.LoadedModel,
    tubes: np.ndarray,
    lengths: np.ndarray,
    phys: np.ndarray | None,
    device: str,
    batch_size: int,
) -> np.ndarray:
    dev = torch.device(device)
    if dev.type == "cuda":
        amp_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        amp = torch.autocast("cuda", dtype=amp_dtype)
    elif dev.type == "mps":
        amp = torch.autocast("mps", dtype=torch.float16)
    else:
        amp = torch.autocast("cpu", enabled=False)

    out = []
    n = len(tubes)
    with amp:
        for lo in range(0, n, batch_size):
            hi = min(n, lo + batch_size)
            views = torch.stack(
                [
                    augment.eval_view(tubes[i], int(lengths[i]), augment.V3)
                    for i in range(lo, hi)
                ]
            )
            tok = backbone.pooled_tokens(
                model.encoder,
                views,
                model.res,
                pool=model.pool,
                multilayer=model.multilayer,
            )
            if phys is None:
                logits = model.head(tok)
            else:
                ph = torch.from_numpy(np.ascontiguousarray(phys[lo:hi])).to(dev)
                logits = model.head(tok, ph)
            out.append(logits.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def main() -> None:
    """Computes and saves ensemble-averaged teacher logits."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--checkpoint", default="ft2")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--batch-size", type=int, default=CHUNK)
    ap.add_argument("--device", default=device_lib.default())
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    first = args.runs[0]
    tubes = np.load(first / "tubes.npy", mmap_mode="r")
    lengths = np.load(first / "tube_len.npy")
    tube_rows = np.load(first / "tube_rows.npy")
    phys_df = pd.read_parquet(first / "physics.parquet")

    acc: np.ndarray | None = None
    for run_dir in args.runs:
        ckpt_path = run_dir / f"{args.checkpoint}.pt"
        loaded = classify_lib.load_model(
            ckpt_path, device=args.device, res=vjepa.INPUT_RES
        )
        if args.compile:
            loaded.encoder = torch.compile(loaded.encoder)  # type: ignore[assignment]
            loaded.head = torch.compile(loaded.head)  # type: ignore[assignment]
        phys_all = (
            phys_df[list(loaded.physics_columns)].to_numpy(np.float32)[
                tube_rows
            ]
            if loaded.has_physics
            else None
        )
        logits = _predict_logits_chunked(
            loaded,
            tubes,
            lengths,
            phys_all,
            args.device,
            args.batch_size,
        )
        acc = logits.astype(np.float64) if acc is None else acc + logits
        print(f"scored teacher {ckpt_path} ({len(logits)} tubes)")

    assert acc is not None
    mean_logits = (acc / len(args.runs)).astype(np.float16)
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "teacher_logits.npz"
    np.savez(
        out_file,
        logits=mean_logits,
        rows=tube_rows,
        teachers=np.array([str(r.resolve()) for r in args.runs], dtype=str),
    )
    print(f"wrote {out_file} ({mean_logits.shape})")


if __name__ == "__main__":
    main()
