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
import time

import numpy as np
import pandas as pd
import torch
from torch.utils import data as torch_data

from tvac import device as device_lib
from tvac.models import augment
from tvac.models import backbone
from tvac.models import classify as classify_lib
from tvac.models import vjepa

CHUNK = 256


class _TubeEvalDataset(torch_data.Dataset[tuple[torch.Tensor, np.ndarray]]):
    """Parallel CPU worker dataset for `augment.eval_view` over `tubes.npy`."""

    def __init__(
        self,
        tubes_path: pathlib.Path,
        lengths: np.ndarray,
        phys: np.ndarray | None,
    ) -> None:
        self._tubes_path = tubes_path
        self._tubes: np.ndarray | None = None
        self._lengths = lengths
        self._phys = phys
        self._empty_phys = np.empty(0, dtype=np.float32)

    def __len__(self) -> int:
        return len(self._lengths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, np.ndarray]:
        if self._tubes is None:
            self._tubes = np.load(self._tubes_path, mmap_mode="r")
        view = augment.eval_view(
            self._tubes[idx], int(self._lengths[idx]), augment.V3
        )
        ph = self._empty_phys if self._phys is None else self._phys[idx]
        return view, ph


@torch.no_grad()
def _predict_logits_chunked(
    model: classify_lib.LoadedModel,
    tubes_path: pathlib.Path,
    lengths: np.ndarray,
    phys: np.ndarray | None,
    device: str,
    batch_size: int,
    workers: int = 8,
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

    ds = _TubeEvalDataset(tubes_path, lengths, phys)
    loader = torch_data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=dev.type == "cuda",
        prefetch_factor=2 if workers > 0 else None,
        persistent_workers=False,
    )
    out = []
    n = len(lengths)
    seen = 0
    t0 = time.perf_counter()
    with amp:
        for views, ph_batch in loader:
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
                ph = ph_batch.to(dev, non_blocking=True)
                logits = model.head(tok, ph)
            out.append(logits.float().cpu().numpy())
            seen += len(views)
            if seen == len(views) or seen % 50000 < batch_size or seen == n:
                dt = max(time.perf_counter() - t0, 1e-3)
                rate = seen / dt
                eta_m = (n - seen) / max(rate, 1e-3) / 60.0
                print(
                    f"  dumped {seen}/{n} ({rate:.0f} trk/s, ETA {eta_m:.1f}m)",
                    flush=True,
                )
    return np.concatenate(out, axis=0)


def main() -> None:
    """Computes and saves ensemble-averaged teacher logits."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--checkpoint", default="ft2")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--batch-size", type=int, default=CHUNK)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=device_lib.default())
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    first = args.runs[0]
    tubes_path = first / "tubes.npy"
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
            tubes_path,
            lengths,
            phys_all,
            args.device,
            args.batch_size,
            workers=args.workers,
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
