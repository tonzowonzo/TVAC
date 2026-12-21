"""Distill cached TVAC teacher logits into a compact `ThermalStudent`.

Trains a native-48px 2.5D student (`--size nano` for Raspberry Pi / edge or
`--size small` for fast server deployment) with logit-adjusted KL distillation
and EMA weights, then writes `student.pt`, `student_val_probs.npz`, and
`student_test_probs.npz` so `evaluate.py --objective f1 --no-demote` scores it
directly.

Usage:
  uv run python scripts/distill.py \
      --run runs/v8_s0 --teacher runs/v8_teacher/teacher_logits.npz \
      --out runs/v8_student_nano --size nano --frames 16 --epochs 15
"""

import argparse
import math
import pathlib
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

from tvac import device as device_lib
from tvac.data import classes
from tvac.data import metadata
from tvac.data import splits
from tvac.features import physics
from tvac.models import augment
from tvac.models import distill as distill_lib
from tvac.models import ema as ema_lib
from tvac.models import student as student_lib


class _DistillDataset(Dataset):
    def __init__(
        self,
        tubes: np.ndarray,
        lengths: np.ndarray,
        indices: np.ndarray,
        labels: np.ndarray,
        teacher_logits: np.ndarray,
        phys: np.ndarray | None,
        n_frames: int,
        aug: bool,
        seed: int = 0,
    ) -> None:
        self.tubes = tubes
        self.lengths = lengths
        self.indices = indices
        self.labels = labels
        self.teacher_logits = teacher_logits
        self.phys = phys
        self.n_frames = n_frames
        self.aug = aug
        self.seed = seed
        self._rng: np.random.Generator | None = None

    def _worker_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = 0 if info is None else info.id + 1
            self._rng = np.random.default_rng(self.seed + wid)
        return self._rng

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple:
        k = int(self.indices[i])
        tube = self.tubes[k]
        length = int(self.lengths[k])
        if self.aug:
            view = augment.train_view(
                tube, length, self._worker_rng(), augment.V3
            )
        else:
            view = augment.eval_view(tube, length, augment.V3)
        if self.n_frames < len(view):
            pick = (
                np.linspace(0, len(view) - 1, self.n_frames).round().astype(int)
            )
            view = view[pick]
        ph = (
            np.zeros(0, np.float32)
            if self.phys is None
            else self.phys[i].astype(np.float32)
        )
        return (
            view,
            ph,
            int(self.labels[i]),
            self.teacher_logits[i].astype(np.float32),
        )


@torch.no_grad()
def _predict_crops(
    model: student_lib.ThermalStudent | student_lib.PretrainedThermalStudent,
    crops: np.ndarray,
    rows: np.ndarray,
    phys: np.ndarray | None,
    n_frames: int,
    device: str,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    dev = torch.device(device)
    amp = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if dev.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.autocast("cpu", enabled=False)
    )
    out = []
    with amp:
        for lo in range(0, len(rows), batch_size):
            chunk = rows[lo : lo + batch_size]
            x = np.ascontiguousarray(crops[chunk])
            if n_frames < x.shape[1]:
                pick = (
                    np.linspace(0, x.shape[1] - 1, n_frames).round().astype(int)
                )
                x = x[:, pick]
            xt = torch.from_numpy(x).to(dev)
            ph = (
                None
                if phys is None
                else torch.from_numpy(np.ascontiguousarray(phys[chunk])).to(dev)
            )
            logits = model(xt, ph)
            out.append(logits.float().softmax(dim=-1).cpu().numpy())
    if not out:
        return np.zeros((0, model.n_classes), np.float32)
    return np.concatenate(out, axis=0)


def main() -> None:
    """Trains and exports a distilled `ThermalStudent`."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--teacher", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument(
        "--arch",
        choices=list(student_lib.ALL_ARCHS),
        default="convnext-atto",
        help="student architecture (default: convnext-atto, 2.1M pretrained)",
    )
    ap.add_argument(
        "--no-pretrained",
        action="store_true",
        help="skip ImageNet weights for pretrained student architectures",
    )
    ap.add_argument(
        "--backbone-lr-scale",
        type=float,
        default=0.15,
        help="LR multiplier for pretrained 2D backbone weights (default: 0.15)",
    )
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--temperature", type=float, default=2.5)
    ap.add_argument("--no-physics", action="store_true")
    ap.add_argument("--labelled-only", action="store_true")
    ap.add_argument(
        "--cosine-head",
        action="store_true",
        help="use L2-normalized CosineClassifier prototype head (v9 Pillar 3)",
    )
    ap.add_argument(
        "--physics-noise",
        type=float,
        default=0.0,
        help="standardized physics Gaussian noise std during train (v9 P5)",
    )
    ap.add_argument(
        "--physics-feature-dropout",
        type=float,
        default=0.0,
        help="per-feature physics dropout probability during train (v9 P5)",
    )
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=device_lib.default())
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    tracks = pd.read_parquet(args.run / "tracks.parquet")
    tubes = np.load(args.run / "tubes.npy", mmap_mode="r")
    lengths = np.load(args.run / "tube_len.npy")
    tube_rows = np.load(args.run / "tube_rows.npy")
    crops = np.load(args.run / "crops.npy", mmap_mode="r")
    matched = np.load(args.run / "matched.npy")

    with np.load(args.teacher) as z:
        t_logits = z["logits"]
        t_rows = z["rows"]
    if np.array_equal(t_rows, tube_rows):
        tube_pos = np.arange(len(tube_rows))
        sel_rows = tube_rows
    else:
        row_to_ti = {int(r): int(i) for i, r in enumerate(tube_rows)}
        keep = [
            (j, row_to_ti[int(r)], int(r))
            for j, r in enumerate(t_rows)
            if int(r) in row_to_ti
        ]
        if not keep:
            raise ValueError("teacher_logits.npz rows do not overlap tube_rows")
        t_logits = t_logits[[k[0] for k in keep]]
        tube_pos = np.asarray([k[1] for k in keep], dtype=np.int64)
        sel_rows = np.asarray([k[2] for k in keep], dtype=np.int64)

    run_classes = classes.for_run(args.run)
    n_classes = len(run_classes)
    y_all = metadata.label_indices(tracks, "hdf5", class_set=run_classes)
    y_tubes = y_all[sel_rows]
    labelled = y_tubes >= 0
    if args.labelled_only:
        t_logits = t_logits[labelled]
        tube_pos = tube_pos[labelled]
        sel_rows = sel_rows[labelled]
        y_tubes = y_tubes[labelled]
        labelled = y_tubes >= 0
    counts = np.bincount(y_tubes[labelled], minlength=n_classes).astype(
        np.float64
    )
    counts = np.clip(counts, 1.0, None)
    log_prior = torch.tensor(
        np.log(counts / counts.sum()), dtype=torch.float32, device=dev
    )

    phys_all = None
    phys_tubes = None
    phys_cols: tuple[str, ...] = ()
    n_physics = 0
    if not args.no_physics:
        phys_df = pd.read_parquet(args.run / "physics.parquet")
        phys_cols = physics.token_columns_for_frame(phys_df.columns)
        phys_all = phys_df[list(phys_cols)].to_numpy(np.float32)
        phys_tubes = phys_all[sel_rows]
        n_physics = phys_all.shape[1]

    model = student_lib.build_student(
        args.arch,
        n_classes,
        n_physics=n_physics,
        max_frames=args.frames,
        pretrained=not args.no_pretrained,
        cosine_head=args.cosine_head,
        physics_noise=args.physics_noise,
        physics_feature_dropout=args.physics_feature_dropout,
    ).to(dev)
    if phys_tubes is not None:
        model.set_physics_norm(torch.from_numpy(phys_tubes))

    ds = _DistillDataset(
        tubes,
        lengths,
        tube_pos,
        y_tubes,
        t_logits,
        phys_tubes,
        n_frames=args.frames,
        aug=True,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=dev.type == "cuda",
        persistent_workers=args.workers > 0,
        drop_last=True,
    )

    def _split_decay(
        params: list[torch.nn.Parameter], lr: float
    ) -> list[dict[str, object]]:
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        groups: list[dict[str, object]] = []
        if decay:
            groups.append(
                {
                    "params": decay,
                    "lr": lr,
                    "base_lr": lr,
                    "weight_decay": args.weight_decay,
                }
            )
        if no_decay:
            groups.append(
                {
                    "params": no_decay,
                    "lr": lr,
                    "base_lr": lr,
                    "weight_decay": 0.0,
                }
            )
        return groups

    if isinstance(model, student_lib.PretrainedThermalStudent):
        bb_params = list(model.backbone.parameters())
        bb_ids = {id(p) for p in bb_params}
        head_params = [p for p in model.parameters() if id(p) not in bb_ids]
        param_groups = _split_decay(
            bb_params, args.lr * args.backbone_lr_scale
        ) + _split_decay(head_params, args.lr)
    else:
        param_groups = _split_decay(list(model.parameters()), args.lr)
    opt = torch.optim.AdamW(param_groups)
    total_steps = max(1, args.epochs * len(loader))
    warmup_steps = max(1, int(0.05 * total_steps))
    ema = ema_lib.Ema(model.parameters(), decay=0.999)
    run_model = torch.compile(model) if args.compile else model
    amp = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if dev.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.autocast("cpu", enabled=False)
    )
    step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        t_ep = time.time()
        for x, ph, y, tl in loader:
            step += 1
            if step <= warmup_steps:
                scale = step / warmup_steps
            else:
                prog = (step - warmup_steps) / max(
                    1, total_steps - warmup_steps
                )
                scale = 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale
            x = x.to(dev, non_blocking=True)
            ph_t = None if n_physics == 0 else ph.to(dev, non_blocking=True)
            y_t = y.to(dev, non_blocking=True)
            tl_t = tl.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with amp:
                logits = run_model(x, ph_t)
                loss = distill_lib.distill_loss(
                    logits.float(),
                    tl_t,
                    y_t,
                    log_prior,
                    alpha=args.alpha,
                    temperature=args.temperature,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(step)
            running += float(loss.item())
        mean_loss = running / max(1, len(loader))
        dt = time.time() - t_ep
        rate = len(ds) / max(dt, 1e-6)
        print(
            f"[epoch {epoch}/{args.epochs}] loss={mean_loss:.4f} "
            f"({dt:.1f}s, {rate:.0f} tracks/s)",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    for name in (
        "tracks.parquet",
        "physics.parquet",
        "matched.npy",
        "tube_rows.npy",
        "crop_rows.json",
        "classes.json",
    ):
        src = (args.run / name).resolve()
        dst = args.out / name
        if dst.is_symlink() and not dst.exists():
            dst.unlink()
        if src.exists() and not dst.exists():
            dst.symlink_to(src)

    names = {id(p): n for n, p in model.named_parameters()}
    ema_sd = ema.state_dict(names)
    torch.save(
        {
            "student": model.state_dict(),
            "ema": ema_sd,
            "arch": args.arch,
            "frames": args.frames,
            "n_physics": n_physics,
            "cosine_head": args.cosine_head,
        },
        args.out / "student.pt",
    )
    model.load_state_dict(ema_sd, strict=False)
    test_rows = splits.test_rows(tracks, "official")
    test_rows = test_rows[matched[test_rows]]
    p_test = _predict_crops(
        model, crops, test_rows, phys_all, args.frames, args.device
    )
    np.savez(
        args.out / "student_val_probs.npz",
        P=np.zeros((0, n_classes), np.float32),
        rows=np.zeros(0, int),
        val_rows=np.zeros(0, int),
        labels="hdf5",
        inputs="v3",
        physics_token=n_physics > 0,
        physics_columns=np.array(phys_cols, dtype=str),
    )
    np.savez(
        args.out / "student_test_probs.npz",
        P=p_test,
        rows=test_rows,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"saved distilled {args.arch} student ({n_params / 1e6:.2f}M params) "
        f"-> {args.out} ({len(test_rows)} test tracks scored)"
    )


if __name__ == "__main__":
    main()
