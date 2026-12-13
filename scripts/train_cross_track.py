"""Train and export TVAC v8.2 `ClipCrossTrackTransformer` (~70K params)."""

from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from tvac import device as device_lib
from tvac.data import classes
from tvac.fusion import cross_track


def main() -> None:
    """Trains `ClipCrossTrackTransformer` on teacher logits and exports."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--teacher-logits",
        type=pathlib.Path,
        default=pathlib.Path("runs/v8_1_local/v8_teacher/teacher_logits.npz"),
    )
    ap.add_argument(
        "--tracks",
        type=pathlib.Path,
        default=pathlib.Path(
            "runs/v8_1_local/v8_1_student_convnext_nano/tracks.parquet"
        ),
    )
    ap.add_argument(
        "--physics",
        type=pathlib.Path,
        default=pathlib.Path(
            "runs/v8_1_local/v8_1_student_convnext_nano/physics.parquet"
        ),
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("runs/v8_2_cross_track"),
    )
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = device_lib.default()

    classes19 = list(classes.V8_CLASSES)
    c_to_i = {c: i for i, c in enumerate(classes19)}

    tr_df = pd.read_parquet(args.tracks)
    ph_df = pd.read_parquet(args.physics)
    tl = np.load(args.teacher_logits)
    rows_tr = tl["rows"]
    logits_tr = tl["logits"].astype(np.float32)

    logits_tr -= logits_tr.max(axis=-1, keepdims=True)
    p_tr = np.exp(logits_tr)
    p_tr /= p_tr.sum(axis=-1, keepdims=True)
    logp_tr = np.log(np.clip(p_tr, 1e-6, 1.0))
    logp_tr -= logp_tr.mean(axis=-1, keepdims=True)

    tr_sub = tr_df.iloc[rows_tr]
    ph_sub = ph_df.iloc[rows_tr]
    geo_tr = cross_track.track_geometry_features(ph_sub, p_tr)
    clips_tr = tr_sub["clip"].to_numpy(dtype=np.int64)
    labels_tr = np.array(
        [c_to_i.get(str(lbl), -1) for lbl in tr_sub["label"]], dtype=np.int64
    )

    # Compute exact training class prior from labelled training tracks.
    valid_lbl = labels_tr[labels_tr >= 0]
    counts = np.bincount(valid_lbl, minlength=len(classes19)).astype(np.float64)
    prior19 = counts / np.maximum(counts.sum(), 1.0)

    order = np.argsort(clips_tr, kind="mergesort")
    splits = np.flatnonzero(np.diff(clips_tr[order])) + 1
    groups = [
        g
        for g in np.split(order, splits)
        if 2 <= len(g) <= 24 and (labels_tr[g] >= 0).any()
    ]
    print(
        f"Training clips (2..24 tracks): {len(groups)} "
        f"({sum(len(g) for g in groups)} tracks) on {dev}",
        flush=True,
    )

    max_t = 24
    n_clips = len(groups)
    x_logp = np.zeros((n_clips, max_t, len(classes19)), dtype=np.float32)
    x_geo = np.zeros((n_clips, max_t, cross_track.N_GEO), dtype=np.float32)
    y_lbl = np.full((n_clips, max_t), -100, dtype=np.int64)
    pad_m = np.ones((n_clips, max_t), dtype=bool)

    for ci, g in enumerate(groups):
        length = len(g)
        x_logp[ci, :length] = logp_tr[g]
        gg = geo_tr[g].copy()
        gg[:, 0] -= gg[:, 0].min()
        x_geo[ci, :length] = gg
        lg = labels_tr[g]
        y_lbl[ci, :length] = np.where(lg >= 0, lg, -100)
        pad_m[ci, :length] = False

    model = cross_track.ClipCrossTrackTransformer(
        n_classes=len(classes19), d_model=64, nhead=4, n_layers=2
    ).to(dev)
    log_prior = torch.log(
        torch.tensor(prior19, dtype=torch.float32, device=dev).clamp(min=1e-6)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    x_lp_t = torch.from_numpy(x_logp)
    x_g_t = torch.from_numpy(x_geo)
    y_t = torch.from_numpy(y_lbl)
    pm_t = torch.from_numpy(pad_m)

    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(n_clips)
        tot, nb = 0.0, 0
        for i in range(0, n_clips, args.batch_size):
            idx = perm[i : i + args.batch_size]
            lp = x_lp_t[idx].to(dev)
            gg = x_g_t[idx].to(dev)
            yy = y_t[idx].to(dev)
            pm = pm_t[idx].to(dev)
            noise = torch.randn_like(lp) * 0.8
            drop = (
                torch.rand(lp.shape[0], lp.shape[1], 1, device=dev) < 0.25
            ).float()
            lp_in = lp * (1.0 - 0.75 * drop) + noise
            opt.zero_grad(set_to_none=True)
            out = model(lp_in, gg, pm)
            loss = nn.functional.cross_entropy(
                (out + log_prior).reshape(-1, len(classes19)),
                yy.reshape(-1),
                ignore_index=-100,
            )
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        if ep in (1, 6, args.epochs):
            print(
                f"  ep {ep:2d}/{args.epochs} | loss={tot / nb:.4f} | "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    pt_path = args.out / "clip_transformer.pt"
    torch.save(
        {
            "state_dict": model_cpu.state_dict(),
            "n_classes": len(classes19),
            "d_model": 64,
            "nhead": 4,
            "n_layers": 2,
        },
        pt_path,
    )
    print(f"Saved {pt_path} ({pt_path.stat().st_size / 1024:.1f} KB)")

    try:
        from safetensors.torch import save_file

        st_path = args.out / "model.safetensors"
        save_file(model_cpu.state_dict(), str(st_path))
        print(f"Saved {st_path} ({st_path.stat().st_size / 1024:.1f} KB)")
    except ImportError:
        pass

    # Export self-contained ONNX for single-clip inference (B=1, dynamic T)
    class _SingleClipWrapper(nn.Module):
        def __init__(
            self, inner: cross_track.ClipCrossTrackTransformer
        ) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self, logp: torch.Tensor, geo: torch.Tensor
        ) -> torch.Tensor:
            pad_mask = torch.zeros(
                (logp.shape[0], logp.shape[1]),
                dtype=torch.bool,
                device=logp.device,
            )
            return self.inner(logp, geo, pad_mask)

    wrapper = _SingleClipWrapper(model_cpu).eval()
    dummy_lp = torch.zeros((1, 4, len(classes19)), dtype=torch.float32)
    dummy_geo = torch.zeros((1, 4, cross_track.N_GEO), dtype=torch.float32)
    onnx_path = args.out / "model.onnx"
    torch.onnx.export(
        wrapper,
        (dummy_lp, dummy_geo),
        str(onnx_path),
        input_names=["logp", "geo"],
        output_names=["logits"],
        dynamic_axes={
            "logp": {1: "n_tracks"},
            "geo": {1: "n_tracks"},
            "logits": {1: "n_tracks"},
        },
        opset_version=17,
        dynamo=False,
    )
    print(f"Saved {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
