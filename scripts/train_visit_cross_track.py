"""Train and export TVAC v9.2 `CausalVisitTransformer` (~72K params).

Supports strict clip-causal (past-only) attention over same-camera visits
(default 300 s / 5 min) and optional synthetic species-switch augmentation
(`--switch-splice-prob`) to prevent temporal inertia when a different species
arrives shortly after a previous visit.
"""

from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from tvac import device as device_lib
from tvac.data import classes
from tvac.fusion import visit_cross_track as vct


def _build_train_sequences(
    vid: np.ndarray,
    timestamps: np.ndarray,
    clip_int: np.ndarray,
    labels: np.ndarray,
    max_seq_len: int = 32,
) -> list[np.ndarray]:
    """Splits chronological visit groups into fixed-cap training sequences."""
    order = np.lexsort((clip_int, timestamps, vid))
    splits = np.flatnonzero(np.diff(vid[order])) + 1
    seqs: list[np.ndarray] = []
    for grp in np.split(order, splits):
        if (labels[grp] >= 0).sum() == 0:
            continue
        for start in range(0, len(grp), max_seq_len):
            sub = grp[start : start + max_seq_len]
            if (labels[sub] >= 0).sum() > 0:
                seqs.append(sub)
    return seqs


def _dominant_species(labels: np.ndarray, fp_idx: int) -> int:
    """Returns the most common non-FP labelled class in a sequence, or -1."""
    valid = labels[(labels >= 0) & (labels != fp_idx)]
    if len(valid) == 0:
        return -1
    vals, counts = np.unique(valid, return_counts=True)
    return int(vals[int(np.argmax(counts))])


def _splice_species_switch(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    geo: np.ndarray,
    timestamps: np.ndarray,
    clip_int: np.ndarray,
    window_sec: int,
    max_seq_len: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Concatenates two different-species sequences into one synthetic visit."""
    half = max_seq_len // 2
    a = seq_a[:half]
    b = seq_b[: max_seq_len - len(a)]
    rows = np.concatenate([a, b])
    g_out = geo[rows].copy()
    ts_out = np.empty(len(rows), dtype=np.int64)
    cl_out = np.empty(len(rows), dtype=np.int64)

    gap = int(rng.integers(15, max(window_sec, 30)))
    ts_a = timestamps[a] - int(timestamps[a].min())
    ts_b = timestamps[b] - int(timestamps[b].min()) + int(ts_a.max()) + gap
    ts_out[: len(a)] = ts_a
    ts_out[len(a) :] = ts_b
    g_out[:, 8] = np.clip(ts_out.astype(np.float32) / 600.0, 0.0, 3.0)

    # Guarantee distinct clip IDs between spliced halves.
    cl_out[: len(a)] = clip_int[a]
    cl_out[len(a) :] = clip_int[b] + int(clip_int[a].max()) + 1
    return rows, g_out, ts_out, cl_out


def main() -> None:
    """Trains `CausalVisitTransformer` on teacher logits and exports weights."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--teacher-logits",
        type=pathlib.Path,
        default=pathlib.Path("runs/v8_local/v8_teacher/teacher_logits.npz"),
    )
    ap.add_argument(
        "--tracks",
        type=pathlib.Path,
        default=pathlib.Path("runs/v8_local/v8_L/tracks.parquet"),
    )
    ap.add_argument(
        "--physics",
        type=pathlib.Path,
        default=pathlib.Path("runs/v8_local/v8_L/physics.parquet"),
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("runs/v9_2_visit_xtrack"),
    )
    ap.add_argument("--window-sec", type=int, default=300)
    ap.add_argument(
        "--causal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce strict clip-causal (past-only) attention mask.",
    )
    ap.add_argument(
        "--switch-splice-prob",
        type=float,
        default=0.0,
        help="Probability of splicing a random different-species visit.",
    )
    ap.add_argument(
        "--track-corrupt-prob",
        type=float,
        default=0.0,
        help=(
            "Per-track logit corruption probability inside multi-track visits "
            "(Pillar 4 intentional per-track regularization)."
        ),
    )
    ap.add_argument(
        "--track-corrupt-noise",
        type=float,
        default=0.75,
        help="Gaussian logit noise std for corrupted tracks.",
    )
    ap.add_argument(
        "--export-onnx",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also export dynamic-L model.onnx for ONNX Runtime / Rust edge.",
    )
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = device_lib.default()

    classes19 = list(classes.V8_CLASSES)
    c_to_i = {c: i for i, c in enumerate(classes19)}
    fp_idx = c_to_i["false-positive"]

    tracks = pd.read_parquet(args.tracks)
    phys = pd.read_parquet(args.physics)
    tl = np.load(args.teacher_logits)
    rows_tr = tl["rows"].astype(np.int64)
    logits_tr = tl["logits"].astype(np.float64)

    # Strictly exclude test rows.
    non_test = ~tracks["test"].to_numpy(dtype=bool)[rows_tr]
    rows_tr = rows_tr[non_test]
    logits_tr = logits_tr[non_test]

    logits_tr -= logits_tr.max(axis=-1, keepdims=True)
    probs_tr = np.exp(logits_tr)
    probs_tr /= probs_tr.sum(axis=-1, keepdims=True)
    logp_tr = np.log(np.clip(probs_tr, 1e-7, 1.0)).astype(np.float32)
    logp_tr -= logp_tr.mean(axis=-1, keepdims=True)

    tr_df = tracks.iloc[rows_tr].reset_index(drop=True)
    tr_phys = phys.iloc[rows_tr].reset_index(drop=True)
    ts_tr = vct.parse_clip_timestamps(tr_df["cptv_path"])
    clips_tr = tr_df["clip"].to_numpy()
    devs_tr = tr_df["device"].to_numpy()
    vid_tr, rel_tr = vct.assign_visits(
        devs_tr, clips_tr, ts_tr, args.window_sec
    )
    geo_tr = vct.visit_geometry_features(tr_phys, probs_tr, clips_tr, rel_tr)
    _, clip_int = np.unique(clips_tr, return_inverse=True)

    lbl_col = "label_hdf5" if "label_hdf5" in tr_df.columns else "label"
    labels_tr = np.array(
        [c_to_i.get(str(lbl), -1) for lbl in tr_df[lbl_col].to_numpy()],
        dtype=np.int64,
    )
    valid_lbl = labels_tr[labels_tr >= 0]
    counts = np.bincount(valid_lbl, minlength=len(classes19)).astype(np.float64)
    prior19 = counts / np.maximum(counts.sum(), 1.0)
    log_pi = torch.log(
        torch.tensor(prior19, dtype=torch.float32, device=dev).clamp(min=1e-12)
    )

    seqs = _build_train_sequences(
        vid_tr, ts_tr, clip_int, labels_tr, max_seq_len=args.max_seq_len
    )
    seq_dom = np.array(
        [_dominant_species(labels_tr[g], fp_idx) for g in seqs], dtype=np.int64
    )
    animal_seq_indices = np.flatnonzero(seq_dom >= 0)

    print(
        f"CausalVisitTransformer | dev={dev} | window={args.window_sec}s | "
        f"causal={args.causal} | splice_p={args.switch_splice_prob:.2f} | "
        f"corrupt_p={args.track_corrupt_prob:.2f} | seqs={len(seqs)}",
        flush=True,
    )

    model = vct.CausalVisitTransformer(
        n_classes=len(classes19), n_geo=vct.N_VISIT_GEO
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(seqs))
        ep_loss = 0.0
        n_steps = 0
        for start in range(0, len(perm), args.batch_size):
            batch_ids = perm[start : start + args.batch_size]
            items: list[
                tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            ] = []
            for idx in batch_ids:
                g = seqs[int(idx)]
                do_splice = (
                    args.window_sec > 0
                    and args.switch_splice_prob > 0.0
                    and len(animal_seq_indices) > 1
                    and seq_dom[int(idx)] >= 0
                    and float(rng.random()) < args.switch_splice_prob
                )
                if do_splice:
                    other = int(rng.choice(animal_seq_indices))
                    if seq_dom[other] != seq_dom[int(idx)]:
                        items.append(
                            _splice_species_switch(
                                g,
                                seqs[other],
                                geo_tr,
                                ts_tr,
                                clip_int,
                                args.window_sec,
                                args.max_seq_len,
                                rng,
                            )
                        )
                        continue
                items.append((g, geo_tr[g], ts_tr[g], clip_int[g]))

            max_t = max(len(x[0]) for x in items)
            bsz = len(items)
            lp_b = np.zeros((bsz, max_t, len(classes19)), dtype=np.float32)
            g_b = np.zeros((bsz, max_t, vct.N_VISIT_GEO), dtype=np.float32)
            pad_b = np.ones((bsz, max_t), dtype=bool)
            y_b = np.full((bsz, max_t), -100, dtype=np.int64)
            ts_b = np.zeros((bsz, max_t), dtype=np.int64)
            cl_b = np.zeros((bsz, max_t), dtype=np.int64)
            for bi, (rows, g_i, ts_i, cl_i) in enumerate(items):
                length = len(rows)
                lp_i = logp_tr[rows]
                if args.track_corrupt_prob > 0.0 and length >= 2:
                    lp_i, g_i = vct.corrupt_visit_logp(
                        lp_i,
                        g_i,
                        corrupt_prob=args.track_corrupt_prob,
                        noise_std=args.track_corrupt_noise,
                        rng=rng,
                    )
                lp_b[bi, :length] = lp_i
                g_b[bi, :length] = g_i
                pad_b[bi, :length] = False
                yg = labels_tr[rows]
                y_b[bi, :length] = np.where(yg >= 0, yg, -100)
                ts_b[bi, :length] = ts_i
                cl_b[bi, :length] = cl_i

            am = None
            if args.causal and args.window_sec > 0:
                am = torch.from_numpy(
                    vct.build_causal_mask(ts_b, cl_b, pad_b)
                ).to(dev)
            opt.zero_grad(set_to_none=True)
            out = model(
                torch.from_numpy(lp_b).to(dev),
                torch.from_numpy(g_b).to(dev),
                pad_mask=None
                if am is not None
                else torch.from_numpy(pad_b).to(dev),
                attn_mask=am,
            )
            logits_adj = out + log_pi[None, None, :]
            loss = F.cross_entropy(
                logits_adj.reshape(-1, len(classes19)),
                torch.from_numpy(y_b).to(dev).reshape(-1),
                ignore_index=-100,
                label_smoothing=0.05,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_steps += 1
        sched.step()
        avg_loss = ep_loss / max(n_steps, 1)
        print(
            f"epoch {ep + 1:2d}/{args.epochs} | loss={avg_loss:.4f}", flush=True
        )

    args.out.mkdir(parents=True, exist_ok=True)
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    pt_path = args.out / "visit_cross_track.pt"
    st_path = args.out / "model.safetensors"
    torch.save(
        {
            "state_dict": state_cpu,
            "n_classes": len(classes19),
            "n_geo": vct.N_VISIT_GEO,
            "d_model": model.d_model,
            "nhead": model.nhead,
            "n_layers": model.n_layers,
            "window_sec": args.window_sec,
            "causal": args.causal,
            "blend_alpha": vct.DEFAULT_BLEND_ALPHA,
            "switch_splice_prob": args.switch_splice_prob,
            "track_corrupt_prob": args.track_corrupt_prob,
            "track_corrupt_noise": args.track_corrupt_noise,
        },
        pt_path,
    )
    save_file(state_cpu, str(st_path))
    if args.export_onnx:
        onnx_path = vct.export_visit_onnx(model, args.out / "model.onnx")
        print(f"Exported dynamic-L ONNX -> {onnx_path}", flush=True)
    print(
        f"Saved {pt_path} & {st_path} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
