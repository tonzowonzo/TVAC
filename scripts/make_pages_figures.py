"""Regenerates multi-model docs/assets figures and showcase animations for v7.

Builds:
  - docs/assets/scoreboard_precision_recall_f1.webp
  - docs/assets/per_class_lepton35.webp
  - docs/assets/<slug>_{input,attn,vsim}{,_still}.webp

Reads TVAC v7 predictions, physics, and ft2.pt from `runs/v7_s0`, combines
them with the published v6 / kiwi-fix / Cacophony server-v1.2 baselines, and
for the three multi-track showcase clips reads the exact HDF5 track shown in
the corresponding `docs/assets/*_clip_still.webp`.
"""

import argparse
import importlib.util
import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from PIL import ImageSequence

from tvac import device as device_lib
from tvac.data import classes
from tvac.data import crops
from tvac.data import hdf5
from tvac.data import thermal
from tvac.evaluation import metrics
from tvac.evaluation import protocol
from tvac.features import physics
from tvac.models import augment
from tvac.models import backbone
from tvac.models import head as head_lib
from tvac.models import train
from tvac.models import vjepa

PAPER = "#ecebe6"
GRID = "#dcdad2"

# Published held-out half metrics and 95% camera-bootstrap intervals (%).
SCOREBOARD_BASELINES: dict[str, dict[str, Any]] = {
    "v6": {
        "label": "v6 (ours, previous, no demote)",
        "color": "#6496cf",
        "all": {
            "precision": (78.3, 75.5, 84.0),
            "recall": (83.8, 81.4, 88.8),
            "f1": (80.0, 77.2, 84.0),
        },
        "lepton35": {
            "precision": (81.5, 75.2, 86.9),
            "recall": (84.1, 79.2, 87.3),
            "f1": (80.5, 74.9, 85.2),
        },
        "lepton3": {
            "precision": (84.6, 78.9, 89.3),
            "recall": (85.5, 80.7, 89.0),
            "f1": (83.8, 79.4, 87.3),
        },
    },
    "kiwi-fix": {
        "label": "kiwi-fix (ours, older)",
        "color": "#a3a19b",
        "all": {
            "precision": (74.5, 72.1, 79.6),
            "recall": (81.3, 78.8, 87.1),
            "f1": (76.8, 74.3, 81.6),
        },
        "lepton35": {
            "precision": (77.5, 70.8, 82.2),
            "recall": (82.6, 79.3, 88.4),
            "f1": (79.4, 73.3, 84.1),
        },
        "lepton3": {
            "precision": (77.6, 74.4, 84.6),
            "recall": (83.6, 79.3, 87.0),
            "f1": (79.1, 75.6, 85.0),
        },
    },
    "caco_top": {
        "label": "Cacophony server-v1.2, top class",
        "color": "#d96b43",
        "all": {
            "precision": (77.9, 64.1, 81.9),
            "recall": (71.6, 65.1, 76.4),
            "f1": (71.5, 59.1, 77.5),
        },
        "lepton35": {
            "precision": (87.8, 76.0, 90.7),
            "recall": (86.9, 80.4, 88.9),
            "f1": (87.2, 77.5, 89.6),
        },
        "lepton3": {
            "precision": (66.5, 62.9, 74.4),
            "recall": (58.5, 54.8, 61.4),
            "f1": (56.0, 51.9, 60.9),
        },
    },
    "caco_dep": {
        "label": "Cacophony server-v1.2, as deployed",
        "color": "#d99b1e",
        "all": {
            "precision": (84.9, 67.1, 88.7),
            "recall": (63.1, 56.8, 68.3),
            "f1": (69.0, 56.8, 75.5),
        },
        "lepton35": {
            "precision": (93.4, 81.3, 95.2),
            "recall": (79.9, 74.1, 82.6),
            "f1": (85.7, 76.9, 88.4),
        },
        "lepton3": {
            "precision": (69.9, 64.9, 77.2),
            "recall": (49.9, 46.0, 52.7),
            "f1": (52.7, 47.9, 57.3),
        },
    },
}

# Published Lepton 3.5 per-class (precision %, recall %, calls ÷ true tracks).
L35_BASELINES: dict[str, dict[str, tuple[float, float, float]]] = {
    "human": {"v6": (98.1, 96.7, 0.99), "caco": (90.0, 82.6, 0.90)},
    "false-positive": {"v6": (97.5, 97.8, 1.00), "caco": (95.1, 97.8, 1.00)},
    "bird": {"v6": (95.9, 90.5, 0.95), "caco": (89.3, 94.4, 1.06)},
    "rodent": {"v6": (94.8, 89.6, 0.95), "caco": (93.0, 94.7, 1.03)},
    "leporidae": {"v6": (94.5, 91.7, 0.97), "caco": (94.5, 91.2, 0.97)},
    "deer": {"v6": (93.4, 37.0, 0.39), "caco": (91.0, 81.7, 0.89)},
    "dog": {"v6": (92.7, 75.8, 0.82), "caco": (69.3, 82.0, 1.18)},
    "hedgehog": {"v6": (91.3, 79.5, 0.87), "caco": (95.9, 87.2, 0.94)},
    "possum": {"v6": (82.9, 91.9, 1.11), "caco": (91.4, 87.7, 0.96)},
    "cat": {"v6": (73.6, 70.5, 0.96), "caco": (85.2, 83.8, 0.96)},
    "kiwi": {"v6": (68.8, 97.5, 1.42), "caco": (89.1, 87.4, 0.98)},
    "mustelid": {"v6": (58.8, 66.8, 1.14), "caco": (63.6, 60.0, 0.95)},
    "penguin": {"v6": (58.3, 97.8, 1.68), "caco": (97.6, 95.6, 0.98)},
    "wallaby": {"v6": (40.7, 96.1, 2.36), "caco": (82.1, 92.2, 1.12)},
}

# Exact canonical showcase rows corresponding to docs/assets/*_clip.webp.
CANONICAL_SHOWCASE = (
    ("possum", 800497, 46356, None),
    ("leporidae", 1488919, 190424, None),
    ("mustelid", 75106, 3078, None),
    ("deer_as_sheep", 813619, 48984, 357971),
    ("hedgehog_as_cat", 805194, 47660, 349733),
    ("bird_or_penguin", 1083876, 112694, 2286490),
)


def _load_make_figures():
    path = pathlib.Path(__file__).with_name("make_figures.py")
    spec = importlib.util.spec_from_file_location("make_figures_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _save_webp(fig: plt.Figure, out_path: pathlib.Path) -> None:
    tmp_png = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp_png, dpi=180, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    with Image.open(tmp_png) as img:
        img.convert("RGB").save(out_path, format="WEBP", quality=92, method=4)
    tmp_png.unlink()


def _subset_stats(
    run_dir: pathlib.Path, preds_name: str = "ft2_preds.parquet"
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    preds = pd.read_parquet(run_dir / preds_name)
    phys = pd.read_parquet(run_dir / "physics.parquet")
    sub = preds[
        (preds["split"] == "cacophony-heldout") & (preds["label"] >= 0)
    ].copy()
    yt, pt, cls_base, m = protocol.scored_calls(
        sub["label"].to_numpy(), sub["pred"].to_numpy(), "cacophony-heldout"
    )
    units = sub["unit"].to_numpy()[m]
    rows = sub["row"].to_numpy()[m]
    m_rad = phys["hdf_radiometric"].to_numpy()[rows]

    subsets: dict[str, Any] = {}
    l35_per_class: list[dict[str, Any]] = []
    for key, mask, min_n in (
        ("all", np.ones(len(yt), dtype=bool), 1),
        ("lepton35", m_rad == 1.0, 10),
        ("lepton3", m_rad == 0.0, 10),
    ):
        yt_s, pt_s, u_s = yt[mask], pt[mask], units[mask]
        cls = np.array(
            [c for c in cls_base if (yt_s == c).sum() >= min_n], dtype=int
        )
        ys_s, ps_s = protocol.without_insect_tracks(
            yt_s, pt_s, "cacophony-heldout"
        )
        p_m, _, f1_m = metrics.macro_scores(ys_s, ps_s, classes=cls)
        r_m = metrics.mean_recall(yt_s, pt_s, classes=cls)
        draws = metrics.site_bootstrap(u_s, 300, 0)
        p_ci = metrics.interval(
            lambda i, yt_s=yt_s, pt_s=pt_s, cls=cls: metrics.macro_scores(
                *protocol.without_insect_tracks(
                    yt_s[i], pt_s[i], "cacophony-heldout"
                ),
                classes=cls,
            )[0],
            draws,
        )
        r_ci = metrics.interval(
            lambda i, yt_s=yt_s, pt_s=pt_s, cls=cls: metrics.mean_recall(
                yt_s[i], pt_s[i], classes=cls
            ),
            draws,
        )
        f1_ci = metrics.interval(
            lambda i, yt_s=yt_s, pt_s=pt_s, cls=cls: metrics.macro_scores(
                *protocol.without_insect_tracks(
                    yt_s[i], pt_s[i], "cacophony-heldout"
                ),
                classes=cls,
            )[2],
            draws,
        )
        subsets[key] = {
            "tracks_no_insect": int(len(ys_s)),
            "n_classes": len(cls),
            "precision": (100.0 * p_m, 100.0 * p_ci[0], 100.0 * p_ci[1]),
            "recall": (100.0 * r_m, 100.0 * r_ci[0], 100.0 * r_ci[1]),
            "f1": (100.0 * f1_m, 100.0 * f1_ci[0], 100.0 * f1_ci[1]),
        }
        if key == "lepton35":
            for c in cls:
                nt = int((yt_s == c).sum())
                nc = int((ps_s == c).sum())
                l35_per_class.append(
                    {
                        "class": classes.CLASSES[c],
                        "n_true": nt,
                        "precision": 100.0
                        * float((ys_s[ps_s == c] == c).mean())
                        if nc
                        else 0.0,
                        "recall": 100.0 * float((pt_s[yt_s == c] == c).mean()),
                        "calls_per_true": nc / max(nt, 1),
                    }
                )
    return subsets, l35_per_class


def _plot_scoreboard(
    v7_f1_subs: dict[str, Any],
    v7_rec_subs: dict[str, Any] | None,
    out_path: pathlib.Path,
) -> None:
    series = [("v7, F1-tuned (τ = −1.0, no demote)", "#1d63b8", v7_f1_subs)]
    if v7_rec_subs is not None:
        series.append(("v7, recall-tuned (demote 0.8)", "#2e8b57", v7_rec_subs))
    series.extend(
        (
            b["label"],
            b["color"],
            {k: b[k] for k in ("all", "lepton35", "lepton3")},
        )
        for b in SCOREBOARD_BASELINES.values()
    )
    cols = (
        ("all", "All tracks  (14,739 tracks, 16 classes)"),
        ("lepton35", "Lepton 3.5  (8,513 tracks, 14 classes)"),
        ("lepton3", "Lepton 3  (6,226 tracks, 14 classes)"),
    )
    rows = (
        ("precision", "macro precision"),
        ("recall", "mean recall"),
        ("f1", "macro F1"),
    )
    n_series = len(series)
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 7.6), sharex=True)
    fig.patch.set_facecolor(PAPER)
    y_pos = list(range(n_series - 1, -1, -1))
    for r_idx, (m_key, row_label) in enumerate(rows):
        for c_idx, (c_key, col_title) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor(PAPER)
            ax.grid(axis="x", color=GRID, linewidth=0.9)
            ax.set_axisbelow(True)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color("#b8b5ac")
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_title, fontsize=10.5, loc="left", pad=8)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10, labelpad=10)
            for (_, color, data), y in zip(series, y_pos, strict=True):
                val, lo, hi = data[c_key][m_key]
                ax.plot([lo, hi], [y, y], color=color, lw=2.3, alpha=0.72)
                ax.scatter([val], [y], color=color, s=46, zorder=3)
                ax.text(
                    hi + 1.1,
                    y,
                    f"{val:.1f}",
                    va="center",
                    fontsize=8.6,
                    color="#2a2926",
                )
            ax.set_ylim(-0.7, n_series - 0.3)
            if r_idx == 2:
                ax.set_xlabel(
                    "score (%), whisker = 95% camera bootstrap", fontsize=9
                )
    axes[0, 0].set_xlim(38, 105)
    handles = [
        plt.Line2D([0], [0], marker="o", color=c, lw=0, markersize=7, label=lbl)
        for lbl, c, _ in series
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9.0,
        bbox_to_anchor=(0.5, -0.045),
    )
    fig.text(
        0.055,
        0.985,
        "Held-out half of Cacophony's test split: v7 leads overall and on "
        "Lepton 3; prior restoration lifts F1 to 83.9",
        fontsize=12.0,
        fontweight="bold",
        color="#1d1c1a",
    )
    fig.text(
        0.055,
        0.955,
        "Mean over classes with ≥10 tracks in the column; precision and F1 "
        "leave out insect-labelled tracks. --objective f1 (τ = −1.0, no "
        "demote) adds +1.9 [+0.4, +4.8] F1 over recall-tuned v7.",
        fontsize=8.6,
        color="#55534e",
    )
    fig.tight_layout(rect=(0.02, 0.04, 1.0, 0.94))
    _save_webp(fig, out_path)


def _plot_per_class_l35(
    v7_subs: dict[str, Any],
    v7_rows: list[dict[str, Any]],
    out_path: pathlib.Path,
) -> None:
    rows = sorted(v7_rows, key=lambda r: r["precision"])
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.9), sharey=True)
    fig.patch.set_facecolor(PAPER)
    labels = [f"{r['class']} ({r['n_true']})" for r in rows]
    cfgs = (
        ("precision", 0, "precision (%)", (0, 105)),
        ("recall", 1, "recall (%)", (0, 105)),
        ("calls_per_true", 2, "calls ÷ true tracks", (0.0, 2.7)),
    )
    for ax, (key, idx, heading, xlim) in zip(axes, cfgs, strict=True):
        ax.set_facecolor(PAPER)
        ax.grid(axis="x", color=GRID, linewidth=0.9)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#b8b5ac")
        ax.set_title(heading, fontsize=10.5, loc="left")
        v7_v = [r[key] for r in rows]
        v6_v = [L35_BASELINES[r["class"]]["v6"][idx] for r in rows]
        caco_v = [L35_BASELINES[r["class"]]["caco"][idx] for r in rows]
        for yi, a, b in zip(y, v7_v, caco_v, strict=True):
            ax.plot([a, b], [yi, yi], color="#cbc8c0", lw=2.3, zorder=1)
        ax.scatter(
            v6_v,
            y,
            color="#6496cf",
            s=30,
            alpha=0.75,
            zorder=2,
            label="v6",
        )
        ax.scatter(caco_v, y, color="#d96b43", s=40, zorder=3, label="caco")
        ax.scatter(v7_v, y, color="#1d63b8", s=44, zorder=4, label="v7")
        if key == "calls_per_true":
            ax.axvline(1.0, color="#64625d", ls="--", lw=1.0)
            ax.text(
                1.04,
                len(rows) - 0.55,
                "over-called →",
                fontsize=8.3,
                color="#64625d",
            )
        ax.set_xlim(*xlim)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.5)
    v7_l35 = v7_subs["lepton35"]
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="#1d63b8",
            lw=0,
            markersize=7,
            label=(
                f"v7, F1-tuned (τ = −1.0, no demote): "
                f"P {v7_l35['precision'][0]:.1f}, R {v7_l35['recall'][0]:.1f}, "
                f"F1 {v7_l35['f1'][0]:.1f}"
            ),
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="#6496cf",
            alpha=0.75,
            lw=0,
            markersize=6.5,
            label="v6 (previous, no demote): P 81.5, R 84.1, F1 80.5",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="#d96b43",
            lw=0,
            markersize=7,
            label="Cacophony server-v1.2, top class: P 87.8, R 86.9, F1 87.2",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9.0,
        bbox_to_anchor=(0.5, -0.045),
    )
    fig.text(
        0.075,
        0.985,
        "Lepton 3.5, held-out half, per class (true tracks in brackets), "
        "sorted by v7 precision",
        fontsize=12.0,
        fontweight="bold",
        color="#1d1c1a",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.955))
    _save_webp(fig, out_path)


def _crop_from_hdf(hdf_path: pathlib.Path, track_id: int) -> np.ndarray:
    clip = hdf5.read_clip(hdf_path, frames=True)
    matches = [ht for ht in clip.tracks if ht.id == track_id]
    if not matches:
        raise ValueError(f"track {track_id} not found in {hdf_path}")
    ht = matches[0]
    usable = crops.usable_regions(
        ht.regions, len(clip.thermals), clip.ffc_frames
    )
    scale = thermal.kelvin_scale(clip.thermals[0])
    bg = crops.clip_background(clip.thermals, clip.ffc_frames)
    n = min(augment.V3.tube_frames, len(usable))
    full = crops.track_tube_v3(
        clip.thermals, usable, scale, bg, n, min_window=32
    )
    return augment.eval_view(full, n, augment.V3).numpy()


def _crop_from_webp(path: pathlib.Path) -> np.ndarray:
    with Image.open(path) as im:
        frames = [
            np.asarray(f.convert("RGB"), dtype=np.uint8)
            for f in ImageSequence.Iterator(im)
        ]
    arr = np.stack(frames, axis=0)
    return np.transpose(arr, (0, 3, 1, 2))


def _render_showcase_to_assets(
    run_dir: pathlib.Path,
    hdf_dir: pathlib.Path,
    assets_dir: pathlib.Path,
    device: str,
) -> None:
    mf = _load_make_figures()
    batch = []
    rows_idx = []
    for slug, cid, row, hdf_tid in CANONICAL_SHOWCASE:
        rows_idx.append(row)
        if hdf_tid is None:
            crop = _crop_from_webp(
                run_dir / "figures" / "showcase" / f"{slug}_input.webp"
            )
        else:
            crop = _crop_from_hdf(hdf_dir / f"{cid}.hdf5", hdf_tid)
        batch.append(crop)
    batch_crops = np.ascontiguousarray(np.stack(batch, axis=0))
    x_cpu = torch.from_numpy(batch_crops)

    ckpt_path = run_dir / "ft2.pt"
    ckpt = torch.load(
        ckpt_path, map_location="cpu", weights_only=True, mmap=True
    )
    ckpt_head = ckpt["head"]
    encoder = backbone.from_checkpoint(ckpt)
    n_tokens = ckpt_head["pos"].shape[1]
    res, pool = mf._infer_res_and_pool(n_tokens, run_dir / "ft2_val_probs.npz")
    phys_df = pd.read_parquet(run_dir / "physics.parquet")
    arr = phys_df[list(physics.TOKEN_COLUMNS)].to_numpy(np.float32)[rows_idx]
    phys_tensor = torch.from_numpy(np.ascontiguousarray(arr)).to(device)
    head = head_lib.TokenHead(
        len(classes.CLASSES),
        n_tokens,
        encoder.embed_dim,
        n_physics=arr.shape[1],
    )
    train.load_for_inference(str(ckpt_path), encoder, head)
    encoder, head = encoder.to(device).eval(), head.to(device).eval()

    grid = res // vjepa.PATCH
    n_tubelets = augment.N_FRAMES // vjepa.TUBELET
    amp_dtype = (
        torch.bfloat16 if torch.device(device).type == "cuda" else torch.float16
    )
    with (
        torch.no_grad(),
        torch.autocast(
            torch.device(device).type, dtype=amp_dtype, enabled=device != "cpu"
        ),
    ):
        tok = backbone.pooled_tokens(encoder, x_cpu, res, pool=pool)
        h = head.inp(tok) + head.pos
        h = torch.cat([h, head._physics_token(phys_tensor, len(h))], 1)
        h = head.enc(h)
        q = head.q.expand(len(h), -1, -1)
        attn_out, w = head.attn(
            q, h, h, need_weights=True, average_attn_weights=True
        )
        probs = head.head(attn_out[:, 0]).float().softmax(1).cpu().numpy()
        attn_map = mf._attention_to_patch_grid(
            w[:, 0, :n_tokens].float().cpu(), n_tubelets, grid, pool
        )
        xc = vjepa.input_clips(x_cpu, res, torch.device(device)).transpose(1, 2)
        raw_p = encoder(xc).float().view(len(x_cpu), n_tubelets, grid, grid, -1)
        norm_p = torch.nn.functional.normalize(raw_p, dim=-1)
        lo = max(0, grid // 2 - 1)
        hi = min(grid, lo + 2)
        centre = torch.nn.functional.normalize(
            norm_p[:, :, lo:hi, lo:hi, :].mean(dim=(1, 2, 3)), dim=-1
        )
        vsim = (
            (norm_p * centre[:, None, None, None, :])
            .sum(dim=-1)
            .clamp(0.0, 1.0)
            .cpu()
            .numpy()
        )

    for k, (slug, cid, row, _) in enumerate(CANONICAL_SHOWCASE):
        crop = batch_crops[k]
        inp_rgb = np.transpose(crop, (0, 2, 3, 1))
        inp_frames = [
            Image.fromarray(inp_rgb[t], mode="RGB") for t in range(len(inp_rgb))
        ]
        attn_frames = mf._upsample_heat_overlay(
            crop, attn_map[k], sqrt_norm=True, out_size=96
        )
        vsim_frames = mf._upsample_heat_overlay(
            crop, vsim[k], sqrt_norm=False, out_size=96
        )
        tub_ms = round(111 * len(inp_frames) / max(len(attn_frames), 1))
        mf._save_webp_anim(inp_frames, assets_dir / f"{slug}_input.webp")
        mf._save_webp_anim(
            attn_frames, assets_dir / f"{slug}_attn.webp", duration_ms=tub_ms
        )
        mf._save_webp_anim(
            vsim_frames, assets_dir / f"{slug}_vsim.webp", duration_ms=tub_ms
        )
        top3 = [
            f"{classes.CLASSES[i]}={probs[k, i]:.3f}"
            for i in np.argsort(-probs[k])[:3]
        ]
        print(f"  showcase {slug} (clip {cid}, row {row}): {' '.join(top3)}")


def main() -> None:
    """Regenerates docs/assets multi-model plots and canonical v7 showcase."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run", type=pathlib.Path, default=pathlib.Path("runs/v7_s0")
    )
    ap.add_argument(
        "--hdf-dir",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/tvac_showcase_hdf"),
    )
    ap.add_argument(
        "--assets", type=pathlib.Path, default=pathlib.Path("docs/assets")
    )
    ap.add_argument("--device", default=device_lib.default())
    ap.add_argument("--no-showcase", action="store_true")
    args = ap.parse_args()

    v7_subs, v7_l35_rows = _subset_stats(args.run, "ft2_preds.parquet")
    recall_path = args.run / "ft2_recall_preds.parquet"
    v7_rec_subs = (
        _subset_stats(args.run, "ft2_recall_preds.parquet")[0]
        if recall_path.is_file()
        else None
    )
    _plot_scoreboard(
        v7_subs,
        v7_rec_subs,
        args.assets / "scoreboard_precision_recall_f1.webp",
    )
    _plot_per_class_l35(
        v7_subs, v7_l35_rows, args.assets / "per_class_lepton35.webp"
    )
    if not args.no_showcase:
        _render_showcase_to_assets(
            args.run, args.hdf_dir, args.assets, args.device
        )
    print(f"updated assets in {args.assets}")


if __name__ == "__main__":
    main()
