"""Generates evaluation figures, summary tables, and GPU showcase WebPs.

Reads a finished run's `<checkpoint>_preds.parquet`, optional baseline preds,
`physics.parquet`, training logs, and member checkpoints to write publication
plots (`.webp` + `.png`), Markdown tables, JSON breakdown, and showcase
attention/similarity animations under `<run>/figures`.

Usage:
  python scripts/make_figures.py --run runs/v7_ens --checkpoint ft2 \
      --split cacophony-heldout --baseline-preds runs/v6/ft2_preds.parquet \
      --data data
"""

import argparse
import json
import pathlib
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from PIL import ImageDraw

from tvac import device as device_lib
from tvac.data import classes
from tvac.data import hdf5
from tvac.data import metadata
from tvac.evaluation import metrics
from tvac.evaluation import protocol
from tvac.features import physics
from tvac.models import augment
from tvac.models import backbone
from tvac.models import head as head_lib
from tvac.models import levjepa
from tvac.models import train
from tvac.models import vjepa

PAPER = "#f4f3ef"
CARD_BG = "#fcfcfb"
RUN_COLOR = "#1d63b8"
BASE_COLOR = "#d95f30"
STEP_RE = re.compile(r"\[(lp\d+|ft\d+)\]\s+step\s+(\d+)\s+loss\s+([0-9.]+)")
SHOWCASE_CLIPS = (
    (800497, "possum"),
    (1488919, "leporidae"),
    (75106, "mustelid"),
    (813619, "deer_as_sheep"),
    (805194, "hedgehog_as_cat"),
    (1083876, "bird_or_penguin"),
)


def _save_fig(fig: plt.Figure, out_dir: pathlib.Path, stem: str) -> None:
    png_path = out_dir / f"{stem}.png"
    webp_path = out_dir / f"{stem}.webp"
    fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    with Image.open(png_path) as img:
        img.convert("RGB").save(webp_path, format="WEBP", quality=92, method=4)


def _save_webp_anim(
    frames: list[Image.Image], path: pathlib.Path, duration_ms: int = 111
) -> None:
    if not frames:
        return
    frames[0].save(
        path,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        lossless=True,
    )
    mid = frames[len(frames) // 2]
    still = path.with_name(path.stem + "_still.webp")
    mid.save(still, format="WEBP", lossless=True)


def _choose_split(preds: pd.DataFrame, requested: str) -> str:
    available = list(pd.unique(preds["split"]))
    if requested:
        if requested not in available:
            raise ValueError(
                f"split {requested!r} not in predictions ({available})"
            )
        return requested
    for candidate in ("cacophony-heldout", "cacophony-dev", "cacophony"):
        if candidate in available:
            return candidate
    if not available:
        raise ValueError("predictions table is empty")
    return str(available[0])


def _sensor_mask(run_dir: pathlib.Path, rows: np.ndarray) -> np.ndarray | None:
    phys_path = run_dir / "physics.parquet"
    if not phys_path.is_file():
        return None
    phys = pd.read_parquet(phys_path)
    for col in ("hdf_radiometric", "hdf_model_35"):
        if col in phys:
            return phys[col].to_numpy()[rows]
    return None


def _subset_scores(
    yt: np.ndarray,
    pt: np.ndarray,
    units: np.ndarray,
    cls_base: np.ndarray,
    split: str,
    min_tracks: int,
    resamples: int,
    seed: int,
) -> dict[str, Any] | None:
    if len(yt) == 0:
        return None
    cls = [int(c) for c in cls_base if int((yt == c).sum()) >= min_tracks]
    if not cls:
        return None
    cls_arr = np.array(cls, dtype=int)
    ys, ps = protocol.without_insect_tracks(yt, pt, split)
    p_macro, _, f1_macro = metrics.macro_scores(ys, ps, classes=cls_arr)
    recall = 100.0 * metrics.mean_recall(yt, pt, classes=cls_arr)
    precision = 100.0 * p_macro
    f1 = 100.0 * f1_macro

    draws = (
        metrics.site_bootstrap(units, resamples, seed)
        if len(np.unique(units)) > 1
        else None
    )

    def _ci(fn) -> list[float]:
        if draws is None:
            return [float("nan"), float("nan")]
        lo, hi = metrics.interval(fn, draws)
        return [100.0 * float(lo), 100.0 * float(hi)]

    rec_ci = _ci(
        lambda i, yt=yt, pt=pt, c=cls_arr: metrics.mean_recall(
            yt[i], pt[i], classes=c
        )
    )
    f1_ci = _ci(
        lambda i, yt=yt, pt=pt, c=cls_arr: metrics.macro_scores(
            *protocol.without_insect_tracks(yt[i], pt[i], split), classes=c
        )[2]
    )
    prec_ci = _ci(
        lambda i, yt=yt, pt=pt, c=cls_arr: metrics.macro_scores(
            *protocol.without_insect_tracks(yt[i], pt[i], split), classes=c
        )[0]
    )
    per_class = []
    for c in cls:
        n_true = int((yt == c).sum())
        n_called = int((ps == c).sum())
        c_rec = 100.0 * float((pt[yt == c] == c).mean())
        c_prec = (
            100.0 * float((ys[ps == c] == c).mean()) if n_called > 0 else 0.0
        )
        per_class.append(
            {
                "class": classes.CLASSES[c],
                "class_id": c,
                "n_true": n_true,
                "n_called": n_called,
                "calls_per_true": n_called / max(n_true, 1),
                "precision": c_prec,
                "recall": c_rec,
            }
        )
    return {
        "tracks": int(len(yt)),
        "tracks_no_insect": int(len(ys)),
        "units": int(len(np.unique(units))),
        "n_classes": len(cls),
        "classes": cls,
        "precision": precision,
        "precision_ci": prec_ci,
        "recall": recall,
        "recall_ci": rec_ci,
        "f1": f1,
        "f1_ci": f1_ci,
        "per_class": per_class,
    }


def _paired_deltas(
    yt: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    units: np.ndarray,
    cls: np.ndarray,
    split: str,
    resamples: int,
    seed: int,
) -> dict[str, list[float]]:
    def _rec(pred: np.ndarray, i: np.ndarray | slice) -> float:
        return 100.0 * metrics.mean_recall(yt[i], pred[i], classes=cls)

    def _f1(pred: np.ndarray, i: np.ndarray | slice) -> float:
        ys, ps = protocol.without_insect_tracks(yt[i], pred[i], split)
        return 100.0 * metrics.macro_scores(ys, ps, classes=cls)[2]

    draws = (
        metrics.site_bootstrap(units, resamples, seed)
        if len(np.unique(units)) > 1
        else []
    )
    out = {}
    for name, fn in (("recall", _rec), ("f1", _f1)):
        delta = fn(pb, slice(None)) - fn(pa, slice(None))
        if draws:
            lo, hi = metrics.paired_delta(
                lambda i, fn=fn: fn(pb, i),
                lambda i, fn=fn: fn(pa, i),
                draws,
            )
        else:
            lo = hi = float("nan")
        out[f"{name}_delta"] = [float(delta), float(lo), float(hi)]
    return out


def _plot_scoreboard(
    breakdown: dict[str, Any],
    run_label: str,
    base_label: str,
    out_dir: pathlib.Path,
) -> None:
    subsets = [
        (k, title)
        for k, title in (
            ("all", "All tracks"),
            ("lepton35", "Lepton 3.5"),
            ("lepton3", "Lepton 3"),
        )
        if k in breakdown["subsets"]
    ]
    rows_meta = (
        ("precision", "precision_ci", "macro precision"),
        ("recall", "recall_ci", "mean recall"),
        ("f1", "f1_ci", "macro F1"),
    )
    n_cols = max(1, len(subsets))
    fig, axes = plt.subplots(
        3,
        n_cols,
        figsize=(4.4 * n_cols + 1.2, 6.2),
        sharex=True,
        squeeze=False,
    )
    fig.patch.set_facecolor(PAPER)
    has_base = "baseline_subsets" in breakdown
    for col, (key, title) in enumerate(subsets):
        cur = breakdown["subsets"][key]
        base = breakdown["baseline_subsets"].get(key) if has_base else None
        for r_idx, (m_key, ci_key, row_label) in enumerate(rows_meta):
            ax = axes[r_idx, col]
            ax.set_facecolor(PAPER)
            ax.grid(axis="x", color="#e0dfd8", linewidth=0.8)
            ax.set_axisbelow(True)
            for spine in ("top", "right", "left"):
                ax.spines[spine].set_visible(False)
            ax.spines["bottom"].set_color("#b8b5ac")
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(
                    f"{title} ({cur['tracks']:,} tracks, "
                    f"{cur['n_classes']} classes)",
                    fontsize=10.5,
                    loc="left",
                    pad=8,
                )
            if col == 0:
                ax.set_ylabel(row_label, fontsize=10, labelpad=10)

            entries = [(cur, run_label, RUN_COLOR, 1)]
            if base is not None:
                entries.append((base, base_label, BASE_COLOR, 0))
            for item, _, color, y in entries:
                val = item[m_key]
                lo, hi = item[ci_key]
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.plot([lo, hi], [y, y], color=color, lw=2.2, alpha=0.8)
                ax.scatter([val], [y], color=color, s=46, zorder=3)
                x_txt = hi if np.isfinite(hi) else val
                ax.text(
                    x_txt + 1.2,
                    y,
                    f"{val:.1f}",
                    va="center",
                    fontsize=9,
                    color="#2a2926",
                )
            ax.set_ylim(-0.7, 1.7)
            if r_idx == 2:
                ax.set_xlabel("score (%), whisker = 95% CI", fontsize=9)
    axes[0, 0].set_xlim(35, 104)
    handles = [
        plt.Line2D([0], [0], marker="o", color=RUN_COLOR, lw=0, label=run_label)
    ]
    if has_base:
        handles.append(
            plt.Line2D(
                [0], [0], marker="o", color=BASE_COLOR, lw=0, label=base_label
            )
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        f"Evaluation scoreboard ({breakdown['split']})",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir, "scoreboard_precision_recall_f1")


def _plot_per_class(
    cur: dict[str, Any],
    base: dict[str, Any] | None,
    run_label: str,
    base_label: str,
    title: str,
    out_dir: pathlib.Path,
    stem: str,
) -> None:
    rows = sorted(cur["per_class"], key=lambda r: r["precision"])
    base_map = {r["class"]: r for r in base["per_class"]} if base else {}
    y = np.arange(len(rows))
    fig, axes = plt.subplots(
        1, 3, figsize=(11.5, max(4.2, 0.36 * len(rows) + 1.8)), sharey=True
    )
    fig.patch.set_facecolor(PAPER)
    labels = [f"{r['class']} ({r['n_true']})" for r in rows]
    metrics_cfg = (
        ("precision", "precision (%)", (0, 105)),
        ("recall", "recall (%)", (0, 105)),
        ("calls_per_true", "calls ÷ true tracks", None),
    )
    for ax, (key, heading, xlim) in zip(axes, metrics_cfg, strict=True):
        ax.set_facecolor(PAPER)
        ax.grid(axis="x", color="#e0dfd8", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#b8b5ac")
        ax.set_title(heading, fontsize=10.5, loc="left")
        c_vals = [r[key] for r in rows]
        if base_map:
            b_vals = [
                base_map[r["class"]][key] if r["class"] in base_map else np.nan
                for r in rows
            ]
            for yi, cv, bv in zip(y, c_vals, b_vals, strict=True):
                if np.isfinite(bv):
                    ax.plot([bv, cv], [yi, yi], color="#c9c6be", lw=2.4)
            ax.scatter(b_vals, y, color=BASE_COLOR, s=34, zorder=3)
        ax.scatter(c_vals, y, color=RUN_COLOR, s=36, zorder=4)
        if key == "calls_per_true":
            ax.axvline(1.0, color="#64625d", ls="--", lw=1.0)
        elif xlim:
            ax.set_xlim(*xlim)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.5)
    handles = [
        plt.Line2D([0], [0], marker="o", color=RUN_COLOR, lw=0, label=run_label)
    ]
    if base_map:
        handles.append(
            plt.Line2D(
                [0], [0], marker="o", color=BASE_COLOR, lw=0, label=base_label
            )
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, stem)


def _plot_confusion(
    yt: np.ndarray,
    pt: np.ndarray,
    cls: list[int],
    title: str,
    out_dir: pathlib.Path,
) -> None:
    n = len(cls)
    cm = np.zeros((n, n), dtype=float)
    counts = np.zeros(n, dtype=int)
    pos = {c: i for i, c in enumerate(cls)}
    for t, p in zip(yt.tolist(), pt.tolist(), strict=True):
        if t in pos:
            counts[pos[t]] += 1
            if p in pos:
                cm[pos[t], pos[p]] += 1
    pct = np.divide(
        100.0 * cm,
        np.maximum(counts[:, None], 1),
        out=np.zeros_like(cm),
    )
    fig, ax = plt.subplots(figsize=(0.52 * n + 2.8, 0.48 * n + 2.4))
    fig.patch.set_facecolor(PAPER)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    names = [classes.CLASSES[c] for c in cls]
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(
        [f"{nm} ({cnt})" for nm, cnt in zip(names, counts, strict=True)],
        fontsize=8.5,
    )
    for i in range(n):
        for j in range(n):
            val = pct[i, j]
            if val >= 2.0 or i == j:
                color = "white" if val >= 52.0 else "#1d1c1a"
                ax.text(
                    j,
                    i,
                    f"{val:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=color,
                )
    ax.set_xlabel("predicted class", fontsize=9.5)
    ax.set_ylabel("true class", fontsize=9.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    fig.tight_layout()
    _save_fig(fig, out_dir, "confusion_matrix")


def _discover_members(run_dir: pathlib.Path, ckpt: str) -> list[pathlib.Path]:
    val_npz = run_dir / f"{ckpt}_val_probs.npz"
    if val_npz.is_file():
        with np.load(val_npz) as z:
            if "ensemble_members" in z:
                paths = [pathlib.Path(str(p)) for p in z["ensemble_members"]]
                existing = [p for p in paths if p.is_dir()]
                if existing:
                    return existing
    return [run_dir]


def _plot_training_loss(
    members: list[pathlib.Path], out_dir: pathlib.Path
) -> bool:
    series: dict[str, list[tuple[int, float]]] = {}
    for m_dir in members:
        pts: list[tuple[int, float]] = []
        for phase in ("lp1", "ft1", "ft2", "ft3", "ft4"):
            log_path = m_dir / f"{phase}.log"
            if not log_path.is_file():
                continue
            for line in log_path.read_text().splitlines():
                m = STEP_RE.search(line)
                if m:
                    pts.append((int(m.group(2)), float(m.group(3))))
        if pts:
            series[m_dir.name] = sorted(pts, key=lambda x: x[0])
    if not series:
        return False
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.grid(color="#e0dfd8", linewidth=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for label, pts in series.items():
        steps = [p[0] for p in pts]
        losses = [p[1] for p in pts]
        ax.plot(steps, losses, lw=1.6, label=label)
    ax.set_xlabel("optimiser step", fontsize=9.5)
    ax.set_ylabel("training loss", fontsize=9.5)
    ax.set_title("Training loss curves", fontsize=11.5, fontweight="bold")
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    _save_fig(fig, out_dir, "training_loss")
    return True


def _infer_res_and_pool(
    n_tokens: int, val_npz: pathlib.Path | None
) -> tuple[int, str]:
    recorded_pool = None
    if val_npz is not None and val_npz.is_file():
        with np.load(val_npz) as z:
            if "pool" in z:
                recorded_pool = str(z["pool"])
    pools = (
        (recorded_pool,) if recorded_pool in vjepa.POOLING else vjepa.POOLING
    )
    for res in (vjepa.INPUT_RES, 64, 112, 128):
        for pool in pools:
            if vjepa.n_cells(augment.N_FRAMES, res, pool) == n_tokens:
                return res, pool
    raise ValueError(
        f"cannot infer (res, pool) for head with {n_tokens} tokens"
    )


def _attention_to_patch_grid(
    weights: torch.Tensor, n_tubelets: int, grid: int, pool: str
) -> np.ndarray:
    b = weights.shape[0]
    if pool == "grid":
        side = grid // vjepa.POOL
        w = weights.view(b, n_tubelets, side, side) / float(vjepa.POOL**2)
        out = w.repeat_interleave(vjepa.POOL, dim=2).repeat_interleave(
            vjepa.POOL, dim=3
        )
        return out.numpy()
    if pool == "foveated":
        n_outer, n_inner = vjepa._fovea_counts(grid)
        tot_o = n_tubelets * n_outer
        _, outer_p, inner_p = vjepa._fovea_tables(grid)
        canvas = torch.zeros((b, n_tubelets, grid * grid), dtype=weights.dtype)
        outer_w = weights[:, :tot_o].reshape(b, n_tubelets, n_outer) / float(
            vjepa.POOL**2
        )
        outer_w = (
            outer_w.unsqueeze(-1)
            .expand(-1, -1, -1, vjepa.POOL**2)
            .reshape(b, n_tubelets, -1)
        )
        inner_w = weights[:, tot_o:].reshape(b, n_tubelets, n_inner)
        canvas.scatter_(
            2, outer_p.reshape(1, 1, -1).expand(b, n_tubelets, -1), outer_w
        )
        canvas.scatter_(
            2, inner_p.reshape(1, 1, -1).expand(b, n_tubelets, -1), inner_w
        )
        return canvas.view(b, n_tubelets, grid, grid).numpy()
    raise ValueError(f"unknown pool {pool!r}")


def _upsample_heat_overlay(
    crop: np.ndarray,
    heat: np.ndarray,
    *,
    sqrt_norm: bool,
    out_size: int = 96,
) -> list[Image.Image]:
    if crop.ndim == 4:
        rgb = np.transpose(crop, (0, 2, 3, 1)).astype(np.float32) / 255.0
        gray = rgb.mean(axis=3)
    else:
        gray = crop.astype(np.float32) / 255.0
    n_frames = gray.shape[0]
    n_tub = heat.shape[0]
    if sqrt_norm:
        hi = float(np.percentile(heat, 99.5)) or float(heat.max()) or 1.0
        heat_n = np.sqrt(np.clip(heat / hi, 0.0, 1.0))
    else:
        lo = float(np.percentile(heat, 10.0))
        hi = max(float(np.percentile(heat, 99.5)), lo + 1e-3)
        heat_n = np.clip((heat - lo) / (hi - lo), 0.0, 1.0)
    cmap = matplotlib.colormaps["viridis"]
    step = max(1, n_frames // max(n_tub, 1))
    frames = []
    for t in range(n_tub):
        f_idx = min(n_frames - 1, t * step + step // 2)
        hm = Image.fromarray(
            np.clip(heat_n[t] * 255.0, 0, 255).astype(np.uint8), mode="L"
        ).resize((out_size, out_size), resample=Image.Resampling.NEAREST)
        gm = Image.fromarray(
            np.clip(gray[f_idx] * 255.0, 0, 255).astype(np.uint8), mode="L"
        ).resize((out_size, out_size), resample=Image.Resampling.NEAREST)
        hn = np.asarray(hm, dtype=np.float32) / 255.0
        gn = np.asarray(gm, dtype=np.float32) / 255.0
        col = cmap(hn)[..., :3].astype(np.float32)
        bg = np.repeat(gn[..., None], 3, axis=2) * 0.20
        blend = np.clip((0.82 * col + bg) * 255.0, 0, 255).astype(np.uint8)
        frames.append(Image.fromarray(blend, mode="RGB"))
    return frames


def _render_raw_clip_anim(
    data_dir: pathlib.Path,
    clip_id: int,
    track_idx: int,
    out_path: pathlib.Path,
) -> bool:
    meta_dir = data_dir / "full" / "individual-metadata"
    hdf_path = data_dir / "hdf" / f"{clip_id}.hdf5"
    if not (meta_dir.is_dir() and hdf_path.is_file()):
        return False
    meta = metadata.load_clip_metadata(meta_dir, clip_id)
    if track_idx >= len(meta.get("tracks", [])):
        return False
    pts = meta["tracks"][track_idx].get("points", [])
    if not pts:
        return False
    clip = hdf5.read_clip(hdf_path, frames=True)
    ht = hdf5.match_track(clip.tracks, pts[0])
    if ht is None or len(ht.regions) == 0 or len(clip.thermals) == 0:
        return False
    lo, hi = np.percentile(clip.thermals, (1.0, 99.5))
    span = max(float(hi - lo), 1.0)
    idx = np.linspace(
        0, len(ht.regions) - 1, min(augment.N_FRAMES, len(ht.regions))
    )
    rows = np.unique(idx.round().astype(int))
    frames = []
    for r in rows:
        x1, y1, x2, y2, fr = ht.regions[r, :5]
        if not 0 <= int(fr) < len(clip.thermals):
            continue
        raw = clip.thermals[int(fr)].astype(np.float32)
        u8 = np.clip((raw - lo) / span * 255.0, 0, 255).astype(np.uint8)
        img = Image.fromarray(u8, mode="L").convert("RGB")
        draw = ImageDraw.Draw(img)
        draw.rectangle(
            [int(x1), int(y1), int(x2), int(y2)], outline=(225, 55, 45)
        )
        frames.append(img)
    if not frames:
        return False
    _save_webp_anim(frames, out_path)
    return True


def _select_showcase_rows(
    preds: pd.DataFrame, matched: np.ndarray
) -> list[tuple[str, pd.Series]]:
    picked: list[tuple[str, pd.Series]] = []
    used_rows: set[int] = set()
    usable = preds[matched[preds["row"].to_numpy()]].copy()
    if usable.empty:
        return []
    for clip_id, slug in SHOWCASE_CLIPS:
        sub = usable[usable["clip"] == clip_id]
        if not sub.empty:
            row = sub.iloc[0]
            picked.append((slug, row))
            used_rows.add(int(row["row"]))
    if len(picked) < 6:
        for _, row in usable.iterrows():
            r_id = int(row["row"])
            if r_id in used_rows:
                continue
            cls_name = classes.CLASSES[int(row["label"])]
            slug = f"sample_{cls_name}_c{int(row['clip'])}"
            if any(s == slug for s, _ in picked):
                continue
            picked.append((slug, row))
            used_rows.add(r_id)
            if len(picked) >= 6:
                break
    return picked


def _render_showcase(
    run_dir: pathlib.Path,
    ckpt_name: str,
    preds_split: pd.DataFrame,
    members: list[pathlib.Path],
    out_dir: pathlib.Path,
    device: str,
    data_dir: pathlib.Path | None,
) -> list[dict[str, Any]]:
    crops_path = run_dir / "crops.npy"
    matched_path = run_dir / "matched.npy"
    ckpts = [
        m / f"{ckpt_name}.pt"
        for m in members
        if (m / f"{ckpt_name}.pt").is_file()
    ]
    if not (crops_path.is_file() and matched_path.is_file() and ckpts):
        return []
    matched = np.load(matched_path)
    picked = _select_showcase_rows(preds_split, matched)
    if not picked:
        return []

    crops = np.load(crops_path, mmap_mode="r")
    tracks_path = run_dir / "tracks.parquet"
    tracks_df = pd.read_parquet(tracks_path) if tracks_path.is_file() else None
    phys_path = run_dir / "physics.parquet"
    phys_df = pd.read_parquet(phys_path) if phys_path.is_file() else None

    rows_idx = np.array([int(r["row"]) for _, r in picked], dtype=np.int64)
    batch_crops = np.ascontiguousarray(crops[rows_idx])
    x_cpu = torch.from_numpy(batch_crops)

    attn_sum = None
    vsim_sum = None
    prob_sum = None
    res_used = vjepa.INPUT_RES

    for idx, ckpt_path in enumerate(ckpts):
        ckpt = torch.load(
            ckpt_path, map_location="cpu", weights_only=True, mmap=True
        )
        ckpt_head = ckpt["head"]
        encoder = backbone.from_checkpoint(ckpt)
        n_tokens = ckpt_head["pos"].shape[1]
        val_npz = ckpt_path.with_name(f"{ckpt_name}_val_probs.npz")
        res, pool = _infer_res_and_pool(n_tokens, val_npz)
        res_used = res

        phys_tensor = None
        if "phys_center" in ckpt_head and phys_df is not None:
            cols = list(physics.TOKEN_COLUMNS)
            if all(c in phys_df for c in cols):
                arr = phys_df[cols].to_numpy(np.float32)[rows_idx]
                phys_tensor = torch.from_numpy(np.ascontiguousarray(arr)).to(
                    device
                )

        n_layers = (
            int(ckpt_head["layer_logits"].shape[0])
            if "layer_logits" in ckpt_head
            else 1
        )
        multilayer = n_layers > 1
        head = head_lib.TokenHead(
            len(classes.CLASSES),
            n_tokens,
            encoder.embed_dim,
            n_physics=0 if phys_tensor is None else phys_tensor.shape[1],
            n_layers=n_layers,
        )
        train.load_for_inference(str(ckpt_path), encoder, head)
        encoder, head = encoder.to(device).eval(), head.to(device).eval()

        grid = res // vjepa.PATCH
        n_tubelets = augment.N_FRAMES // vjepa.TUBELET
        dev = torch.device(device)
        if dev.type == "cuda":
            amp_dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
            amp = torch.autocast("cuda", dtype=amp_dtype)
        elif dev.type == "mps":
            amp = torch.autocast("mps", dtype=torch.float16)
        else:
            amp = torch.autocast("cpu", enabled=False)
        with torch.no_grad(), amp:
            tok = backbone.pooled_tokens(
                encoder, x_cpu, res, pool=pool, multilayer=multilayer
            )
            if multilayer:
                lw = head.layer_logits.softmax(dim=0)
                tok = (tok * lw.view(1, -1, 1, 1)).sum(dim=1)
            h = head.inp(tok) + head.pos
            if phys_tensor is not None:
                h = torch.cat([h, head._physics_token(phys_tensor, len(h))], 1)
            h = head.enc(h)
            q = head.q.expand(len(h), -1, -1)
            attn_out, w = head.attn(
                q, h, h, need_weights=True, average_attn_weights=True
            )
            logits = head.head(attn_out[:, 0])
            probs = logits.float().softmax(1).cpu().numpy()
            tok_w = w[:, 0, :n_tokens].float().cpu()
            attn_map = _attention_to_patch_grid(tok_w, n_tubelets, grid, pool)

            if levjepa.is_levjepa(encoder):
                _, raw_p, _ = encoder(
                    vjepa.input_clips(x_cpu, res, torch.device(device))
                )
                raw_p = (
                    raw_p.float()
                    .view(len(x_cpu), n_tubelets, vjepa.TUBELET, grid, grid, -1)
                    .mean(2)
                )
            else:
                xc = vjepa.input_clips(
                    x_cpu, res, torch.device(device)
                ).transpose(1, 2)
                raw_p = (
                    encoder(xc)
                    .float()
                    .view(len(x_cpu), n_tubelets, grid, grid, -1)
                )
            norm_p = torch.nn.functional.normalize(raw_p, dim=-1)
            lo = max(0, grid // 2 - 1)
            hi = min(grid, lo + 2)
            centre = norm_p[:, :, lo:hi, lo:hi, :].mean(dim=(1, 2, 3))
            centre = torch.nn.functional.normalize(centre, dim=-1)
            vsim = (
                (norm_p * centre[:, None, None, None, :])
                .sum(dim=-1)
                .clamp(0.0, 1.0)
                .cpu()
                .numpy()
            )
        if idx == 0:
            attn_sum, vsim_sum, prob_sum = attn_map, vsim, probs
        else:
            attn_sum = attn_sum + attn_map
            vsim_sum = vsim_sum + vsim
            prob_sum = prob_sum + probs

    attn_avg = attn_sum / len(ckpts)
    vsim_avg = vsim_sum / len(ckpts)
    prob_avg = prob_sum / len(ckpts)

    showcase_dir = out_dir / "showcase"
    showcase_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for k, (slug, row) in enumerate(picked):
        crop = batch_crops[k]
        if crop.ndim == 4:
            inp_rgb = np.transpose(crop, (0, 2, 3, 1))
        else:
            inp_rgb = np.repeat(crop[..., None], 3, axis=3)
        inp_frames = [
            Image.fromarray(inp_rgb[t], mode="RGB") for t in range(len(inp_rgb))
        ]
        _save_webp_anim(inp_frames, showcase_dir / f"{slug}_input.webp")
        attn_frames = _upsample_heat_overlay(crop, attn_avg[k], sqrt_norm=True)
        vsim_frames = _upsample_heat_overlay(crop, vsim_avg[k], sqrt_norm=False)
        tub_ms = round(111 * len(inp_frames) / max(len(attn_frames), 1))
        _save_webp_anim(
            attn_frames, showcase_dir / f"{slug}_attn.webp", duration_ms=tub_ms
        )
        _save_webp_anim(
            vsim_frames, showcase_dir / f"{slug}_vsim.webp", duration_ms=tub_ms
        )

        has_clip = False
        if data_dir is not None and tracks_df is not None:
            tr_idx = int(tracks_df.iloc[int(row["row"])]["track"])
            has_clip = _render_raw_clip_anim(
                data_dir,
                int(row["clip"]),
                tr_idx,
                showcase_dir / f"{slug}_clip.webp",
            )

        top3 = np.argsort(-prob_avg[k])[:3]
        manifest.append(
            {
                "slug": slug,
                "row": int(row["row"]),
                "clip": int(row["clip"]),
                "site": int(row["site"]),
                "true_label": classes.CLASSES[int(row["label"])],
                "pooled_pred": classes.CLASSES[int(row["pred"])],
                "raw_top3": [
                    {
                        "class": classes.CLASSES[int(c)],
                        "prob": float(prob_avg[k, c]),
                    }
                    for c in top3
                ],
                "res": res_used,
                "has_raw_clip": has_clip,
            }
        )
    (showcase_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _write_summary_markdown(
    breakdown: dict[str, Any],
    run_label: str,
    base_label: str,
    out_dir: pathlib.Path,
) -> None:
    lines = [
        f"# {run_label} evaluation summary (`{breakdown['split']}`)",
        "",
        "| subset | model | tracks | units | precision | recall | F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, title in (
        ("all", "All tracks"),
        ("lepton35", "Lepton 3.5"),
        ("lepton3", "Lepton 3"),
    ):
        if key not in breakdown["subsets"]:
            continue
        c = breakdown["subsets"][key]
        lines.append(
            f"| {title} | **{run_label}** | {c['tracks']:,} | {c['units']} | "
            f"{c['precision']:.1f} | {c['recall']:.1f} | {c['f1']:.1f} |"
        )
        base_subs = breakdown.get("baseline_subsets", {})
        if key in base_subs:
            b = base_subs[key]
            lines.append(
                f"| {title} | {base_label} | {b['tracks']:,} | {b['units']} | "
                f"{b['precision']:.1f} | {b['recall']:.1f} | {b['f1']:.1f} |"
            )
    if "paired_deltas" in breakdown:
        lines.extend(["", "## Paired differences", ""])
        for key, d in breakdown["paired_deltas"].items():
            rd = d["recall_delta"]
            fd = d["f1_delta"]
            lines.append(
                f"- **{key}**: recall `{rd[0]:+.1f}` "
                f"[{rd[1]:+.1f}, {rd[2]:+.1f}], "
                f"F1 `{fd[0]:+.1f}` [{fd[1]:+.1f}, {fd[2]:+.1f}]"
            )
    lines.extend(
        [
            "",
            "## Per-class (`all`)",
            "",
            "| class | n | precision | recall | calls / true |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in breakdown["subsets"]["all"]["per_class"]:
        lines.append(
            f"| {row['class']} | {row['n_true']} | {row['precision']:.1f} | "
            f"{row['recall']:.1f} | {row['calls_per_true']:.2f} |"
        )
    (out_dir / "summary_tables.md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    """Generates figures, tables, and optional GPU showcase animations."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--checkpoint", default="ft2")
    ap.add_argument("--split", default="")
    ap.add_argument("--baseline-preds", type=pathlib.Path)
    ap.add_argument("--baseline-label", default="v6")
    ap.add_argument("--run-label", default="v7")
    ap.add_argument("--data", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--resamples", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default=device_lib.default())
    ap.add_argument("--no-showcase", action="store_true")
    args = ap.parse_args(argv)

    out_dir = args.out or (args.run / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = pd.read_parquet(args.run / f"{args.checkpoint}_preds.parquet")
    split = _choose_split(preds, args.split)
    sub = preds[(preds["split"] == split) & (preds["label"] >= 0)].copy()
    if sub.empty:
        raise ValueError(f"no labelled predictions for split {split!r}")

    yt, pt, cls_base, scored_mask = protocol.scored_calls(
        sub["label"].to_numpy(), sub["pred"].to_numpy(), split
    )
    units_m = sub["unit"].to_numpy()[scored_mask]
    rows_m = sub["row"].to_numpy()[scored_mask]
    m35 = _sensor_mask(args.run, rows_m)

    subset_masks = {"all": (np.ones(len(yt), dtype=bool), 1)}
    if m35 is not None:
        subset_masks["lepton35"] = (m35 == 1.0, 10)
        subset_masks["lepton3"] = (m35 == 0.0, 10)

    subsets: dict[str, Any] = {}
    for name, (mask, min_n) in subset_masks.items():
        if not mask.any():
            continue
        res = _subset_scores(
            yt[mask],
            pt[mask],
            units_m[mask],
            cls_base,
            split,
            min_n,
            args.resamples,
            args.seed,
        )
        if res is not None:
            subsets[name] = res

    breakdown: dict[str, Any] = {
        "run": str(args.run),
        "checkpoint": args.checkpoint,
        "split": split,
        "run_label": args.run_label,
        "baseline_label": args.baseline_label,
        "subsets": subsets,
    }

    if args.baseline_preds and args.baseline_preds.is_file():
        base_df = pd.read_parquet(args.baseline_preds)
        base_sub = base_df[
            (base_df["split"] == split) & (base_df["label"] >= 0)
        ]
        both = sub.merge(
            base_sub, on=["row", "clip"], suffixes=("_cur", "_base")
        )
        if not both.empty:
            if not (both["label_cur"] == both["label_base"]).all():
                raise ValueError(
                    "baseline predictions have different labels than the "
                    "current run"
                )
            by_cur, b_cur, cls_b, bm = protocol.scored_calls(
                both["label_cur"].to_numpy(), both["pred_cur"].to_numpy(), split
            )
            _, b_base, _, _ = protocol.scored_calls(
                both["label_base"].to_numpy(),
                both["pred_base"].to_numpy(),
                split,
            )
            bu = both["unit_cur"].to_numpy()[bm]
            br = both["row"].to_numpy()[bm]
            bm35 = _sensor_mask(args.run, br)
            b_masks = {"all": (np.ones(len(by_cur), dtype=bool), 1)}
            if bm35 is not None:
                b_masks["lepton35"] = (bm35 == 1.0, 10)
                b_masks["lepton3"] = (bm35 == 0.0, 10)
            base_subsets, paired = {}, {}
            for name, (mask, min_n) in b_masks.items():
                if not mask.any() or name not in subsets:
                    continue
                bs = _subset_scores(
                    by_cur[mask],
                    b_base[mask],
                    bu[mask],
                    cls_b,
                    split,
                    min_n,
                    args.resamples,
                    args.seed,
                )
                if bs is not None:
                    base_subsets[name] = bs
                    paired[name] = _paired_deltas(
                        by_cur[mask],
                        b_base[mask],
                        b_cur[mask],
                        bu[mask],
                        np.array(subsets[name]["classes"], dtype=int),
                        split,
                        args.resamples,
                        args.seed,
                    )
            if base_subsets:
                breakdown["baseline_subsets"] = base_subsets
                breakdown["paired_deltas"] = paired

    _plot_scoreboard(breakdown, args.run_label, args.baseline_label, out_dir)
    _plot_per_class(
        subsets["all"],
        breakdown.get("baseline_subsets", {}).get("all"),
        args.run_label,
        args.baseline_label,
        f"All tracks ({split}), per class",
        out_dir,
        "per_class_all",
    )
    if "lepton35" in subsets:
        _plot_per_class(
            subsets["lepton35"],
            breakdown.get("baseline_subsets", {}).get("lepton35"),
            args.run_label,
            args.baseline_label,
            f"Lepton 3.5 ({split}), per class",
            out_dir,
            "per_class_lepton35",
        )
    _plot_confusion(
        yt,
        pt,
        subsets["all"]["classes"],
        f"Confusion matrix ({args.run_label}, {split})",
        out_dir,
    )
    members = _discover_members(args.run, args.checkpoint)
    _plot_training_loss(members, out_dir)

    if not args.no_showcase:
        breakdown["showcase"] = _render_showcase(
            args.run,
            args.checkpoint,
            sub,
            members,
            out_dir,
            args.device,
            args.data,
        )

    (out_dir / "metrics_breakdown.json").write_text(
        json.dumps(breakdown, indent=2)
    )
    _write_summary_markdown(
        breakdown, args.run_label, args.baseline_label, out_dir
    )
    print(f"wrote figures and tables -> {out_dir}")


if __name__ == "__main__":
    main()
