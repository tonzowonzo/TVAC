"""Clip-level Cross-Track Attention Transformer (TVAC v8.2).

Refines per-track 19-class predictions across all tracks in the same clip using
a compact 2-layer Transformer encoder (~70K params, ~280 KB) over each track's
zero-mean log-probabilities and 8 clip-relative spatiotemporal/confidence
features (`start_t`, `duration`, `x_mean`, `y_mean`, `x_range`, `y_range`,
`n_points`, normalized entropy).
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import pandas as pd
import torch
from torch import nn

GEO_COLUMNS: tuple[str, ...] = (
    "start_t",
    "duration",
    "x_mean",
    "y_mean",
    "x_range",
    "y_range",
    "n_points",
)
N_GEO = len(GEO_COLUMNS) + 1  # +1 for normalized entropy


class ClipCrossTrackTransformer(nn.Module):
    """Residual 2-layer Transformer refining track logits within one clip."""

    def __init__(
        self,
        n_classes: int = 19,
        d_model: int = 64,
        nhead: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        """Initializes the cross-track residual Transformer.

        Args:
            n_classes: Number of output classes (19 for TVAC v8).
            d_model: Transformer hidden width.
            nhead: Number of self-attention heads.
            n_layers: Number of encoder layers.
            dropout: Dropout rate during training.
        """
        super().__init__()
        self.n_classes = n_classes
        self.d_model = d_model
        self.nhead = nhead
        self.n_layers = n_layers
        self.in_proj = nn.Sequential(
            nn.Linear(n_classes + N_GEO, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.out_proj = nn.Linear(d_model, n_classes)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        logp: torch.Tensor,
        geo: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Refines per-track zero-mean log-probabilities within each clip.

        Args:
            logp: Zero-mean log-probabilities `(B, T, n_classes)`.
            geo: Track spatiotemporal & entropy features `(B, T, 8)`.
            pad_mask: Boolean mask `(B, T)` where `True` marks padded slots.

        Returns:
            Refined logits `(B, T, n_classes)`.
        """
        h = self.in_proj(torch.cat([logp, geo], dim=-1))
        h = self.enc(h, src_key_padding_mask=pad_mask)
        return logp + self.out_proj(h)


def track_geometry_features(
    physics_df: pd.DataFrame | None,
    probs: np.ndarray,
) -> np.ndarray:
    """Builds the 8-feature spatiotemporal + confidence matrix `(N, 8)`.

    Args:
        physics_df: Optional DataFrame holding `GEO_COLUMNS` (missing columns
            or NaNs default to 0.0).
        probs: Per-track class probabilities `(N, C)`.

    Returns:
        float32 array of shape `(N, 8)`.
    """
    n = len(probs)
    g = np.zeros((n, N_GEO), dtype=np.float32)
    if physics_df is not None:
        for j, col in enumerate(GEO_COLUMNS):
            if col in physics_df.columns:
                vals = physics_df[col].to_numpy(dtype=np.float32)
                g[:, j] = np.nan_to_num(vals, nan=0.0)
    g[:, 0] = np.clip(g[:, 0] / 30.0, 0.0, 3.0)
    g[:, 1] = np.clip(g[:, 1] / 15.0, 0.0, 3.0)
    g[:, 4] = np.clip(g[:, 4] / 160.0, 0.0, 1.5)
    g[:, 5] = np.clip(g[:, 5] / 120.0, 0.0, 1.5)
    g[:, 6] = np.clip(np.log1p(np.maximum(g[:, 6], 0.0)) / 5.0, 0.0, 2.0)
    n_cls = max(probs.shape[-1], 2)
    ent = -(probs * np.log(np.clip(probs, 1e-6, 1.0))).sum(axis=-1) / np.log(
        float(n_cls)
    )
    g[:, 7] = ent.astype(np.float32)
    return g


def load_cross_track(
    path: str | os.PathLike[str],
    device: str = "cpu",
) -> ClipCrossTrackTransformer:
    """Loads a `ClipCrossTrackTransformer` from `.pt` or `.safetensors`.

    Args:
        path: Local checkpoint path (`.pt` or `.safetensors`).
        device: Target torch device.

    Returns:
        Loaded model in eval mode.
    """
    p = pathlib.Path(path)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(p), device="cpu")
        n_classes = int(state["out_proj.weight"].shape[0])
        d_model = int(state["out_proj.weight"].shape[1])
        model = ClipCrossTrackTransformer(n_classes=n_classes, d_model=d_model)
        model.load_state_dict(state)
    else:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        if "state_dict" in ckpt:
            model = ClipCrossTrackTransformer(
                n_classes=int(ckpt.get("n_classes", 19)),
                d_model=int(ckpt.get("d_model", 64)),
                nhead=int(ckpt.get("nhead", 4)),
                n_layers=int(ckpt.get("n_layers", 2)),
            )
            model.load_state_dict(ckpt["state_dict"])
        else:
            n_classes = int(ckpt["out_proj.weight"].shape[0])
            d_model = int(ckpt["out_proj.weight"].shape[1])
            model = ClipCrossTrackTransformer(
                n_classes=n_classes, d_model=d_model
            )
            model.load_state_dict(ckpt)
    return model.to(device).eval()


@torch.no_grad()
def apply_cross_track(
    probs: np.ndarray,
    clips: np.ndarray,
    model: ClipCrossTrackTransformer,
    *,
    physics_df: pd.DataFrame | None = None,
    geo: np.ndarray | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Applies cross-track attention across multi-track clips.

    Single-track clips are returned unchanged. Multi-track clips are grouped by
    clip ID, refined by `model`, and converted back to probabilities.

    Args:
        probs: Per-track class probabilities `(N, C)` (before prior scaling).
        clips: Clip ID per track `(N,)`.
        model: Eval-mode `ClipCrossTrackTransformer`.
        physics_df: Optional physics DataFrame aligned with `probs`.
        geo: Optional precomputed `(N, 8)` geometry array (overrides
            `physics_df`).
        batch_size: Number of multi-track clips per forward batch.

    Returns:
        Refined probability matrix `(N, C)` as float64.
    """
    out_p = np.asarray(probs, dtype=np.float64).copy()
    if len(out_p) < 2:
        return out_p
    dev = next(model.parameters()).device
    logp = np.log(np.clip(out_p, 1e-6, 1.0)).astype(np.float32)
    logp -= logp.mean(axis=-1, keepdims=True)
    geo_arr = (
        np.asarray(geo, dtype=np.float32)
        if geo is not None
        else track_geometry_features(physics_df, out_p)
    )

    clip_arr = np.asarray(clips, dtype=np.int64)
    order = np.argsort(clip_arr, kind="mergesort")
    splits = np.flatnonzero(np.diff(clip_arr[order])) + 1
    groups = [g for g in np.split(order, splits) if len(g) >= 2]
    if not groups:
        return out_p

    n_cls = out_p.shape[1]
    for start in range(0, len(groups), batch_size):
        chunk = groups[start : start + batch_size]
        max_len = max(len(g) for g in chunk)
        lp_b = np.zeros((len(chunk), max_len, n_cls), dtype=np.float32)
        g_b = np.zeros((len(chunk), max_len, N_GEO), dtype=np.float32)
        pm_b = np.ones((len(chunk), max_len), dtype=bool)
        for bi, g in enumerate(chunk):
            length = len(g)
            lp_b[bi, :length] = logp[g]
            gg = geo_arr[g].copy()
            gg[:, 0] -= gg[:, 0].min()
            g_b[bi, :length] = gg
            pm_b[bi, :length] = False
        logits_out = (
            model(
                torch.from_numpy(lp_b).to(dev),
                torch.from_numpy(g_b).to(dev),
                torch.from_numpy(pm_b).to(dev),
            )
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        for bi, g in enumerate(chunk):
            length = len(g)
            z = logits_out[bi, :length]
            z -= z.max(axis=-1, keepdims=True)
            e = np.exp(z)
            out_p[g] = e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)
    return out_p
