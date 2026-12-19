"""Causal Visit-Level Cross-Clip Transformer (TVAC v9.2 candidate).

Extends `tvac.fusion.cross_track` from single-clip to same-camera rolling
visits (default 5 min / 300 s, zero GPS) using a strict clip-causal attention
mask: each track in clip `c_i` (timestamp `t_i`) may attend ONLY to tracks in
the same clip (`c_j == c_i`) or strictly earlier clips (`t_j <= t_i`) within
the visit window — never future clips.

Includes `VisitRingBuffer` for streaming edge/Pi inference using a bounded
in-RAM history of track summaries (~29 floats per track).
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as dt
import os
import pathlib
import re

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from tvac.fusion import cross_track

N_VISIT_GEO = cross_track.N_GEO + 2  # +rel_visit_min, +log1p(clip_track_count)
DEFAULT_WINDOW_SEC = 300
DEFAULT_BLEND_ALPHA = 0.60
DEFAULT_HF_VISIT_URI = (
    "hf://tonzowonzo/TVAC/visit_cross_track/model.safetensors"
)
_TS_RE = re.compile(r"-(\d{8})-(\d{6})-")


def parse_clip_timestamps(paths: pd.Series | list[str]) -> np.ndarray:
    """Parses UTC UNIX timestamps from `.cptv` paths (`YYYYMMDD-HHMMSS`).

    Args:
        paths: Iterable or Series of clip file paths.

    Returns:
        int64 array of UTC timestamps in seconds (`0` when unparseable).
    """
    seq = list(paths.astype(str)) if isinstance(paths, pd.Series) else paths
    out = np.zeros(len(seq), dtype=np.int64)
    for idx, text in enumerate(seq):
        match = _TS_RE.search(str(text))
        if match is None:
            continue
        day_s, time_s = match.group(1), match.group(2)
        try:
            ts = dt.datetime(
                int(day_s[:4]),
                int(day_s[4:6]),
                int(day_s[6:8]),
                int(time_s[:2]),
                int(time_s[2:4]),
                int(time_s[4:6]),
                tzinfo=dt.UTC,
            ).timestamp()
            out[idx] = int(ts)
        except ValueError:
            out[idx] = 0
    return out


def assign_visits(
    devices: np.ndarray,
    clips: np.ndarray,
    timestamps: np.ndarray,
    window_sec: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Groups tracks on the same camera whose clips fall within `window_sec`.

    When `window_sec <= 0`, each unique clip ID forms its own visit.

    Args:
        devices: Camera/device identifier per track `(N,)`.
        clips: Clip ID per track `(N,)`.
        timestamps: Clip UNIX timestamps in seconds `(N,)`.
        window_sec: Maximum gap in seconds between consecutive clips in a visit.

    Returns:
        Tuple `(visit_ids, rel_visit_min)` aligned with the input rows.
    """
    n = len(clips)
    if window_sec <= 0:
        _, vid = np.unique(clips, return_inverse=True)
        return vid.astype(np.int64) + 1, np.zeros(n, dtype=np.float32)

    order = np.lexsort((clips, timestamps, devices.astype(str)))
    visit_ids = np.zeros(n, dtype=np.int64)
    rel_min = np.zeros(n, dtype=np.float32)

    cur_vid = 0
    prev_dev: str | None = None
    prev_ts = -(10**12)
    visit_start_ts = 0
    for idx in order:
        dev = str(devices[idx])
        ts = int(timestamps[idx])
        new_visit = (
            dev != prev_dev
            or ts == 0
            or prev_ts == 0
            or (ts - prev_ts) > window_sec
        )
        if new_visit:
            cur_vid += 1
            visit_start_ts = ts
        visit_ids[idx] = cur_vid
        rel_min[idx] = (
            float(max(0, ts - visit_start_ts)) / 60.0 if ts > 0 else 0.0
        )
        prev_dev = dev
        prev_ts = ts
    return visit_ids, rel_min


def build_causal_mask(
    timestamps: np.ndarray,
    clips: np.ndarray,
    pad_mask: np.ndarray,
) -> np.ndarray:
    """Builds a block-causal additive float attention mask `(B, L, L)`.

    Track `i` may attend to track `j` iff `j` is non-padded AND either
    `clips[j] == clips[i]` (same clip) or `timestamps[j] <= timestamps[i]`
    (past clip). Self-attention is always enabled so padded queries never
    produce NaN softmax weights.

    Args:
        timestamps: Batch timestamps `(B, L)` as int64.
        clips: Batch integer clip IDs `(B, L)` as int64.
        pad_mask: Boolean padding mask `(B, L)` where `True` marks padding.

    Returns:
        float32 additive mask `(B, L, L)` with `0.0` allowed and `-1e9` blocked.
    """
    ti = timestamps[:, :, None]
    tj = timestamps[:, None, :]
    ci = clips[:, :, None]
    cj = clips[:, None, :]
    allowed = ((tj <= ti) | (cj == ci)) & (~pad_mask[:, None, :])
    eye = np.eye(timestamps.shape[1], dtype=bool)[None, :, :]
    allowed = allowed | eye
    return np.where(allowed, 0.0, -1e9).astype(np.float32)


def visit_geometry_features(
    physics_df: pd.DataFrame | None,
    probs: np.ndarray,
    clips: np.ndarray,
    rel_min: np.ndarray,
) -> np.ndarray:
    """Builds the 10-feature visit spatiotemporal + confidence matrix `(N, 10)`.

    Args:
        physics_df: Optional physics DataFrame containing
            `cross_track.GEO_COLUMNS`.
        probs: Per-track class probabilities `(N, C)`.
        clips: Clip ID per track `(N,)`.
        rel_min: Minutes elapsed since visit start `(N,)`.

    Returns:
        float32 feature array `(N, 10)`.
    """
    base = cross_track.track_geometry_features(physics_df, probs)
    geo = np.zeros((len(probs), N_VISIT_GEO), dtype=np.float32)
    geo[:, : cross_track.N_GEO] = base
    geo[:, 8] = np.clip(rel_min.astype(np.float32) / 10.0, 0.0, 3.0)
    _, clip_inv, clip_cnt = np.unique(
        clips, return_inverse=True, return_counts=True
    )
    geo[:, 9] = np.log1p(clip_cnt[clip_inv].astype(np.float32)) / 3.0
    return geo


class CausalVisitTransformer(nn.Module):
    """Residual 2-layer Transformer over same-camera visits (~72K params)."""

    def __init__(
        self,
        n_classes: int = 19,
        n_geo: int = N_VISIT_GEO,
        d_model: int = 64,
        nhead: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        """Initializes the causal visit-level cross-clip Transformer.

        Args:
            n_classes: Number of output classes (19 for TVAC v8/v9).
            n_geo: Number of per-track geometry/temporal scalar features (10).
            d_model: Transformer hidden dimension.
            nhead: Number of self-attention heads.
            n_layers: Number of encoder layers.
            dropout: Dropout rate during training.
        """
        super().__init__()
        self.n_classes = n_classes
        self.n_geo = n_geo
        self.d_model = d_model
        self.nhead = nhead
        self.n_layers = n_layers
        self.in_proj = nn.Sequential(
            nn.Linear(n_classes + n_geo, d_model),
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
        pad_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refines per-track zero-mean log-probabilities within a visit.

        Args:
            logp: Zero-mean log-probabilities `(B, L, n_classes)`.
            geo: Visit geometry & temporal features `(B, L, n_geo)`.
            pad_mask: Optional boolean mask `(B, L)` (`True` = padded). Ignored
                when `attn_mask` already masks out padded keys.
            attn_mask: Optional float additive mask `(B, L, L)` with `0.0`
                allowed and `-1e9` blocked.

        Returns:
            Refined logits `(B, L, n_classes)`.
        """
        h = self.in_proj(torch.cat([logp, geo], dim=-1))
        if attn_mask is not None:
            bsz, seq_len, _ = attn_mask.shape
            mask = (
                attn_mask.unsqueeze(1)
                .expand(bsz, self.nhead, seq_len, seq_len)
                .reshape(bsz * self.nhead, seq_len, seq_len)
            )
            h = self.enc(h, mask=mask)
        else:
            h = self.enc(h, src_key_padding_mask=pad_mask)
        return logp + self.out_proj(h)


def load_visit_cross_track(
    path: str | os.PathLike[str],
    device: str = "cpu",
) -> CausalVisitTransformer:
    """Loads a `CausalVisitTransformer` from `.pt` or `.safetensors`.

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
        n_geo = int(state["in_proj.0.weight"].shape[1]) - n_classes
        model = CausalVisitTransformer(
            n_classes=n_classes, n_geo=n_geo, d_model=d_model
        )
        model.load_state_dict(state)
    else:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        if "state_dict" in ckpt:
            model = CausalVisitTransformer(
                n_classes=int(ckpt.get("n_classes", 19)),
                n_geo=int(ckpt.get("n_geo", N_VISIT_GEO)),
                d_model=int(ckpt.get("d_model", 64)),
                nhead=int(ckpt.get("nhead", 4)),
                n_layers=int(ckpt.get("n_layers", 2)),
            )
            model.load_state_dict(ckpt["state_dict"])
        else:
            n_classes = int(ckpt["out_proj.weight"].shape[0])
            d_model = int(ckpt["out_proj.weight"].shape[1])
            n_geo = int(ckpt["in_proj.0.weight"].shape[1]) - n_classes
            model = CausalVisitTransformer(
                n_classes=n_classes, n_geo=n_geo, d_model=d_model
            )
            model.load_state_dict(ckpt)
    return model.to(device).eval()


def blend_visit_probs(
    probs_visit: np.ndarray,
    probs_clip0: np.ndarray,
    alpha: float = DEFAULT_BLEND_ALPHA,
) -> np.ndarray:
    """Interpolates visit-level and single-clip probabilities in logit space.

    Args:
        probs_visit: Causal visit-refined probabilities `(N, C)`.
        probs_clip0: Single-clip refined probabilities `(N, C)`.
        alpha: Weight on visit-level log-probs in `[0.0, 1.0]` (default `0.60`).

    Returns:
        Blended float64 probability matrix `(N, C)`.
    """
    if alpha >= 1.0:
        return np.asarray(probs_visit, dtype=np.float64)
    if alpha <= 0.0:
        return np.asarray(probs_clip0, dtype=np.float64)
    lp_v = np.log(np.clip(probs_visit, 1e-7, 1.0))
    lp_0 = np.log(np.clip(probs_clip0, 1e-7, 1.0))
    lg = alpha * lp_v + (1.0 - alpha) * lp_0
    lg -= lg.max(axis=-1, keepdims=True)
    exps = np.exp(lg)
    return exps / np.maximum(exps.sum(axis=-1, keepdims=True), 1e-12)


class DynamicCausalVisitONNX(nn.Module):
    """Pure-PyTorch dynamic-L wrapper for TorchScript/ONNX export.

    Avoids `nn.MultiheadAttention` static-shape Reshape baking by implementing
    multi-head attention with `-1` reshapes, yielding exact FP32 parity across
    arbitrary sequence lengths `L >= 1`.
    """

    def __init__(self, src: CausalVisitTransformer) -> None:
        """Wraps a trained `CausalVisitTransformer` for dynamic-L export.

        Args:
            src: Trained `CausalVisitTransformer` on CPU in eval mode.
        """
        super().__init__()
        self.src = src
        self.d_model = src.d_model
        self.nhead = src.nhead
        self.head_dim = src.d_model // src.nhead

    def _mha(
        self,
        layer: nn.TransformerEncoderLayer,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz = x.shape[0]
        qkv = F.linear(
            x, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias
        )
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(bsz, -1, self.nhead, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, -1, self.nhead, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, -1, self.nhead, self.head_dim).transpose(1, 2)
        scale = float(self.head_dim) ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        scores = scores + attn_mask.unsqueeze(1)
        weights = torch.softmax(scores, dim=-1)
        out = (
            torch.matmul(weights, v)
            .transpose(1, 2)
            .reshape(bsz, -1, self.d_model)
        )
        return F.linear(
            out, layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias
        )

    def forward(
        self,
        logp: torch.Tensor,
        geo: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Runs dynamic-L causal visit inference for ONNX Runtime.

        Args:
            logp: Zero-mean log-probabilities `(B, L, n_classes)`.
            geo: Visit geometry/temporal features `(B, L, n_geo)`.
            attn_mask: Additive causal mask `(B, L, L)` (`0.0` or `-1e9`).

        Returns:
            Refined logits `(B, L, n_classes)`.
        """
        h = self.src.in_proj(torch.cat([logp, geo], dim=-1))
        for layer in self.src.enc.layers:
            assert isinstance(layer, nn.TransformerEncoderLayer)
            h = h + self._mha(layer, layer.norm1(h), attn_mask)
            h2 = layer.norm2(h)
            h = h + layer.linear2(F.gelu(layer.linear1(h2)))
        return logp + self.src.out_proj(h)


def export_visit_onnx(
    model: CausalVisitTransformer,
    out_path: str | os.PathLike[str],
    opset_version: int = 17,
) -> pathlib.Path:
    """Exports `CausalVisitTransformer` to a dynamic-L ONNX model.

    Args:
        model: Trained `CausalVisitTransformer`.
        out_path: Destination `.onnx` file path.
        opset_version: ONNX opset version (default 17).

    Returns:
        Path to the written ONNX file.
    """
    dst = pathlib.Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    wrapper = DynamicCausalVisitONNX(model.cpu().eval()).eval()
    dummy_lp = torch.zeros(1, 5, model.n_classes, dtype=torch.float32)
    dummy_geo = torch.zeros(1, 5, model.n_geo, dtype=torch.float32)
    dummy_am = torch.zeros(1, 5, 5, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (dummy_lp, dummy_geo, dummy_am),
        str(dst),
        input_names=["logp", "geo", "attn_mask"],
        output_names=["logits"],
        dynamic_axes={
            "logp": {0: "B", 1: "L"},
            "geo": {0: "B", 1: "L"},
            "attn_mask": {0: "B", 1: "L", 2: "L"},
            "logits": {0: "B", 1: "L"},
        },
        opset_version=opset_version,
        dynamo=False,
    )
    return dst


@torch.no_grad()
def _run_visit_pass(
    probs: np.ndarray,
    devices: np.ndarray,
    clips: np.ndarray,
    timestamps: np.ndarray,
    model: CausalVisitTransformer,
    *,
    physics_df: pd.DataFrame | None = None,
    window_sec: int = DEFAULT_WINDOW_SEC,
    causal: bool = True,
    max_seq_len: int = 64,
    batch_size: int = 256,
) -> np.ndarray:
    """Single-pass visit or single-clip inference helper."""
    out_p = np.asarray(probs, dtype=np.float64).copy()
    if len(out_p) == 0:
        return out_p

    dev = next(model.parameters()).device
    vid, rel_min = assign_visits(devices, clips, timestamps, window_sec)
    logp = np.log(np.clip(out_p, 1e-7, 1.0)).astype(np.float32)
    logp -= logp.mean(axis=-1, keepdims=True)
    geo = visit_geometry_features(physics_df, out_p, clips, rel_min)
    _, clip_int = np.unique(clips, return_inverse=True)

    order = np.lexsort((clip_int, timestamps, vid))
    splits = np.flatnonzero(np.diff(vid[order])) + 1
    groups: list[np.ndarray] = []
    for grp in np.split(order, splits):
        for start in range(0, len(grp), max_seq_len):
            groups.append(grp[start : start + max_seq_len])

    n_cls = out_p.shape[1]
    for start in range(0, len(groups), batch_size):
        chunk = groups[start : start + batch_size]
        max_t = max(len(g) for g in chunk)
        bsz = len(chunk)
        lp_b = np.zeros((bsz, max_t, n_cls), dtype=np.float32)
        g_b = np.zeros((bsz, max_t, N_VISIT_GEO), dtype=np.float32)
        pad_b = np.ones((bsz, max_t), dtype=bool)
        ts_b = np.zeros((bsz, max_t), dtype=np.int64)
        cl_b = np.zeros((bsz, max_t), dtype=np.int64)
        for bi, g in enumerate(chunk):
            length = len(g)
            lp_b[bi, :length] = logp[g]
            g_b[bi, :length] = geo[g]
            pad_b[bi, :length] = False
            ts_b[bi, :length] = timestamps[g]
            cl_b[bi, :length] = clip_int[g]
        am = None
        if causal and window_sec > 0:
            am = torch.from_numpy(build_causal_mask(ts_b, cl_b, pad_b)).to(dev)
        pad_t = None if am is not None else torch.from_numpy(pad_b).to(dev)
        logits_out = (
            model(
                torch.from_numpy(lp_b).to(dev),
                torch.from_numpy(g_b).to(dev),
                pad_mask=pad_t,
                attn_mask=am,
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


@torch.no_grad()
def apply_visit_cross_track(
    probs: np.ndarray,
    devices: np.ndarray,
    clips: np.ndarray,
    timestamps: np.ndarray,
    model: CausalVisitTransformer,
    *,
    physics_df: pd.DataFrame | None = None,
    window_sec: int = DEFAULT_WINDOW_SEC,
    causal: bool = True,
    blend_alpha: float = DEFAULT_BLEND_ALPHA,
    max_seq_len: int = 64,
    batch_size: int = 256,
) -> np.ndarray:
    """Applies causal visit-level cross-clip attention chronologically.

    When `0 < blend_alpha < 1` and `window_sec > 0`, interpolates visit-level
    and single-clip (`window_sec=0`) logits (`alpha * visit + (1-alpha) * clip`)
    to retain ~90% of the PF2050 F1 gain while protecting species-switch clips.

    Args:
        probs: Per-track class probabilities `(N, C)` (before prior scaling).
        devices: Camera/device identifier per track `(N,)`.
        clips: Clip ID per track `(N,)`.
        timestamps: Clip UNIX timestamps in seconds `(N,)`.
        model: Eval-mode `CausalVisitTransformer`.
        physics_df: Optional physics DataFrame aligned with `probs`.
        window_sec: Visit grouping gap in seconds (`300` = 5 min default).
        causal: If `True`, enforces strict past-only block-causal attention.
        blend_alpha: Logit interpolation weight on visit context (default 0.60).
        max_seq_len: Maximum tracks per attention chunk.
        batch_size: Number of visit chunks per forward pass.

    Returns:
        Refined probability matrix `(N, C)` as float64.
    """
    if window_sec <= 0 or blend_alpha <= 0.0:
        return _run_visit_pass(
            probs,
            devices,
            clips,
            timestamps,
            model,
            physics_df=physics_df,
            window_sec=0,
            causal=False,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
        )
    p_visit = _run_visit_pass(
        probs,
        devices,
        clips,
        timestamps,
        model,
        physics_df=physics_df,
        window_sec=window_sec,
        causal=causal,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
    )
    if blend_alpha >= 1.0:
        return p_visit
    p_clip0 = _run_visit_pass(
        probs,
        devices,
        clips,
        timestamps,
        model,
        physics_df=physics_df,
        window_sec=0,
        causal=False,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
    )
    return blend_visit_probs(p_visit, p_clip0, alpha=blend_alpha)


@dataclasses.dataclass
class _BufferedClip:
    """Compact in-RAM summary of one past clip for streaming edge inference."""

    clip_id: int
    timestamp: int
    logp: np.ndarray  # (T_c, C) float32
    geo_base: np.ndarray  # (T_c, 8) float32
    clip_cnt_feat: float


class VisitRingBuffer:
    """Bounded rolling RAM buffer for causal edge/Pi visit inference.

    Retains only the last `window_sec` seconds (default 5 min / 300 s) of
    compact per-track summaries (`29` floats/track, ~2.3 KB for 20 tracks) in
    memory — zero disk state, zero GPS, and strictly causal (past-only).
    """

    def __init__(
        self,
        model: CausalVisitTransformer,
        *,
        window_sec: int = DEFAULT_WINDOW_SEC,
        blend_alpha: float = DEFAULT_BLEND_ALPHA,
        max_tracks: int = 64,
    ) -> None:
        """Initializes an empty rolling visit buffer for one camera stream.

        Args:
            model: Eval-mode `CausalVisitTransformer`.
            window_sec: Rolling retention window in seconds (`300` = 5 min).
            blend_alpha: Logit weight on visit context vs single-clip (`0.60`).
            max_tracks: Hard cap on buffered + current tracks per forward pass.
        """
        self.model = model.eval()
        self.window_sec = int(window_sec)
        self.blend_alpha = float(blend_alpha)
        self.max_tracks = int(max_tracks)
        self._clips: collections.deque[_BufferedClip] = collections.deque()
        self._visit_start_ts: int | None = None
        self._last_ts: int | None = None
        self._next_clip_id = 1

    def reset(self) -> None:
        """Clears all buffered history."""
        self._clips.clear()
        self._visit_start_ts = None
        self._last_ts = None

    def _evict_expired(self, now_ts: int) -> None:
        """Drops buffered clips when the gap exceeds `window_sec`."""
        if self._last_ts is not None and (
            now_ts < self._last_ts or (now_ts - self._last_ts) > self.window_sec
        ):
            self.reset()
            return
        while (
            self._clips
            and (now_ts - self._clips[0].timestamp) > self.window_sec
        ):
            self._clips.popleft()
        if not self._clips:
            self._visit_start_ts = None

    @torch.no_grad()
    def step(
        self,
        probs: np.ndarray,
        timestamp: int,
        *,
        physics_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Refines one newly finished clip using strictly past buffered clips.

        Args:
            probs: Per-track probabilities `(T, C)` for the new clip.
            timestamp: Clip UNIX timestamp in seconds.
            physics_df: Optional physics DataFrame for the new clip's tracks.

        Returns:
            Refined probabilities `(T, C)` as float64 for the current clip.
        """
        arr = np.asarray(probs, dtype=np.float64)
        n_cur = len(arr)
        if n_cur == 0:
            return arr.copy()

        self._evict_expired(int(timestamp))
        if self._visit_start_ts is None:
            self._visit_start_ts = int(timestamp)

        logp_cur = np.log(np.clip(arr, 1e-7, 1.0)).astype(np.float32)
        logp_cur -= logp_cur.mean(axis=-1, keepdims=True)
        geo_base_cur = cross_track.track_geometry_features(physics_df, arr)
        clip_cnt_feat = float(np.log1p(float(n_cur)) / 3.0)
        cur_entry = _BufferedClip(
            clip_id=self._next_clip_id,
            timestamp=int(timestamp),
            logp=logp_cur,
            geo_base=geo_base_cur,
            clip_cnt_feat=clip_cnt_feat,
        )
        self._next_clip_id += 1
        self._clips.append(cur_entry)
        self._last_ts = int(timestamp)

        # Trim oldest clips if total track count exceeds max_tracks.
        while (
            len(self._clips) > 1
            and sum(len(c.logp) for c in self._clips) > self.max_tracks
        ):
            self._clips.popleft()

        lp_parts: list[np.ndarray] = []
        geo_parts: list[np.ndarray] = []
        ts_parts: list[np.ndarray] = []
        cl_parts: list[np.ndarray] = []
        for entry in self._clips:
            t_c = len(entry.logp)
            rel_m = float(max(0, entry.timestamp - self._visit_start_ts)) / 60.0
            g_c = np.zeros((t_c, N_VISIT_GEO), dtype=np.float32)
            g_c[:, : cross_track.N_GEO] = entry.geo_base
            g_c[:, 8] = float(np.clip(rel_m / 10.0, 0.0, 3.0))
            g_c[:, 9] = entry.clip_cnt_feat
            lp_parts.append(entry.logp)
            geo_parts.append(g_c)
            ts_parts.append(np.full(t_c, entry.timestamp, dtype=np.int64))
            cl_parts.append(np.full(t_c, entry.clip_id, dtype=np.int64))

        lp_all = np.concatenate(lp_parts, axis=0)[None, :, :]
        geo_all = np.concatenate(geo_parts, axis=0)[None, :, :]
        ts_all = np.concatenate(ts_parts, axis=0)[None, :]
        cl_all = np.concatenate(cl_parts, axis=0)[None, :]
        pad_all = np.zeros_like(ts_all, dtype=bool)
        am = build_causal_mask(ts_all, cl_all, pad_all)

        dev = next(self.model.parameters()).device
        logits = (
            self.model(
                torch.from_numpy(lp_all).to(dev),
                torch.from_numpy(geo_all).to(dev),
                attn_mask=torch.from_numpy(am).to(dev),
            )[0, -n_cur:]
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        logits -= logits.max(axis=-1, keepdims=True)
        exps = np.exp(logits)
        p_visit = exps / np.maximum(exps.sum(axis=-1, keepdims=True), 1e-12)
        if len(self._clips) <= 1 or self.blend_alpha >= 1.0:
            return p_visit

        # Single-clip pass for logit interpolation (rel_min = 0.0).
        g_cur = np.zeros((n_cur, N_VISIT_GEO), dtype=np.float32)
        g_cur[:, : cross_track.N_GEO] = geo_base_cur
        g_cur[:, 9] = clip_cnt_feat
        logits0 = (
            self.model(
                torch.from_numpy(logp_cur[None, :, :]).to(dev),
                torch.from_numpy(g_cur[None, :, :]).to(dev),
            )[0]
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        logits0 -= logits0.max(axis=-1, keepdims=True)
        exps0 = np.exp(logits0)
        p_clip0 = exps0 / np.maximum(exps0.sum(axis=-1, keepdims=True), 1e-12)
        return blend_visit_probs(p_visit, p_clip0, alpha=self.blend_alpha)


def corrupt_visit_logp(
    logp: np.ndarray,
    geo: np.ndarray,
    corrupt_prob: float,
    noise_std: float = 0.75,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly degrades a subset of tracks inside a multi-track visit.

    Simulates blurry/distant/low-confidence tracks inside an otherwise clean
    visit so `CausalVisitTransformer` learns to rescue uncertain tracks from
    clean sibling tracks rather than relying only on self-logits. Always keeps
    at least one clean anchor track in sequences of length >= 2.

    Args:
        logp: Zero-mean log-probabilities `(L, C)`.
        geo: Visit geometry features `(L, N_VISIT_GEO)` where col 7 is entropy.
        corrupt_prob: Per-track corruption probability in `[0, 1)`.
        noise_std: Standard deviation of additive Gaussian logit noise.
        rng: Optional NumPy random generator.

    Returns:
        Tuple `(corrupted_logp, updated_geo)` as float32 arrays.
    """
    length = len(logp)
    if length < 2 or corrupt_prob <= 0.0:
        return logp, geo
    gen = rng if rng is not None else np.random.default_rng()
    mask = gen.random(length) < corrupt_prob
    if not mask.any():
        return logp, geo
    if mask.all():
        mask[int(gen.integers(0, length))] = False

    lp_out = logp.astype(np.float32, copy=True)
    geo_out = geo.astype(np.float32, copy=True)
    idx = np.flatnonzero(mask)
    scales = gen.uniform(0.15, 0.55, size=(len(idx), 1)).astype(np.float32)
    noise = gen.normal(0.0, noise_std, size=(len(idx), logp.shape[1])).astype(
        np.float32
    )
    corrupted = lp_out[idx] * scales + noise
    corrupted -= corrupted.mean(axis=-1, keepdims=True)
    lp_out[idx] = corrupted

    # Recompute normalized entropy (geo column 7) to match corrupted logits.
    shifted = corrupted - corrupted.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.maximum(exps.sum(axis=-1, keepdims=True), 1e-12)
    n_cls = max(logp.shape[1], 2)
    ent = -(probs * np.log(np.clip(probs, 1e-6, 1.0))).sum(axis=-1) / np.log(
        float(n_cls)
    )
    geo_out[idx, 7] = ent.astype(np.float32)
    return lp_out, geo_out


def pool_visit_ood_scores(
    scores: np.ndarray,
    devices: np.ndarray,
    clips: np.ndarray,
    timestamps: np.ndarray,
    window_sec: int = DEFAULT_WINDOW_SEC,
    half_life_sec: float = 120.0,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Causally pools per-track OOD scores across same-camera visits.

    For each track `i`, computes a recency-weighted average over all tracks `j`
    in the same visit with `clips[j] == clips[i]` or `timestamps[j] <=
    timestamps[i]` (strictly past-or-present; never peeks at future clips).

    Args:
        scores: Per-track scalar OOD scores `(N,)` (higher = more OOD).
        devices: Camera/device identifier per track `(N,)`.
        clips: Clip ID per track `(N,)`.
        timestamps: Clip UNIX timestamps in seconds `(N,)`.
        window_sec: Maximum visit gap in seconds (<= 0 pools within clip only).
        half_life_sec: Exponential recency half-life in seconds.
        weights: Optional non-negative per-track quality weights `(N,)`.

    Returns:
        float64 array of causally pooled visit-level OOD scores `(N,)`.
    """
    sc = np.asarray(scores, dtype=np.float64)
    n = len(sc)
    if n == 0:
        return sc.copy()
    w_all = (
        np.ones(n, dtype=np.float64)
        if weights is None
        else np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    )
    vid, _ = assign_visits(devices, clips, timestamps, window_sec=window_sec)
    out = np.empty(n, dtype=np.float64)
    decay = np.log(2.0) / max(float(half_life_sec), 1.0)

    order = np.argsort(vid, kind="mergesort")
    splits = np.flatnonzero(np.diff(vid[order])) + 1
    for grp in np.split(order, splits):
        ts_g = timestamps[grp].astype(np.float64)
        cl_g = clips[grp]
        sc_g = sc[grp]
        w_g = w_all[grp]
        for loc_i, orig_i in enumerate(grp):
            t_i = ts_g[loc_i]
            c_i = cl_g[loc_i]
            allowed = (cl_g == c_i) | (ts_g <= t_i)
            dt_sec = np.maximum(0.0, t_i - ts_g)
            rec = np.where(cl_g == c_i, 1.0, np.exp(-decay * dt_sec))
            eff_w = np.where(allowed, w_g * rec, 0.0)
            denom = float(eff_w.sum())
            out[orig_i] = (
                float((eff_w * sc_g).sum() / denom)
                if denom > 0.0
                else float(sc_g[loc_i])
            )
    return out
