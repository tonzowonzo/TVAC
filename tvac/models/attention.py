"""TokenHead cross-attention heatmaps and attention-guided bbox refinement.

Extracts the learned query cross-attention weights from a trained `TokenHead`
over the visual tokens, unpacks them onto the `(n_tubelets, grid, grid)`
spatiotemporal grid (supporting both `grid` and `foveated` pooling), and uses
the attention centroid and temporal profile to re-center drifted tracker boxes
or trim empty leading/trailing frames without extra training.
"""

import dataclasses

import numpy as np
import torch

from tvac.data import crops
from tvac.data import hdf5
from tvac.data import thermal
from tvac.features import physics
from tvac.models import augment
from tvac.models import classify
from tvac.models import vjepa


@dataclasses.dataclass(frozen=True)
class AttentionMap:
    """Spatial-temporal attention summary for one classified track.

    Attributes:
        probs: Class probabilities `(n_classes,)`.
        heatmap: Spatial-temporal attention `(n_tubelets, grid, grid)`.
        temporal: Total visual attention per tubelet `(n_tubelets,)`.
        centroid_xy: Attention-weighted spatial centroid `(cx, cy)` in
            `[0, grid - 1]`.
        offset_cells: Distance of `centroid_xy` from crop centre
            `((grid - 1) / 2, (grid - 1) / 2)` in patch-grid cells.
        border_mass: Share of visual attention on the outermost 1-cell border
            rim (high values indicate a too-tight crop that needs zoom-out).
        phys_weight: Share of cross-attention placed on the physics token.
    """

    probs: np.ndarray
    heatmap: np.ndarray
    temporal: np.ndarray
    centroid_xy: tuple[float, float]
    offset_cells: float
    border_mass: float
    phys_weight: float


def unpack_attention(
    vis_weights: np.ndarray,
    n_tubelets: int,
    grid: int,
    pool: str,
) -> np.ndarray:
    """Unpacks visual token attention weights onto `(n_tubelets, grid, grid)`.

    Args:
        vis_weights: 1-D attention weights over the visual tokens.
        n_tubelets: Temporal tubelet count (`T // 2`).
        grid: Spatial patch grid side (`res // 16`).
        pool: Pooling layout (`"grid"` or `"foveated"`).

    Returns:
        float32 heatmap of shape `(n_tubelets, grid, grid)`.

    Raises:
        ValueError: If `pool` is unknown or `vis_weights` length mismatches.
    """
    if pool == "grid":
        side = grid // vjepa.POOL
        expected = n_tubelets * side * side
        if len(vis_weights) != expected:
            raise ValueError(
                f"expected {expected} grid weights, got {len(vis_weights)}"
            )
        w = vis_weights.reshape(n_tubelets, side, side).astype(np.float32)
        p = vjepa.POOL
        return np.repeat(np.repeat(w / (p * p), p, axis=1), p, axis=2)

    if pool == "foveated":
        n_outer, n_inner = vjepa._fovea_counts(grid)
        expected = n_tubelets * (n_outer + n_inner)
        if len(vis_weights) != expected:
            raise ValueError(
                f"expected {expected} foveated weights, got {len(vis_weights)}"
            )
        _, outer_tbl, inner_tbl = vjepa._fovea_tables(grid)
        outer_np = outer_tbl.numpy()
        inner_np = inner_tbl.numpy()
        tot_o = n_tubelets * n_outer
        w_outer = vis_weights[:tot_o].reshape(n_tubelets, n_outer)
        w_inner = vis_weights[tot_o:].reshape(n_tubelets, n_inner)
        heat = np.zeros((n_tubelets, grid * grid), dtype=np.float32)
        scale = float(vjepa.POOL * vjepa.POOL)
        for t in range(n_tubelets):
            for j in range(n_outer):
                heat[t, outer_np[j]] = w_outer[t, j] / scale
            heat[t, inner_np] = w_inner[t]
        return heat.reshape(n_tubelets, grid, grid)

    raise ValueError(f"unknown pool {pool!r}; use one of {vjepa.POOLING}")


def _spatial_centroid(heatmap: np.ndarray) -> tuple[float, float, float]:
    mean_map = heatmap.mean(axis=0)
    grid = mean_map.shape[0]
    ys, xs = np.mgrid[0:grid, 0:grid]
    tot = float(mean_map.sum())
    centre = (grid - 1) / 2.0
    if tot <= 1e-12:
        return centre, centre, 0.0
    cx = float((mean_map * xs).sum() / tot)
    cy = float((mean_map * ys).sum() / tot)
    dist = float(np.hypot(cx - centre, cy - centre))
    return cx, cy, dist


def _border_mass(heatmap: np.ndarray, ring: int = 1) -> float:
    mean_map = heatmap.mean(axis=0)
    tot = float(mean_map.sum())
    if tot <= 1e-12:
        return 0.0
    mask = np.ones_like(mean_map, dtype=bool)
    mask[ring:-ring, ring:-ring] = False
    return float(mean_map[mask].sum() / tot)


@torch.no_grad()
def track_attention(
    model: classify.LoadedModel,
    clip: hdf5.Clip,
    regions: np.ndarray,
    *,
    min_window: int = classify.DEFAULT_MIN_WINDOW,
    fps: float = classify.DEFAULT_FPS,
) -> AttentionMap:
    """Computes `TokenHead` cross-attention heatmap for one track.

    Args:
        model: Loaded TVAC encoder + head.
        clip: Loaded HDF5 or CPTV clip.
        regions: Usable track boxes `(n, 7)` from `crops.usable_regions`.
        min_window: Minimum v3 crop window in frame pixels.
        fps: Clip frame rate for motion features.

    Returns:
        `AttentionMap` with probabilities, `(n_tubelets, grid, grid)` heatmap,
        temporal weights, spatial centroid, offset distance, and physics weight.
    """
    dev = next(model.head.parameters()).device
    scale = thermal.kelvin_scale(clip.thermals[0])
    bg = crops.clip_background(clip.thermals, clip.ffc_frames)
    tube = crops.track_tube_v3(
        clip.thermals,
        regions,
        scale,
        bg,
        n_out=augment.N_FRAMES,
        side=crops.V3_VIEW,
        min_window=min_window,
    )
    x = torch.from_numpy(tube[None])
    tok = vjepa.pooled_tokens(
        model.encoder,
        x,
        res=model.res,
        pool=model.pool,
        multilayer=model.multilayer,
    )
    hd = model.head
    if hd.n_layers > 1:
        lw = hd.layer_logits.softmax(dim=0)
        tok = (tok * lw.view(1, -1, 1, 1)).sum(dim=1)
    h = hd.inp(tok) + hd.pos
    if model.has_physics:
        cols = model.physics_columns or physics.TOKEN_COLUMNS
        phys = classify.track_physics_vector(
            clip, regions, scale, fps, columns=cols
        )
        ph = torch.from_numpy(phys[None]).to(dev)
        h = torch.cat([h, hd._physics_token(ph, 1)], 1)
    h = hd.enc(h)
    query = hd.q.expand(1, -1, -1)
    out, weights = hd.attn(
        query, h, h, need_weights=True, average_attn_weights=True
    )
    probs = hd.head(out[:, 0]).softmax(dim=-1)[0].cpu().numpy()
    w_np = weights[0, 0].cpu().numpy()

    if model.has_physics:
        vis_w = w_np[:-1]
        phys_w = float(w_np[-1])
    else:
        vis_w = w_np
        phys_w = 0.0

    grid = model.res // vjepa.PATCH
    n_tubelets = augment.N_FRAMES // vjepa.TUBELET
    heatmap = unpack_attention(vis_w, n_tubelets, grid, model.pool)
    temporal = heatmap.sum(axis=(1, 2))
    cx, cy, dist = _spatial_centroid(heatmap)
    return AttentionMap(
        probs=probs,
        heatmap=heatmap,
        temporal=temporal,
        centroid_xy=(cx, cy),
        offset_cells=dist,
        border_mass=_border_mass(heatmap),
        phys_weight=phys_w,
    )


def refine_regions(
    regions: np.ndarray,
    attn: AttentionMap,
    frame_shape: tuple[int, int],
    *,
    min_window: int = classify.DEFAULT_MIN_WINDOW,
    min_offset_cells: float = 2.0,
    border_zoom_thresh: float = 0.45,
    zoom_out_scale: float = 1.35,
    active_thresh: float = 0.0,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Re-centres drifted bboxes, zooms out tight crops, and trims dead edges.

    Args:
        regions: Track boxes `(n, 7)` as `[x0, y0, x1, y1, frame, mass, blank]`.
        attn: `AttentionMap` returned by `track_attention`.
        frame_shape: `(height, width)` of the thermal frames.
        min_window: Minimum crop window in pixels (matches `track_tube_v3`).
        min_offset_cells: Minimum centroid offset (in patch-grid cells) before
            applying a pixel shift.
        border_zoom_thresh: When `attn.border_mass >= border_zoom_thresh` (and
            `zoom_out_scale > 1`), expand boxes around their centre by
            `zoom_out_scale` so animals touching the crop border get context.
        zoom_out_scale: Symmetric box expansion factor when zooming out.
        active_thresh: When `> 0`, trim leading/trailing frames whose tubelet
            attention is below `active_thresh * mean(attn.temporal)` (always
            keeping at least 4 frames).

    Returns:
        `(refined_regions, (dx_px, dy_px))` where `refined_regions` is a copy
        shifted/expanded inside frame bounds and optionally trimmed.
    """
    out = regions.copy()
    height, width = frame_shape
    grid = attn.heatmap.shape[1]
    centre = (grid - 1) / 2.0

    dx_px = 0
    dy_px = 0
    if attn.offset_cells >= min_offset_cells:
        w_med = float(np.median(out[:, 2] - out[:, 0]))
        h_med = float(np.median(out[:, 3] - out[:, 1]))
        win = max(float(min_window), max(w_med, h_med) * crops.V3_BOX_SCALE)
        dx_px = round((attn.centroid_xy[0] - centre) / grid * win)
        dy_px = round((attn.centroid_xy[1] - centre) / grid * win)
        if dx_px != 0:
            out[:, [0, 2]] = np.clip(out[:, [0, 2]] + dx_px, 0, width)
        if dy_px != 0:
            out[:, [1, 3]] = np.clip(out[:, [1, 3]] + dy_px, 0, height)

    if zoom_out_scale > 1.0 and attn.border_mass >= border_zoom_thresh:
        cx_b = (out[:, 0] + out[:, 2]) / 2.0
        cy_b = (out[:, 1] + out[:, 3]) / 2.0
        half_w = (out[:, 2] - out[:, 0]) * (zoom_out_scale / 2.0)
        half_h = (out[:, 3] - out[:, 1]) * (zoom_out_scale / 2.0)
        out[:, 0] = np.clip(np.round(cx_b - half_w), 0, width).astype(np.int64)
        out[:, 2] = np.clip(np.round(cx_b + half_w), 0, width).astype(np.int64)
        out[:, 1] = np.clip(np.round(cy_b - half_h), 0, height).astype(np.int64)
        out[:, 3] = np.clip(np.round(cy_b + half_h), 0, height).astype(np.int64)

    if active_thresh > 0.0 and len(out) > 4:
        mean_t = float(attn.temporal.mean())
        active = attn.temporal >= active_thresh * mean_t
        if active.any():
            lo_t = int(np.argmax(active))
            hi_t = len(active) - 1 - int(np.argmax(active[::-1]))
            n_t = len(active)
            lo_r = int(np.floor(lo_t / n_t * len(out)))
            hi_r = int(np.ceil((hi_t + 1) / n_t * len(out)))
            if hi_r - lo_r >= 4:
                out = out[lo_r:hi_r]

    return out, (dx_px, dy_px)
