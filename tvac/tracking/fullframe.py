"""Full-frame V-JEPA features pooled inside each track's box.

The whole clip is encoded at `WIDTH` × `HEIGHT` in `WINDOW`-frame windows;
for every track and tubelet (2 frames) the patch tokens under the track's
box are averaged.
"""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tvac.data import thermal
from tvac.models import vjepa

WIDTH, HEIGHT, WINDOW = 384, 288, 16
GRID_W, GRID_H = WIDTH // vjepa.PATCH, HEIGHT // vjepa.PATCH
FRAME_W, FRAME_H = 160, 120
BATCH_WINDOWS = 6


def box_cells(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_h: int = FRAME_H,
    frame_w: int = FRAME_W,
) -> tuple[slice, slice]:
    """Token-grid rows and columns covered by a box, at least one each.

    Boxes partly or wholly outside the frame are clamped to the grid.
    """

    def span(lo: float, hi: float, frame: int, grid: int) -> slice:
        start = min(max(int(lo * grid / frame), 0), grid - 1)
        stop = min(max(start + 1, math.ceil(hi * grid / frame)), grid)
        return slice(start, stop)

    return span(y1, y2, frame_h, GRID_H), span(x1, x2, frame_w, GRID_W)


def frames_to_input(thermals: np.ndarray, scale: float) -> torch.Tensor:
    """Whole frames as ΔT on the fixed [0, 1] scale, float32 (n, h, w)."""
    medians = np.median(thermals.reshape(len(thermals), -1), 1)
    x = thermal.delta_t(thermals, medians[:, None, None], scale)
    return torch.from_numpy(x)


@torch.inference_mode()
def clip_tokens(
    encoder: nn.Module, thermals: np.ndarray, scale: float
) -> torch.Tensor:
    """Encodes a whole clip.

    Args:
        encoder: V-JEPA encoder.
        thermals: Raw uint16 frames (n, 120, 160).
        scale: Raw units per kelvin.

    Returns:
        float32 tokens on the CPU (tubelets, GRID_H, GRID_W, dim); the clip
        is padded with its last frame to a whole number of windows. Uses
        bf16 autocast where the device supports it.
    """
    device = next(encoder.parameters()).device
    use_bf16 = (
        device.type == "cpu"
        or (
            device.type == "mps" and torch.backends.mps.is_macos_or_newer(14, 0)
        )
        or (device.type == "cuda" and torch.cuda.is_bf16_supported())
    )
    x = frames_to_input(thermals, scale)
    pad = (-len(x)) % WINDOW
    if pad:
        x = torch.cat([x, x[-1:].expand(pad, -1, -1)])
    mean = torch.tensor(vjepa.IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(vjepa.IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)
    out = []
    for frames in torch.split(x, BATCH_WINDOWS * WINDOW):
        frames = F.interpolate(
            frames[:, None].to(device), size=(HEIGHT, WIDTH), mode="bicubic"
        )
        batch = frames.clamp(0, 1)[:, 0].view(-1, WINDOW, HEIGHT, WIDTH)
        v = (batch[:, None].expand(-1, 3, -1, -1, -1) - mean) / std
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            t = encoder(v).float()
        tubelets = WINDOW // vjepa.TUBELET
        out.append(t.view(len(batch), tubelets, GRID_H, GRID_W, -1).cpu())
    return torch.cat(out).flatten(0, 1)


def track_trajectory(
    tokens: torch.Tensor,
    regions: np.ndarray,
    n_frames: int,
    frame_h: int = FRAME_H,
    frame_w: int = FRAME_W,
) -> tuple[np.ndarray, np.ndarray]:
    """Box-pooled tokens for one track, one row per tubelet it touches.

    Args:
        tokens: Output of `clip_tokens`.
        regions: Track boxes, `[x1, y1, x2, y2, frame, ...]`.
        n_frames: Real frames in the clip (boxes beyond are ignored).
        frame_h: Source thermal frame height in pixels.
        frame_w: Source thermal frame width in pixels.

    Returns:
        (tubelet indices, float16 features (n_tubelets, dim)); empty if no
        box is in range.
    """
    regions = regions[(regions[:, 4] >= 0) & (regions[:, 4] < n_frames)]
    if not len(regions):
        return np.zeros(0, int), np.zeros((0, tokens.shape[-1]), np.float16)
    tubelet = regions[:, 4] // vjepa.TUBELET
    steps, feats = [], []
    for t in np.unique(tubelet):
        r = regions[tubelet == t]
        rows, cols = box_cells(
            r[:, 0].min(),
            r[:, 1].min(),
            r[:, 2].max(),
            r[:, 3].max(),
            frame_h=frame_h,
            frame_w=frame_w,
        )
        feats.append(tokens[t, rows, cols].mean((0, 1)))
        steps.append(int(t))
    return np.array(steps), torch.stack(feats).cpu().numpy().astype(np.float16)


def save_trajectories(
    path: str,
    trajectories: dict[int, tuple[np.ndarray, np.ndarray]],
    labels: dict[int, str],
    ids: dict[int, int],
    context: np.ndarray | None = None,
) -> None:
    """Writes one clip's trajectories as `.npz`.

    Keys `t{k}_tub` / `t{k}_feat` per original-track index k, `meta` (JSON:
    k → label and Cacophony id) and optionally `ctx` (per-tubelet mean
    token).
    """
    arrays = {}
    for k, (steps, feats) in trajectories.items():
        arrays[f"t{k}_tub"] = steps
        arrays[f"t{k}_feat"] = feats
    meta = {str(k): dict(label=labels[k], id=ids[k]) for k in trajectories}
    if context is not None:
        arrays["ctx"] = context
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)  # type: ignore[arg-type]


def load_trajectories(
    path: str,
) -> dict[int, tuple[np.ndarray, np.ndarray, str]]:
    """Reads `save_trajectories` output: k → (tubelets, features, label).

    Rows with non-finite features are dropped.
    """
    out = {}
    with np.load(path) as z:
        for k, m in json.loads(str(z["meta"])).items():
            feats = z[f"t{k}_feat"]
            ok = np.isfinite(feats.astype(np.float32)).all(1)
            out[int(k)] = (z[f"t{k}_tub"][ok], feats[ok], m["label"])
    return out
