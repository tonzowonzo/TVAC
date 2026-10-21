"""Full-frame V-JEPA features pooled inside each track's box.

The whole clip is encoded at `WIDTH` × `HEIGHT` in `WINDOW`-frame windows;
for every track and tubelet (2 frames) the patch tokens under the track's
box are averaged. This gives an appearance trajectory per track that sees
the animal in its full-frame context, unlike the 48 px crops.
"""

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
    x1: float, y1: float, x2: float, y2: float
) -> tuple[slice, slice]:
    """Token-grid rows and columns covered by a box, at least one each."""
    gx1 = int(x1 * GRID_W / FRAME_W)
    gx2 = max(gx1 + 1, math.ceil(x2 * GRID_W / FRAME_W))
    gy1 = int(y1 * GRID_H / FRAME_H)
    gy2 = max(gy1 + 1, math.ceil(y2 * GRID_H / FRAME_H))
    return slice(gy1, gy2), slice(gx1, gx2)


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
        float32 tokens (tubelets, GRID_H, GRID_W, dim); the clip is padded
        with its last frame to a whole number of windows.
    """
    device = next(encoder.parameters()).device
    x = frames_to_input(thermals, scale)
    pad = (-len(x)) % WINDOW
    if pad:
        x = torch.cat([x, x[-1:].expand(pad, -1, -1)])
    x = F.interpolate(
        x[:, None].to(device), size=(HEIGHT, WIDTH), mode="bicubic"
    )
    windows = x.clamp(0, 1)[:, 0].view(-1, WINDOW, HEIGHT, WIDTH)
    mean = torch.tensor(vjepa.IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(vjepa.IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)
    out = []
    for batch in torch.split(windows, BATCH_WINDOWS):
        v = (batch[:, None].expand(-1, 3, -1, -1, -1) - mean) / std
        with torch.autocast(device.type, dtype=torch.bfloat16):
            t = encoder(v).float()
        out.append(
            t.view(len(batch), WINDOW // vjepa.TUBELET, GRID_H, GRID_W, -1)
        )
    return torch.cat(out).flatten(0, 1)


def track_trajectory(
    tokens: torch.Tensor, regions: np.ndarray, n_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """Box-pooled tokens for one track, one row per tubelet it touches.

    Args:
        tokens: Output of `clip_tokens`.
        regions: Track boxes, `[x1, y1, x2, y2, frame, ...]`.
        n_frames: Real frames in the clip (boxes beyond are ignored).

    Returns:
        (tubelet indices, float16 features (n_tubelets, dim)); empty if no
        box is in range.
    """
    regions = regions[regions[:, 4] < n_frames]
    if not len(regions):
        return np.zeros(0, int), np.zeros((0, tokens.shape[-1]), np.float16)
    tubelet = regions[:, 4] // vjepa.TUBELET
    steps, feats = [], []
    for t in np.unique(tubelet):
        r = regions[tubelet == t]
        rows, cols = box_cells(
            r[:, 0].min(), r[:, 1].min(), r[:, 2].max(), r[:, 3].max()
        )
        feats.append(tokens[t, rows, cols].mean((0, 1)))
        steps.append(int(t))
    return np.array(steps), torch.stack(feats).cpu().numpy().astype(np.float16)
