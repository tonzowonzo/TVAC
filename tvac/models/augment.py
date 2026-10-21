"""Training augmentation and evaluation views of track tubes.

A tube is a track's uint8 ΔT crop sequence at `TUBE_SIDE` px and up to
`TUBE_FRAMES` frames; the model sees `N_FRAMES` frames at `CROP` px.
"""

import numpy as np
import torch
import torch.nn.functional as F

from tvac.data import thermal

TUBE_FRAMES = 96
TUBE_SIDE = 64
N_FRAMES = 32
CROP = 48
SPAN = (0.6, 1.0)
FRAME_DROP = 0.1
CROP_SIDE = (41, 56)
SHIFT_PX = 4
GAIN = (0.85, 1.15)
OFFSET_K = 0.3
DT_RANGE_K = thermal.DT_HI_K - thermal.DT_LO_K


def eval_view(tube: np.ndarray, n_valid: int) -> torch.Tensor:
    """Evenly spaced frames, centre `CROP` px.

    Args:
        tube: uint8 (TUBE_FRAMES, TUBE_SIDE, TUBE_SIDE).
        n_valid: Number of real frames at the start of `tube`.

    Returns:
        uint8 (N_FRAMES, CROP, CROP).
    """
    pos = np.linspace(0, n_valid - 1, N_FRAMES).round().astype(int)
    lo = (TUBE_SIDE - CROP) // 2
    return torch.from_numpy(
        np.ascontiguousarray(tube[pos, lo : lo + CROP, lo : lo + CROP])
    )


def train_view(
    tube: np.ndarray, n_valid: int, rng: np.random.Generator
) -> torch.Tensor:
    """A random training view of a tube.

    Applies temporal span and phase jitter, frame drops, crop size and shift
    jitter, horizontal flip, and ΔT gain/offset.

    Args:
        tube: uint8 (TUBE_FRAMES, TUBE_SIDE, TUBE_SIDE).
        n_valid: Number of real frames at the start of `tube`.
        rng: Random generator.

    Returns:
        uint8 (N_FRAMES, CROP, CROP).
    """
    span = min(n_valid, max(2, int(round(rng.uniform(*SPAN) * n_valid))))
    start = rng.integers(0, n_valid - span + 1)
    jitter = rng.uniform(-0.5, 0.5) * (span - 1) / (N_FRAMES - 1)
    pos = start + np.linspace(0, span - 1, N_FRAMES) + jitter
    pos = np.clip(np.round(pos), start, start + span - 1).astype(int)
    drop = rng.random(N_FRAMES) < FRAME_DROP
    for j in range(1, N_FRAMES):
        if drop[j]:
            pos[j] = pos[j - 1]
    side = int(rng.integers(CROP_SIDE[0], CROP_SIDE[1] + 1))
    dx, dy = rng.integers(-SHIFT_PX, SHIFT_PX + 1, 2)
    centre = TUBE_SIDE // 2
    x0 = int(np.clip(centre + dx - side // 2, 0, TUBE_SIDE - side))
    y0 = int(np.clip(centre + dy - side // 2, 0, TUBE_SIDE - side))
    x = torch.from_numpy(
        tube[pos, y0 : y0 + side, x0 : x0 + side].astype(np.float32)
    )
    x = F.interpolate(
        x[:, None], size=(CROP, CROP), mode="bilinear", align_corners=False
    )[:, 0]
    if rng.random() < 0.5:
        x = x.flip(-1)
    kelvin = x / 255 * DT_RANGE_K + thermal.DT_LO_K
    kelvin = kelvin * rng.uniform(*GAIN) + rng.uniform(-OFFSET_K, OFFSET_K)
    x = (kelvin - thermal.DT_LO_K) / DT_RANGE_K * 255
    return x.clamp(0, 255).to(torch.uint8)
