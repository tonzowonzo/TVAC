"""Training augmentation and evaluation views of track tubes.

A tube is a track's uint8 ΔT crop sequence at `TUBE_SIDE` px and up to
`TUBE_FRAMES` frames; the model sees `N_FRAMES` frames at `CROP` px.
"""

import dataclasses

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


@dataclasses.dataclass(frozen=True)
class Augmentation:
    """Strengths of the random ΔT changes in a training view.

    Attributes:
        gain: Range of the ΔT gain on the fixed-scale channel.
        offset_k: Largest ΔT offset on that channel, kelvin.
    """

    gain: tuple[float, float] = GAIN
    offset_k: float = OFFSET_K


BASE = Augmentation()


@dataclasses.dataclass(frozen=True)
class Geometry:
    """Tube layout and crop jitter for one input recipe.

    Attributes:
        tube_frames: Frames stored per tube.
        tube_side: Tube side in pixels; the view is its centre `CROP` px.
        crop_side: Range of training crop sides, resized to `CROP`.
        shift_px: Maximum training crop shift.
    """

    tube_frames: int
    tube_side: int
    crop_side: tuple[int, int]
    shift_px: int


GREY = Geometry(TUBE_FRAMES, TUBE_SIDE, CROP_SIDE, SHIFT_PX)
V3 = Geometry(48, 56, (42, 54), 2)
GEOMETRIES = {"grey": GREY, "v3": V3}


def eval_view(
    tube: np.ndarray, n_valid: int, geometry: Geometry = GREY
) -> torch.Tensor:
    """Evenly spaced frames, centre `CROP` px.

    Args:
        tube: uint8 (tube_frames, tube_side, tube_side), or with a channel
            axis after the frame axis.
        n_valid: Number of real frames at the start of `tube`.
        geometry: The tube's layout.

    Returns:
        uint8 (N_FRAMES, CROP, CROP), or (N_FRAMES, channels, CROP, CROP).
    """
    pos = np.linspace(0, n_valid - 1, N_FRAMES).round().astype(int)
    lo = (geometry.tube_side - CROP) // 2
    return torch.from_numpy(
        np.ascontiguousarray(tube[pos][..., lo : lo + CROP, lo : lo + CROP])
    )


def train_frames(n_valid: int, rng: np.random.Generator) -> np.ndarray:
    """`N_FRAMES` frame indices with temporal span and phase jitter and drops.

    Args:
        n_valid: Number of real frames at the start of the tube.
        rng: Random generator.

    Returns:
        int (N_FRAMES,) non-decreasing indices below `n_valid`.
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
    return pos


def train_view(
    tube: np.ndarray,
    n_valid: int,
    rng: np.random.Generator,
    geometry: Geometry = GREY,
    augmentation: Augmentation = BASE,
) -> torch.Tensor:
    """A random training view of a tube.

    Applies temporal span and phase jitter, frame drops, crop size and shift
    jitter, horizontal flip, and ΔT gain/offset (on the fixed-scale ΔT
    channel only when the tube has channels).

    Args:
        tube: uint8 (tube_frames, tube_side, tube_side), or with a channel
            axis after the frame axis (channel 0 is fixed-scale ΔT).
        n_valid: Number of real frames at the start of `tube`.
        rng: Random generator.
        geometry: The tube's layout.
        augmentation: Strengths of the ΔT gain and offset.

    Returns:
        uint8 (N_FRAMES, CROP, CROP), or (N_FRAMES, channels, CROP, CROP).
    """
    pos = train_frames(n_valid, rng)
    side = int(rng.integers(geometry.crop_side[0], geometry.crop_side[1] + 1))
    dx, dy = rng.integers(-geometry.shift_px, geometry.shift_px + 1, 2)
    centre = geometry.tube_side // 2
    x0 = int(np.clip(centre + dx - side // 2, 0, geometry.tube_side - side))
    y0 = int(np.clip(centre + dy - side // 2, 0, geometry.tube_side - side))
    x = torch.from_numpy(
        tube[pos][..., y0 : y0 + side, x0 : x0 + side].astype(np.float32)
    )
    channels = x.ndim == 4
    x = F.interpolate(
        x if channels else x[:, None],
        size=(CROP, CROP),
        mode="bilinear",
        align_corners=False,
    )
    if rng.random() < 0.5:
        x = x.flip(-1)
    gain = rng.uniform(*augmentation.gain)
    offset = rng.uniform(-augmentation.offset_k, augmentation.offset_k)
    kelvin = x[:, 0] / 255 * DT_RANGE_K + thermal.DT_LO_K
    x[:, 0] = ((kelvin * gain + offset) - thermal.DT_LO_K) / DT_RANGE_K * 255
    if not channels:
        return x[:, 0].clamp(0, 255).to(torch.uint8)
    return x.clamp(0, 255).round().to(torch.uint8)
