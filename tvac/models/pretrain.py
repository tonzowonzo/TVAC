"""LeVJEPA pretraining on track tubes: clips, thermal views and the loss.

Follows LeVJEPA's recipe (one global and several local views of a clip,
each crop shared by all of its frames; most patch tokens dropped; local
readouts pulled to the global one, SIGReg against collapse) with two changes
for thermal inputs: clips are whole training tubes sampled like the
fine-tune's views, and the local views get the fine-tune's ΔT gain and
offset instead of colour jitter, which would mix three channels that mean
different things.
"""

import dataclasses
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from tvac.data import thermal
from tvac.models import augment
from tvac.models import levjepa
from tvac.models import train
from tvac.models import vjepa


@dataclasses.dataclass(frozen=True)
class Views:
    """How the global and local views of a clip are cut.

    Attributes:
        num_local: Local views per clip.
        global_size: Global view side in pixels.
        local_size: Local view side in pixels.
        global_scale: Range of the global crop's share of the frame area.
        local_scale: Same for the local crops.
        ratio: Range of crop aspect ratios.
        flip_p: Probability of a horizontal flip, per view.
        gain: Range of the ΔT gain on the local views' channel 0.
        offset_k: Largest ΔT offset on that channel, kelvin.
    """

    num_local: int = 4
    global_size: int = 224
    local_size: int = 96
    global_scale: tuple[float, float] = (0.8, 1.0)
    local_scale: tuple[float, float] = (0.02, 0.4)
    ratio: tuple[float, float] = (3 / 4, 4 / 3)
    flip_p: float = 0.5
    gain: tuple[float, float] = augment.GAIN
    offset_k: float = augment.OFFSET_K


def pretraining_rows(tracks: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """Checks that no tube to pretrain on comes from the official test split.

    Args:
        tracks: Track table with the `official` split column.
        rows: Track-table rows of the tubes.

    Returns:
        `rows`, unchanged.

    Raises:
        ValueError: If any row is an official-test track.
    """
    test = tracks["official"].to_numpy()[rows] == "test"
    if test.any():
        raise ValueError(
            f"{int(test.sum())} tubes are official-test tracks; pretrain on "
            "a run prepared with --pool official-train"
        )
    return rows


def centre(frames: np.ndarray) -> np.ndarray:
    """The centre `augment.CROP` px of (..., side, side) frames.

    That is the evaluation view's window, so pretraining sees animals at the
    scale the fine-tune does.
    """
    lo = (frames.shape[-1] - augment.CROP) // 2
    return frames[..., lo : lo + augment.CROP, lo : lo + augment.CROP]


class TubeClips(train.MemmapByPath, torch.utils.data.Dataset):
    """Training clips of v3 tubes: `N_FRAMES` frames of the centre window.

    Frames are drawn with the fine-tune's temporal jitter, from a generator
    seeded per data-loader worker by torch, so a seeded loader repeats them.
    """

    def __init__(
        self, tubes: np.ndarray, lengths: np.ndarray, index: np.ndarray
    ) -> None:
        """Initialises the dataset.

        Args:
            tubes: uint8 (n, frames, 3, side, side), may be a memmap.
            lengths: Real frames per tube.
            index: Rows of `tubes` in this dataset.

        Raises:
            ValueError: If `tubes` are not three-channel, are narrower than
                the centre window, or an indexed tube is empty.
        """
        if tubes.ndim != 5 or tubes.shape[2] != 3:
            raise ValueError(f"tubes have shape {tubes.shape}, not v3 tubes")
        if tubes.shape[-1] < augment.CROP:
            raise ValueError(f"tubes are narrower than {augment.CROP} px")
        if (lengths[index] < 1).any():
            raise ValueError("empty tubes in index; filter lengths > 0")
        self.tubes, self.lengths, self.index = tubes, lengths, index
        self.rng: np.random.Generator | None = None

    def __len__(self) -> int:
        """Returns the number of tubes."""
        return len(self.index)

    def __getitem__(self, k: int) -> torch.Tensor:
        """uint8 (N_FRAMES, 3, CROP, CROP)."""
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed())
        i = self.index[k]
        n = int(self.lengths[i])
        pos = augment.train_frames(n, self.rng)
        clip = centre(np.asarray(self.tubes[i, :n])[pos])
        return torch.from_numpy(np.ascontiguousarray(clip))


class ThermalViews(nn.Module):
    """Global (B, T, 3, G, G) and local (V, B, T, 3, L, L) views of clips.

    Every random choice is drawn once per (view, clip) and shared by the
    clip's frames. Views are normalised as the fine-tune's inputs are.
    """

    def __init__(self, views: Views | None = None) -> None:
        """Initialises the view builder (default `Views()`)."""
        super().__init__()
        self.views = views or Views()
        self.mean: torch.Tensor
        self.std: torch.Tensor
        self.register_buffer(
            "mean", torch.tensor(vjepa.IMAGENET_MEAN).view(3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(vjepa.IMAGENET_STD).view(3, 1, 1)
        )

    @torch.no_grad()
    def forward(self, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cuts the views of uint8 clips (B, T, 3, H, W)."""
        v = self.views
        x = clips.float().div_(255)
        g = self._crop(x, 1, v.global_scale, v.global_size)[0]
        loc = self._delta_t_jitter(
            self._crop(x, v.num_local, v.local_scale, v.local_size)
        )
        return (g - self.mean) / self.std, (loc - self.mean) / self.std

    def _crop(
        self,
        x: torch.Tensor,
        n_views: int,
        scale: tuple[float, float],
        size: int,
    ) -> torch.Tensor:
        b, t, c, h, w = x.shape
        n = n_views * b
        dev = x.device
        area = h * w * torch.empty(n, device=dev).uniform_(*scale)
        log_r = torch.empty(n, device=dev).uniform_(
            math.log(self.views.ratio[0]), math.log(self.views.ratio[1])
        )
        r = log_r.exp()
        cw = (area * r).sqrt().clamp(max=w)
        ch = (area / r).sqrt().clamp(max=h)
        x0 = torch.rand(n, device=dev) * (w - cw)
        y0 = torch.rand(n, device=dev) * (h - ch)
        flip = torch.where(torch.rand(n, device=dev) < self.views.flip_p, -1, 1)
        theta = torch.zeros(n, 2, 3, device=dev)
        theta[:, 0, 0] = cw / w * flip
        theta[:, 0, 2] = (x0 + cw / 2) / w * 2 - 1
        theta[:, 1, 1] = ch / h
        theta[:, 1, 2] = (y0 + ch / 2) / h * 2 - 1
        grid = F.affine_grid(theta, [n, c, size, size], align_corners=False)
        grid = grid.view(n_views, b, size, size, 2).repeat_interleave(t, dim=1)
        frames = x.reshape(b * t, c, h, w)
        out = [
            F.grid_sample(
                frames,
                grid[v],
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            for v in range(n_views)
        ]
        return torch.stack(out).view(n_views, b, t, c, size, size)

    def _delta_t_jitter(self, x: torch.Tensor) -> torch.Tensor:
        n_views, b = x.shape[:2]
        shape = (n_views, b, 1, 1, 1)
        gain = torch.empty(shape, device=x.device).uniform_(*self.views.gain)
        offset = torch.empty(shape, device=x.device).uniform_(
            -self.views.offset_k, self.views.offset_k
        )
        kelvin = x[:, :, :, 0] * augment.DT_RANGE_K + thermal.DT_LO_K
        dt = ((kelvin * gain + offset) - thermal.DT_LO_K) / augment.DT_RANGE_K
        return torch.cat([dt.clamp(0, 1).unsqueeze(3), x[:, :, :, 1:]], dim=3)


def keep_tokens(fraction: float, size: int) -> int:
    """Patch tokens kept per frame of a `size` px view, rounded up."""
    if not 0 < fraction <= 1:
        raise ValueError(f"keep fraction must be in (0, 1], got {fraction}")
    return math.ceil(fraction * (size // levjepa.PATCH) ** 2 - 1e-9)


@dataclasses.dataclass(frozen=True)
class LossParts:
    """The pretraining loss and its terms."""

    total: torch.Tensor
    invariance: torch.Tensor
    sigreg: torch.Tensor
    readout: torch.Tensor


def loss(
    encoder: nn.Module,
    projector: nn.Module,
    sigreg: nn.Module,
    global_view: torch.Tensor,
    local_views: torch.Tensor,
    keep_global: int,
    keep_local: int,
    lam: float,
) -> LossParts:
    """LeVJEPA's loss: local readouts predict the global one, plus SIGReg.

    Kept tokens are drawn uniformly over the whole clip.

    Args:
        encoder: LeVJEPA encoder.
        projector: Projector on the readout tokens.
        sigreg: SIGReg module.
        global_view: (B, T, 3, G, G) normalised global views.
        local_views: (V, B, T, 3, L, L) normalised local views.
        keep_global: Tokens kept per global frame, on average.
        keep_local: Tokens kept per local frame, on average.
        lam: Weight of SIGReg against the invariance term.

    Returns:
        The loss, its terms and the global readouts (B, D).
    """
    g_read, _, _ = encoder(global_view, keep_per_frame=keep_global, iid=True)
    n_views = local_views.shape[0]
    l_read, _, _ = encoder(
        local_views.flatten(0, 1), keep_per_frame=keep_local, iid=True
    )
    proj = projector(
        torch.cat([g_read[None], l_read.view(n_views, -1, l_read.shape[-1])])
    )
    invariance = (proj[0] - proj[1:]).pow(2).mean()
    sig = sigreg(proj)
    return LossParts(invariance + lam * sig, invariance, sig, g_read)


def wsd(
    step: int,
    total: int,
    warmup: int,
    start_factor: float = 0.25,
    decay_frac: float = 0.1,
) -> float:
    """Warmup-stable-decay learning-rate factor.

    Linear from `start_factor` to 1 over `warmup` steps, flat, then
    1 - sqrt(progress) to 0 over the last `decay_frac` of `total` steps.
    """
    if step < warmup:
        return start_factor + (1 - start_factor) * step / warmup
    decay = round(decay_frac * total)
    start = total - decay
    if decay == 0 or step < start:
        return 1.0
    return 1 - math.sqrt(min(1.0, (step - start) / decay))
