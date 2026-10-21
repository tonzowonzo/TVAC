"""Linear-probe then fine-tune (LP-FT) training of encoder + head.

Phases: a linear probe trains only the head on frozen tokens; fine-tuning
then also trains the top `TrainConfig.trainable_blocks` encoder blocks with
layer-wise learning-rate decay. Training runs one epoch per call so that a
run can be continued only while validation still improves.
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn

from tvac.models import augment
from tvac.models import ema as ema_lib
from tvac.models import vjepa


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    """Training hyper-parameters (defaults are the published recipe)."""

    batch_size: int = 16
    accumulate: int = 2
    head_lr: float = 3e-4
    encoder_lr: float = 5e-5
    layer_decay: float = 0.75
    trainable_blocks: int = 8
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    ema_decay: float = 0.999
    warmup_steps: int = 300
    planned_epochs: int = 4
    grad_clip: float = 1.0
    res: int = vjepa.INPUT_RES


class TubeDataset(torch.utils.data.Dataset):
    """Track tubes with labels, as training or evaluation views."""

    def __init__(
        self,
        tubes: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        index: np.ndarray,
        train: bool,
    ) -> None:
        """Initialises the dataset.

        Args:
            tubes: uint8 (n, TUBE_FRAMES, TUBE_SIDE, TUBE_SIDE), may be a
                memmap.
            lengths: Real frames per tube.
            labels: Class index per tube.
            index: Rows of `tubes` in this dataset.
            train: Random training views if True, else evaluation views.
        """
        self.tubes, self.lengths, self.labels = tubes, lengths, labels
        self.index, self.train = index, train

    def __len__(self) -> int:
        """Returns the number of tracks."""
        return len(self.index)

    def __getitem__(self, k: int) -> tuple[torch.Tensor, int]:
        """Returns (uint8 view, label) for the k-th track."""
        i = self.index[k]
        n = int(self.lengths[i])
        tube = np.asarray(self.tubes[i, :n])
        if self.train:
            view = augment.train_view(tube, n, np.random.default_rng())
        else:
            view = augment.eval_view(tube, n)
        return view, int(self.labels[i])


def sampling_weights(labels: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Per-track sampling weight 1/√(class count) · 1/√(site-class count)."""
    class_n = np.bincount(labels)[labels]
    _, inverse, counts = np.unique(
        np.stack([sites, labels]),
        axis=1,
        return_inverse=True,
        return_counts=True,
    )
    return 1 / np.sqrt(class_n) / np.sqrt(counts[inverse.ravel()])


def class_loss_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Loss weight 1/√(class count), normalised to mean 1.

    Raises:
        ValueError: If a class has no training tracks.
    """
    n = np.bincount(labels, minlength=n_classes)
    if (n == 0).any():
        raise ValueError(f"classes without tracks: {np.where(n == 0)[0]}")
    w = torch.tensor(1 / np.sqrt(n), dtype=torch.float32)
    return w / w.mean()


def param_groups(
    encoder: nn.Module, head: nn.Module, cfg: TrainConfig, fine_tune: bool
) -> list[dict[str, Any]]:
    """Optimiser groups; freezes everything the phase does not train.

    Args:
        encoder: V-JEPA encoder.
        head: Classification head.
        cfg: Training config.
        fine_tune: Also train the top `cfg.trainable_blocks` blocks (with
            layer-wise LR decay) and the final norm.

    Returns:
        Groups with `params`, `lr` and `base_lr`.
    """
    groups = [{"params": list(head.parameters()), "lr": cfg.head_lr}]
    encoder.requires_grad_(False)
    if fine_tune:
        depth = len(encoder.blocks)
        for i, block in enumerate(encoder.blocks):
            if i >= depth - cfg.trainable_blocks:
                block.requires_grad_(True)
                lr = cfg.encoder_lr * cfg.layer_decay ** (depth - 1 - i)
                groups.append({"params": list(block.parameters()), "lr": lr})
        encoder.norms_block.requires_grad_(True)
        groups.append(
            {
                "params": list(encoder.norms_block.parameters()),
                "lr": cfg.encoder_lr,
            }
        )
    for g in groups:
        g["base_lr"] = g["lr"]
    return groups


def lr_scale(step: int, cfg: TrainConfig, total_steps: int | None) -> float:
    """Linear warm-up, then cosine decay over `total_steps` (None: flat)."""
    warm = min(1.0, (step + 1) / cfg.warmup_steps)
    if total_steps is None:
        return warm
    t = min(step, total_steps) / total_steps
    return warm * 0.5 * (1 + math.cos(math.pi * t))


@dataclasses.dataclass
class TrainState:
    """Everything needed to resume training mid-schedule."""

    optimizer: torch.optim.Optimizer
    ema: ema_lib.Ema
    groups: list[dict[str, Any]]
    step: int = 0


def make_state(
    encoder: nn.Module, head: nn.Module, cfg: TrainConfig, fine_tune: bool
) -> TrainState:
    """Builds the optimiser and EMA for a phase."""
    groups = param_groups(encoder, head, cfg, fine_tune)
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    params = [p for g in groups for p in g["params"]]
    return TrainState(opt, ema_lib.Ema(params, cfg.ema_decay), groups)


def train_steps(
    encoder: nn.Module,
    head: nn.Module,
    loader: torch.utils.data.DataLoader,
    state: TrainState,
    cfg: TrainConfig,
    loss_fn: nn.Module,
    n_steps: int,
    total_steps: int | None,
    fine_tune: bool,
    on_step: Callable[[int, float], None] | None = None,
) -> None:
    """Runs `n_steps` optimiser steps, each over `cfg.accumulate` batches.

    Args:
        encoder: V-JEPA encoder.
        head: Classification head.
        loader: Yields (uint8 views, labels); must not run out early.
        state: Optimiser, EMA and global step; updated in place.
        cfg: Training config.
        loss_fn: Loss on (logits, labels).
        n_steps: Steps to run.
        total_steps: Length of the cosine schedule, or None for flat.
        fine_tune: Backpropagate into the encoder.
        on_step: Called with (global step, loss) after every step.
    """
    device = next(head.parameters()).device
    autocast = torch.autocast(device.type, dtype=torch.bfloat16)
    encoder.train(fine_tune)
    head.train()
    params = [p for g in state.groups for p in g["params"]]
    batches = iter(loader)
    for _ in range(n_steps):
        scale = lr_scale(state.step, cfg, total_steps)
        for g in state.optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale
        for _ in range(cfg.accumulate):
            x, y = next(batches)
            with autocast:
                with torch.set_grad_enabled(fine_tune):
                    tok = vjepa.pooled_tokens(encoder, x, cfg.res)
                loss = loss_fn(head(tok).float(), y.to(device))
            (loss / cfg.accumulate).backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        state.optimizer.step()
        state.optimizer.zero_grad(set_to_none=True)
        state.ema.update(state.step)
        state.step += 1
        if on_step is not None:
            on_step(state.step, loss.item())


def save(
    path: str, encoder: nn.Module, head: nn.Module, state: TrainState
) -> None:
    """Saves raw weights, EMA weights, optimiser state and step."""
    params = [p for g in state.groups for p in g["params"]]
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "head": head.state_dict(),
            "ema": [s.cpu() for s in state.ema.shadow],
            "optimizer": state.optimizer.state_dict(),
            "step": state.step,
            "n_params": len(params),
        },
        path,
    )


def load(
    path: str, encoder: nn.Module, head: nn.Module, state: TrainState
) -> None:
    """Restores what `save` wrote into a state built for the same phase.

    Raises:
        ValueError: If the checkpoint's trained parameters do not match.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["n_params"] != len(state.ema.shadow):
        raise ValueError("checkpoint was saved for a different phase")
    encoder.load_state_dict(ckpt["encoder"])
    head.load_state_dict(ckpt["head"])
    state.optimizer.load_state_dict(ckpt["optimizer"])
    with torch.no_grad():
        for s, saved in zip(state.ema.shadow, ckpt["ema"], strict=True):
            s.copy_(saved)
    state.step = ckpt["step"]
