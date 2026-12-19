"""Linear-probe then fine-tune (LP-FT) training of encoder + head.

Phases: a linear probe trains only the head on frozen tokens; fine-tuning
then also trains the top `TrainConfig.trainable_blocks` encoder blocks with
layer-wise learning-rate decay. Training runs one epoch per call.
"""

import dataclasses
import itertools
import math
import os
import pathlib
import re
import zlib
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from tvac.models import augment
from tvac.models import backbone
from tvac.models import ema as ema_lib
from tvac.models import vjepa


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    """Training hyper-parameters; the defaults reproduce model B.

    `batch_size` and `planned_epochs` are for building the data loader and
    the cosine schedule length (steps per epoch × planned epochs).
    `keep_tokens` is the fraction of each track's pooled cells the encoder
    sees in a fine-tuning step, drawn afresh for every track and step
    (`vjepa.random_cells`, seeded by `keep_seed` and the step, so a resumed
    phase draws what the uninterrupted one would); 1 keeps them all.
    Evaluation always uses all.

    Raises:
        ValueError: If `keep_tokens` is not in (0, 1].
    """

    batch_size: int = 16
    accumulate: int = 2
    head_lr: float = 3e-4
    encoder_lr: float = 5e-5
    layer_decay: float = 0.75
    trainable_blocks: int = 8
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    loss: str = "weighted"
    train_stem: bool = False
    ema_decay: float = 0.999
    warmup_steps: int = 300
    planned_epochs: int = 4
    grad_clip: float = 1.0
    res: int = vjepa.INPUT_RES
    pool: str = "grid"
    decay_1d: bool = True
    keep_tokens: float = 1.0
    keep_seed: int = 0
    multilayer: bool = False

    def __post_init__(self) -> None:
        """Checks `keep_tokens` and `pool`."""
        if not 0 < self.keep_tokens <= 1:
            raise ValueError(
                f"keep_tokens must be in (0, 1], got {self.keep_tokens}"
            )
        if self.pool not in vjepa.POOLING:
            raise ValueError(
                f"unknown pool {self.pool!r}; use one of {vjepa.POOLING}"
            )


_PHASE = re.compile(r"lp1|ft([1-9][0-9]*)")


def parse_phase(name: str, cfg: TrainConfig) -> tuple[bool, int]:
    """Parses a phase name ("lp1", "ft1", "ft2", ...).

    Returns:
        (fine_tune, epoch).

    Raises:
        ValueError: For an unknown name, or a fine-tuning epoch after the
            cosine schedule has reached zero.
    """
    match = _PHASE.fullmatch(name)
    if match is None:
        raise ValueError(f"unknown phase {name!r}; use lp1, ft1, ft2, ...")
    if name == "lp1":
        return False, 1
    epoch = int(match.group(1))
    if epoch > cfg.planned_epochs:
        raise ValueError(
            f"the cosine schedule ends after ft{cfg.planned_epochs}; "
            f"{name} would train at learning rate 0"
        )
    return True, epoch


def phase_seed(seed: int, phase: str) -> int:
    """A distinct sampler seed per (seed, phase)."""
    return zlib.crc32(f"{seed}:{phase}".encode())


class MemmapByPath:
    """Pickles a memory-mapped `self.tubes` as its file, not its contents.

    Data-loader workers start by spawn on macOS, which pickles the dataset;
    a memmap would otherwise be copied whole into every worker.
    """

    def __getstate__(self) -> dict:
        """The instance's state, with a memmap replaced by how to reopen it."""
        state = self.__dict__.copy()
        tubes = state.get("tubes")
        if isinstance(tubes, np.memmap) and tubes.filename:
            state["tubes"] = (
                "memmap",
                tubes.filename,
                tubes.offset,
                tubes.shape,
                tubes.dtype.str,
            )
        return state

    def __setstate__(self, state: dict) -> None:
        """Restores the state, reopening a pickled memmap read-only."""
        tubes = state.get("tubes")
        if isinstance(tubes, tuple) and tubes[0] == "memmap":
            _, path, offset, shape, dtype = tubes
            state["tubes"] = np.memmap(
                path, dtype=dtype, mode="r", offset=offset, shape=shape
            )
        self.__dict__.update(state)


class TubeDataset(MemmapByPath, torch.utils.data.Dataset):
    """Track tubes with labels, as training or evaluation views."""

    def __init__(
        self,
        tubes: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        index: np.ndarray,
        train: bool,
        geometry: augment.Geometry = augment.GREY,
        physics: np.ndarray | None = None,
    ) -> None:
        """Initialises the dataset.

        Args:
            tubes: uint8 (n, TUBE_FRAMES, TUBE_SIDE, TUBE_SIDE), may be a
                memmap.
            lengths: Real frames per tube.
            labels: Class index per tube.
            index: Rows of `tubes` in this dataset.
            train: Random training views if True, else evaluation views.
            geometry: The tubes' layout.
            physics: float32 (n, n_physics) physics features aligned with
                `tubes` (NaN = missing); items then carry them too.

        Raises:
            ValueError: If an indexed tube is empty.
        """
        if (lengths[index] < 1).any():
            raise ValueError("empty tubes in index; filter lengths > 0")
        self.tubes, self.lengths, self.labels = tubes, lengths, labels
        self.index, self.train, self.geometry = index, train, geometry
        self.physics = physics
        self.rng: np.random.Generator | None = None

    def __len__(self) -> int:
        """Returns the number of tracks."""
        return len(self.index)

    def __getitem__(self, k: int) -> tuple:
        """(uint8 view, label), or (view, physics, label) with physics."""
        i = self.index[k]
        n = int(self.lengths[i])
        tube = np.asarray(self.tubes[i, :n])
        if self.train:
            if self.rng is None:
                self.rng = np.random.default_rng(torch.initial_seed())
            view = augment.train_view(tube, n, self.rng, self.geometry)
        else:
            view = augment.eval_view(tube, n, self.geometry)
        if self.physics is not None:
            return view, torch.from_numpy(self.physics[i]), int(self.labels[i])
        return view, int(self.labels[i])


class SkippedSampler(torch.utils.data.Sampler[int]):
    """A sampler's draw without its first `skip` indices.

    Wrapping the epoch's seeded sampler gives a resumed phase the batches an
    interrupted run had not reached, in the order it would have seen them.
    """

    def __init__(self, sampler: torch.utils.data.Sampler[int], skip: int):
        """Wraps `sampler`, dropping `skip` indices from each draw."""
        self.sampler, self.skip = sampler, skip

    def __iter__(self) -> Iterator[int]:
        """Yields the draw from index `skip` on."""
        return itertools.islice(iter(self.sampler), self.skip, None)

    def __len__(self) -> int:
        """Returns the indices left after the skip."""
        return max(0, len(self.sampler) - self.skip)  # type: ignore[arg-type]


def sampling_weights(labels: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Per-track sampling weight 1/√(class count) · 1/√(site-class count)."""
    class_n = np.bincount(labels)[labels]
    site_codes = pd.factorize(sites)[0]
    _, inverse, counts = np.unique(
        np.stack([site_codes, labels]),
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


class LogitAdjustedLoss(nn.Module):
    """Cross-entropy on logits + log π, with uniform label smoothing.

    π is the class distribution the model sees in training (after the
    sampler), so the raw logits estimate class-balanced posteriors (Menon et
    al., 2021, "Long-tail learning via logit adjustment").
    """

    def __init__(self, sampled_prior: np.ndarray, label_smoothing: float):
        """Initialises the loss.

        Args:
            sampled_prior: Class distribution of the training batches.
            label_smoothing: Uniform label smoothing.
        """
        super().__init__()
        prior = np.clip(np.asarray(sampled_prior, np.float64), 1e-12, None)
        self.log_prior: torch.Tensor
        self.register_buffer(
            "log_prior",
            torch.tensor(np.log(prior / prior.sum()), dtype=torch.float32),
        )
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Mean loss over the batch."""
        return self.ce(logits + self.log_prior, labels)


def sampled_prior(
    labels: np.ndarray, weights: np.ndarray, n_classes: int
) -> np.ndarray:
    """Class distribution under a weighted sampler.

    Raises:
        ValueError: If a class has no training tracks.
    """
    mass = np.bincount(labels, weights=weights, minlength=n_classes)
    if (mass == 0).any():
        raise ValueError(f"classes without tracks: {np.where(mass == 0)[0]}")
    return mass / mass.sum()


def make_loss(
    cfg: TrainConfig,
    train_labels: np.ndarray,
    n_classes: int,
    sample_weights: np.ndarray | None = None,
) -> nn.Module:
    """The config's loss.

    "weighted" (model B's): cross-entropy weighted by 1/√(class count)
    with label smoothing, which PyTorch also weights by class.
    "logit-adjusted": `LogitAdjustedLoss` with the prior the sampler gives
    (`sample_weights`, one per training track), uniform smoothing and no
    class weights.

    Raises:
        ValueError: On an unknown loss, or "logit-adjusted" without weights.
    """
    if cfg.loss == "weighted":
        return nn.CrossEntropyLoss(
            weight=class_loss_weights(train_labels, n_classes),
            label_smoothing=cfg.label_smoothing,
        )
    if cfg.loss == "logit-adjusted":
        if sample_weights is None:
            raise ValueError("logit-adjusted loss needs the sampling weights")
        prior = sampled_prior(train_labels, sample_weights, n_classes)
        return LogitAdjustedLoss(prior, cfg.label_smoothing)
    raise ValueError(f"unknown loss {cfg.loss!r}")


_NO_DECAY_TOKENS = frozenset(
    {"pos", "q", "phys_type", "phys_missing", "layer_logits"}
)


def _append_group(
    groups: list[dict[str, Any]],
    module: nn.Module,
    lr: float,
    decay_1d: bool,
) -> None:
    if decay_1d:
        groups.append({"params": list(module.parameters()), "lr": lr})
        return
    decay, no_decay = [], []
    for name, param in module.named_parameters():
        if param.ndim < 2 or name.rsplit(".", 1)[-1] in _NO_DECAY_TOKENS:
            no_decay.append(param)
        else:
            decay.append(param)
    if decay:
        groups.append({"params": decay, "lr": lr})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})


def param_groups(
    encoder: nn.Module, head: nn.Module, cfg: TrainConfig, fine_tune: bool
) -> list[dict[str, Any]]:
    """Optimiser groups; freezes everything the phase does not train.

    Args:
        encoder: V-JEPA 2.1 encoder.
        head: Classification head.
        cfg: Training config. With `cfg.decay_1d=False`, 1D parameters
            (biases, norms) and learned head tokens (`pos`, `q`, `phys_*`)
            get `weight_decay=0.0`.
        fine_tune: Also train the top `cfg.trainable_blocks` blocks (with
            layer-wise LR decay) and the final norms, and with
            `cfg.train_stem` the patch embedding (one decay step below the
            lowest block).

    Returns:
        Groups with `params`, `lr` and `base_lr`.
    """
    groups: list[dict[str, Any]] = []
    _append_group(groups, head, cfg.head_lr, cfg.decay_1d)
    encoder.requires_grad_(False)
    if fine_tune:
        blocks = encoder.blocks
        assert isinstance(blocks, nn.ModuleList)
        depth = len(blocks)
        for i, block in enumerate(blocks):
            if i >= depth - cfg.trainable_blocks:
                block.requires_grad_(True)
                lr = cfg.encoder_lr * cfg.layer_decay ** (depth - 1 - i)
                _append_group(groups, block, lr, cfg.decay_1d)
        if cfg.train_stem:
            patch_embed = encoder.patch_embed
            assert isinstance(patch_embed, nn.Module)
            patch_embed.requires_grad_(True)
            _append_group(
                groups,
                patch_embed,
                cfg.encoder_lr * cfg.layer_decay**depth,
                cfg.decay_1d,
            )
        norms = (
            encoder.norms_block
            if hasattr(encoder, "norms_block")
            else encoder.norm
        )
        assert isinstance(norms, nn.Module)
        norms.requires_grad_(True)
        _append_group(groups, norms, cfg.encoder_lr, cfg.decay_1d)
    for g in groups:
        g["base_lr"] = g["lr"]
    return groups


def lr_scale(step: int, cfg: TrainConfig, total_steps: int | None) -> float:
    """Linear warm-up, then cosine decay over `total_steps` (None: flat)."""
    warm = min(1.0, (step + 1) / max(cfg.warmup_steps, 1))
    if total_steps is None:
        return warm
    t = min(step, total_steps) / max(total_steps, 1)
    return warm * 0.5 * (1 + math.cos(math.pi * t))


@dataclasses.dataclass
class TrainState:
    """Everything needed to resume a phase mid-schedule."""

    optimizer: torch.optim.Optimizer
    ema: ema_lib.Ema
    groups: list[dict[str, Any]]
    fine_tune: bool
    step: int = 0


def make_state(
    encoder: nn.Module, head: nn.Module, cfg: TrainConfig, fine_tune: bool
) -> TrainState:
    """Builds the optimiser and EMA for a phase and sets what is trainable."""
    groups = param_groups(encoder, head, cfg, fine_tune)
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    params = [p for g in groups for p in g["params"]]
    return TrainState(
        opt, ema_lib.Ema(params, cfg.ema_decay), groups, fine_tune
    )


def train_steps(
    encoder: nn.Module,
    head: nn.Module,
    loader: torch.utils.data.DataLoader,
    state: TrainState,
    cfg: TrainConfig,
    loss_fn: nn.Module,
    *,
    n_steps: int,
    total_steps: int | None,
    on_step: Callable[[int, float], None] | None = None,
) -> None:
    """Runs `n_steps` optimiser steps, each over `cfg.accumulate` batches.

    Args:
        encoder: V-JEPA 2.1 encoder.
        head: Classification head.
        loader: Yields (uint8 views, labels); must not run out early.
        state: Optimiser, EMA, phase and global step; updated in place.
        cfg: Training config.
        loss_fn: Loss on (logits, labels), e.g. from `make_loss`.
        n_steps: Steps to run.
        total_steps: Length of the cosine schedule, or None for flat.
        on_step: Called with (global step, mean loss) after every step.
    """
    device = next(head.parameters()).device
    autocast = torch.autocast(device.type, dtype=torch.bfloat16)
    encoder.train(state.fine_tune)
    head.train()
    params = [p for g in state.groups for p in g["params"]]
    batches = iter(loader)
    for _ in range(n_steps):
        scale = lr_scale(state.step, cfg, total_steps)
        for g in state.optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale
        total = torch.zeros((), device=device)
        for part in range(cfg.accumulate):
            batch = next(batches)
            x, y = batch[0], batch[-1]
            phys = batch[1] if len(batch) == 3 else None
            cells = None
            if state.fine_tune and cfg.keep_tokens < 1:
                draw = f"{cfg.keep_seed}:{state.step}:{part}".encode()
                cells = vjepa.random_cells(
                    len(x),
                    x.shape[1],
                    cfg.res,
                    cfg.keep_tokens,
                    device,
                    torch.Generator().manual_seed(zlib.crc32(draw)),
                    pool=cfg.pool,
                )
            with autocast:
                with torch.set_grad_enabled(state.fine_tune):
                    tok = backbone.pooled_tokens(
                        encoder,
                        x,
                        cfg.res,
                        cells,
                        pool=cfg.pool,
                        multilayer=cfg.multilayer,
                    )
                logits = head(
                    tok, None if phys is None else phys.to(device), cells
                )
                loss = loss_fn(logits.float(), y.to(device))
            (loss / cfg.accumulate).backward()
            total = total + loss.detach()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        state.optimizer.step()
        state.optimizer.zero_grad(set_to_none=True)
        state.ema.update(state.step)
        state.step += 1
        if on_step is not None:
            on_step(state.step, (total / cfg.accumulate).item())


def _names(encoder: nn.Module, head: nn.Module) -> dict[int, str]:
    named = {id(p): f"encoder.{n}" for n, p in encoder.named_parameters()}
    named.update({id(p): f"head.{n}" for n, p in head.named_parameters()})
    return named


def save(
    path: str,
    encoder: nn.Module,
    head: nn.Module,
    state: TrainState,
    extra: dict[str, Any] | None = None,
) -> None:
    """Saves raw and EMA weights, optimiser state, phase and step.

    Call it with the raw weights in place (not inside `Ema.swapped`). The
    file is written next to `path` and moved into place, so an interruption
    leaves the previous checkpoint intact. `extra` (plain values only) is
    stored as is and read back by `saved_extra`.
    """
    names = _names(encoder, head)
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "head": head.state_dict(),
            "ema": state.ema.state_dict(names),
            "optimizer": state.optimizer.state_dict(),
            "fine_tune": state.fine_tune,
            "step": state.step,
            "extra": dict(extra or {}),
        },
        path + ".tmp",
    )
    os.replace(path + ".tmp", path)


def saved_extra(path: str) -> dict[str, Any]:
    """The `extra` a checkpoint was saved with, without reading its tensors."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return ckpt.get("extra", {})


def load(
    path: str, encoder: nn.Module, head: nn.Module, state: TrainState
) -> None:
    """Restores what `save` wrote into a state built for the same phase.

    Raises:
        ValueError: If the checkpoint is from the other phase.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["fine_tune"] != state.fine_tune:
        raise ValueError("checkpoint was saved for a different phase")
    encoder.load_state_dict(ckpt["encoder"])
    head.load_state_dict(ckpt["head"])
    state.optimizer.load_state_dict(ckpt["optimizer"])
    state.ema.load_state_dict(ckpt["ema"], _names(encoder, head))
    state.step = ckpt["step"]


def read_checkpoint(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Reads a `.pt` checkpoint, or a published `.safetensors` one.

    A `.safetensors` file holds the inference (EMA) weights flat, keyed
    `encoder.<name>` and `head.<name>`; it comes back in the `.pt` layout
    (`encoder`, `head`, an empty `ema`) so both load the same way.
    """
    if pathlib.Path(path).suffix == ".safetensors":
        from safetensors.torch import load_file

        nested: dict[str, Any] = {"encoder": {}, "head": {}, "ema": {}}
        for key, value in load_file(str(path), device="cpu").items():
            part, _, name = key.partition(".")
            if part not in ("encoder", "head") or not name:
                raise ValueError(f"{path}: unexpected tensor {key!r}")
            nested[part][name] = value
        return nested
    return torch.load(path, map_location="cpu", weights_only=True)


def apply_inference_weights(
    ckpt: Mapping[str, Any], encoder: nn.Module, head: nn.Module
) -> None:
    """Puts a checkpoint's EMA weights in place (raw for the rest)."""
    encoder.load_state_dict(ckpt["encoder"])
    head.load_state_dict(ckpt["head"])
    params = dict(encoder.named_parameters(prefix="encoder"))
    params.update(head.named_parameters(prefix="head"))
    with torch.no_grad():
        for name, value in ckpt["ema"].items():
            params[name].copy_(value)


def load_for_inference(path: str, encoder: nn.Module, head: nn.Module) -> None:
    """Loads a checkpoint's EMA weights (raw for anything not averaged)."""
    apply_inference_weights(read_checkpoint(path), encoder, head)
