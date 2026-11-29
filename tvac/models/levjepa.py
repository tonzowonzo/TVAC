"""LeVJEPA video encoder for thermal track tubes.

The model code comes from MLO-lab's repository, pinned as the git submodule
`third_party/levjepa`. Only its MIT-licensed `model.py` and `loss.py` are
loaded; its `legacy/` code is CC BY-NC.
"""

import functools
import importlib.util
import pathlib
import sys
from types import ModuleType

import torch
from torch import nn
from torch.utils import checkpoint

from tvac.models import augment
from tvac.models import vjepa

ROOT = pathlib.Path(__file__).resolve().parents[2] / "third_party/levjepa"
PATCH = 16
DEPTH = 12
# Width and heads per size; head width 64 as in the paper's ViTs.
SIZES = {"tiny": (192, 3), "small": (384, 6), "base": (768, 12)}


@functools.cache
def _module(name: str) -> ModuleType:
    """Loads `third_party/levjepa/<name>.py` under a name of its own.

    The repository's top-level modules have generic names (`model`, `loss`),
    so they are not put on `sys.path`.
    """
    path = ROOT / f"{name}.py"
    if not path.is_file():
        raise ImportError(
            f"LeVJEPA code not found at {ROOT}; run "
            "`git submodule update --init`"
        )
    full = f"tvac_levjepa_{name}"
    spec = importlib.util.spec_from_file_location(full, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load LeVJEPA module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


def _checkpointed(block: nn.Module) -> None:
    """Recomputes `block`'s activations in the backward pass."""
    forward = block.forward

    def run(x: torch.Tensor, rope: tuple, mask: object) -> torch.Tensor:
        return checkpoint.checkpoint(
            forward, x, rope, mask, use_reentrant=False
        )

    block.forward = run


def build_encoder(
    size: str = "base",
    attention_window: int = augment.N_FRAMES,
    checkpointing: bool = False,
) -> nn.Module:
    """Builds a randomly initialised LeVJEPA encoder.

    Attention is block-causal over frames, each frame seeing at most
    `attention_window` frames back; the default covers a whole track clip.

    Args:
        size: A key of `SIZES`.
        attention_window: Frames a token attends back to.
        checkpointing: Recomputes block activations in the backward pass,
            trading compute for memory.

    Returns:
        The encoder, on the CPU, with `embed_dim` set.

    Raises:
        ValueError: If `size` is not a key of `SIZES`.
    """
    if size not in SIZES:
        raise ValueError(
            f"no LeVJEPA size {size!r}; use one of {sorted(SIZES)}"
        )
    dim, heads = SIZES[size]
    encoder = _module("model").Encoder(
        patch_size=PATCH,
        residual_dim=dim,
        num_heads=heads,
        depth=DEPTH,
        attention_window=attention_window,
    )
    encoder.embed_dim = dim
    if checkpointing:
        for block in encoder.blocks:
            _checkpointed(block)
    return encoder


def build_projector(dim: int, hidden: int = 2048, out: int = 256) -> nn.Module:
    """The pretraining projector (MLP with batch norm) on readout tokens."""
    return _module("model").Projector(dim, hidden, out)


def build_sigreg() -> nn.Module:
    """SIGReg, the regulariser that keeps the embeddings isotropic Gaussian."""
    return _module("loss").SIGReg()


def is_levjepa(encoder: nn.Module) -> bool:
    """Whether `encoder` is a LeVJEPA encoder, also when wrapped.

    It has the readout token, which `predict.py` also detects it by.
    """
    return isinstance(getattr(encoder, "readout", None), nn.Parameter)


def size_for_width(dim: int) -> str:
    """The `SIZES` key of an encoder `dim` wide.

    Raises:
        ValueError: If no size has that width.
    """
    for size, (width, _) in SIZES.items():
        if width == dim:
            return size
    raise ValueError(f"no LeVJEPA size is {dim} wide")


def pooled_tokens(
    encoder: nn.Module,
    clips: torch.Tensor,
    res: int = vjepa.INPUT_RES,
    pool: str = "grid",
) -> torch.Tensor:
    """Encodes clips into the tokens `vjepa.pooled_tokens` gives its head.

    Frames are encoded one token per patch; tokens are averaged over
    frame pairs (V-JEPA 2.1's tubelets) and pooled with `pool`, so the
    head sees the same token count and order with either encoder.

    Args:
        encoder: LeVJEPA encoder.
        clips: uint8 crops, as for `vjepa.input_clips`.
        res: Square input resolution; crops are resized bicubically.
        pool: Token pooling layout ("grid" or "foveated").

    Returns:
        float32 (batch, n_cells(frames, res, pool), dim) tokens.
    """
    device = next(encoder.parameters()).device
    b, n_frames = clips.shape[:2]
    grid = res // PATCH
    _, patches, _ = encoder(vjepa.input_clips(clips, res, device))
    t = patches.float().view(
        b, n_frames // vjepa.TUBELET, vjepa.TUBELET, grid, grid, -1
    )
    return vjepa.pool_tokens(t.mean(2), pool)


def load_pretrained(encoder: nn.Module, path: str | pathlib.Path) -> None:
    """Loads the EMA encoder of a `pretrain_levjepa.py` file, strictly."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    encoder.load_state_dict(state["ema_encoder"], strict=True)


def saved_size(path: str | pathlib.Path) -> str:
    """The encoder size a `pretrain_levjepa.py` file was trained at."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return str(state["config"]["size"])
