"""The V-JEPA 2.1 video encoder interface for TVAC track models."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from tvac.models import vjepa

BACKBONES = ("vjepa2.1",)


def from_checkpoint(ckpt: Mapping[str, Any]) -> nn.Module:
    """Builds the V-JEPA 2.1 encoder matching a saved training checkpoint.

    Picks the architecture size from the head's input width.

    Raises:
        ValueError: If no encoder size matches the checkpoint's width.
    """
    d_in = ckpt["head"]["inp.0.weight"].shape[0]
    sizes = [s for s, d in vjepa.EMBED_DIMS.items() if d == d_in]
    if not sizes:
        raise ValueError(f"head is {d_in} wide; no encoder fits")
    return vjepa.build_encoder(sizes[0])


def pooled_tokens(
    encoder: nn.Module,
    clips: torch.Tensor,
    res: int = vjepa.INPUT_RES,
    cells: torch.Tensor | None = None,
    pool: str = "grid",
    multilayer: bool = False,
) -> torch.Tensor:
    """The head's input tokens from a V-JEPA 2.1 encoder.

    `cells` and `multilayer` keep some of each track's pooled cells or read
    out multiple mid-to-late blocks, as in `vjepa.pooled_tokens`.
    """
    if pool == "grid" and not multilayer:
        return vjepa.pooled_tokens(encoder, clips, res, cells)
    return vjepa.pooled_tokens(
        encoder, clips, res, cells, pool=pool, multilayer=multilayer
    )
