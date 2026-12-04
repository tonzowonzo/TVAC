"""The encoders a track model can start from, behind one interface."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from tvac.models import levjepa
from tvac.models import vjepa

BACKBONES = ("levjepa", "vjepa2.1")


def from_checkpoint(ckpt: Mapping[str, Any]) -> nn.Module:
    """Builds the encoder matching a saved training checkpoint.

    Detects LeVJEPA vs V-JEPA 2.1 from the encoder weights and picks the
    architecture size from the head's input width.

    Raises:
        ValueError: If no encoder size matches the checkpoint's width.
    """
    d_in = ckpt["head"]["inp.0.weight"].shape[0]
    if "readout" in ckpt["encoder"]:
        return levjepa.build_encoder(levjepa.size_for_width(d_in))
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
    """The head's input tokens, from a V-JEPA 2.1 or a LeVJEPA encoder.

    `cells` and `multilayer` (V-JEPA 2.1 only) keep some of each track's
    pooled cells or read out multiple mid-to-late blocks, as in
    `vjepa.pooled_tokens`.

    Raises:
        ValueError: If `cells` or `multilayer` is given for a LeVJEPA encoder.
    """
    if levjepa.is_levjepa(encoder):
        if cells is not None:
            raise ValueError("token dropping is for V-JEPA 2.1 encoders")
        if multilayer:
            raise ValueError("multilayer readout is for V-JEPA 2.1 encoders")
        return levjepa.pooled_tokens(encoder, clips, res, pool)
    if pool == "grid" and not multilayer:
        return vjepa.pooled_tokens(encoder, clips, res, cells)
    return vjepa.pooled_tokens(
        encoder, clips, res, cells, pool=pool, multilayer=multilayer
    )
