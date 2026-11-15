"""The encoders a track model can start from, behind one interface."""

import torch
from torch import nn

from tvac.models import levjepa
from tvac.models import vjepa

BACKBONES = ("levjepa", "vjepa2.1")


def pooled_tokens(
    encoder: nn.Module,
    clips: torch.Tensor,
    res: int = vjepa.INPUT_RES,
    cells: torch.Tensor | None = None,
) -> torch.Tensor:
    """The head's input tokens, from a V-JEPA 2.1 or a LeVJEPA encoder.

    `cells` (V-JEPA 2.1 only) keeps some of each track's pooled cells, as in
    `vjepa.pooled_tokens`.

    Raises:
        ValueError: If `cells` is given for a LeVJEPA encoder.
    """
    if levjepa.is_levjepa(encoder):
        if cells is not None:
            raise ValueError("token dropping is for V-JEPA 2.1 encoders")
        return levjepa.pooled_tokens(encoder, clips, res)
    return vjepa.pooled_tokens(encoder, clips, res, cells)
