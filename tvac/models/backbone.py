"""The encoders a track model can start from, behind one interface."""

import torch
from torch import nn

from tvac.models import levjepa
from tvac.models import vjepa

BACKBONES = ("levjepa", "vjepa2.1")


def pooled_tokens(
    encoder: nn.Module, clips: torch.Tensor, res: int = vjepa.INPUT_RES
) -> torch.Tensor:
    """The head's input tokens, from a V-JEPA 2.1 or a LeVJEPA encoder."""
    if levjepa.is_levjepa(encoder):
        return levjepa.pooled_tokens(encoder, clips, res)
    return vjepa.pooled_tokens(encoder, clips, res)
