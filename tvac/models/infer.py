"""Class probabilities for track crops."""

import numpy as np
import torch
from torch import nn

from tvac.models import vjepa


@torch.no_grad()
def predict_proba(
    encoder: nn.Module,
    head: nn.Module,
    crops: np.ndarray,
    batch_size: int = 48,
    res: int = vjepa.INPUT_RES,
) -> np.ndarray:
    """Softmax class probabilities.

    Args:
        encoder: V-JEPA encoder.
        head: Classification head.
        crops: uint8 (n, frames, side, side) ΔT crops, may be a memmap.
        batch_size: Tracks per forward pass.
        res: Encoder input resolution.

    Returns:
        float32 (n, n_classes).
    """
    encoder.eval()
    head.eval()
    device = next(head.parameters()).device
    out = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for lo in range(0, len(crops), batch_size):
            x = torch.from_numpy(
                np.ascontiguousarray(crops[lo : lo + batch_size])
            )
            tok = vjepa.pooled_tokens(encoder, x, res)
            out.append(head(tok).float().softmax(1).cpu().numpy())
    if not out:
        return np.zeros((0, head.head[-1].out_features), np.float32)
    return np.concatenate(out)
