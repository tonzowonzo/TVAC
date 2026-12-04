"""Class probabilities for track crops."""

import numpy as np
import torch
from torch import nn

from tvac.models import backbone
from tvac.models import vjepa


@torch.no_grad()
def predict_proba(
    encoder: nn.Module,
    head: nn.Module,
    crops: np.ndarray,
    batch_size: int = 48,
    res: int = vjepa.INPUT_RES,
    physics: np.ndarray | None = None,
    pool: str = "grid",
    multilayer: bool = False,
) -> np.ndarray:
    """Softmax class probabilities.

    Args:
        encoder: V-JEPA 2.1 or LeVJEPA encoder.
        head: Classification head.
        crops: uint8 (n, frames, side, side) ΔT crops, may be a memmap.
        batch_size: Tracks per forward pass.
        res: Encoder input resolution.
        physics: (n, n_physics) features for a head with a physics token.
        pool: Token pooling layout ("grid" or "foveated").
        multilayer: Read out multiple mid-to-late V-JEPA blocks.

    Returns:
        float32 (n, n_classes).
    """
    encoder.eval()
    head.eval()
    device = next(head.parameters()).device
    if device.type == "cuda":
        amp_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        amp = torch.autocast("cuda", dtype=amp_dtype)
    elif device.type == "mps":
        amp = torch.autocast("mps", dtype=torch.float16)
    else:
        amp = torch.autocast("cpu", enabled=False)
    out = []
    with amp:
        for lo in range(0, len(crops), batch_size):
            x = torch.from_numpy(
                np.ascontiguousarray(crops[lo : lo + batch_size])
            )
            tok = backbone.pooled_tokens(
                encoder, x, res, pool=pool, multilayer=multilayer
            )
            if physics is None:
                logits = head(tok)
            else:
                ph = torch.from_numpy(np.asarray(physics[lo : lo + batch_size]))
                logits = head(tok, ph.to(device))
            out.append(logits.float().softmax(1).cpu().numpy())
    if not out:
        last = head.head[-1]  # type: ignore[index]
        assert isinstance(last, nn.Linear)
        return np.zeros((0, last.out_features), np.float32)
    return np.concatenate(out)
