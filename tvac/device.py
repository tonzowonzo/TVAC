"""The torch device scripts run on by default."""

import torch


def default() -> str:
    """CUDA if there is a GPU, else Apple's MPS, else the CPU.

    MPS needs macOS 14 or newer here, for the bf16 the models autocast to.
    """
    if torch.cuda.is_available():
        return "cuda"
    mps = torch.backends.mps
    if mps.is_available() and mps.is_macos_or_newer(14, 0):
        return "mps"
    return "cpu"
