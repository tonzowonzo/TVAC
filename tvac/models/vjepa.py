"""V-JEPA 2.1 encoder and its pooled patch tokens for thermal track crops.

The model code comes from Meta's repository, pinned as the git submodule
`third_party/vjepa2`.
"""

import pathlib
import sys
from types import ModuleType

import torch
import torch.nn.functional as F
from torch import nn

VJEPA_ROOT = pathlib.Path(__file__).resolve().parents[2] / "third_party/vjepa2"
CHECKPOINT_ROOT = "https://dl.fbaipublicfiles.com/vjepa2"
CHECKPOINTS = {
    "base": ("vjepa2_1_vitb_dist_vitG_384.pt", "848a77c33cc9e664"),
    "large": ("vjepa2_1_vitl_dist_vitG_384.pt", "7ea9b7cb4a75d106"),
}
EMBED_DIMS = {"base": 768, "large": 1024}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH = 16
TUBELET = 2
INPUT_RES = 224
POOL = 2


def _vit() -> ModuleType:
    if not (VJEPA_ROOT / "app").is_dir():
        raise ImportError(
            f"V-JEPA 2 code not found at {VJEPA_ROOT}; run "
            "`git submodule update --init`"
        )
    if str(VJEPA_ROOT) not in sys.path:
        sys.path.insert(0, str(VJEPA_ROOT))
    from app.vjepa_2_1.models import vision_transformer

    return vision_transformer


def build_encoder(size: str = "base", trainable: bool = False) -> nn.Module:
    """Builds a randomly initialised V-JEPA 2.1 video ViT.

    Args:
        size: Architecture name in the V-JEPA code, e.g. "base" or "tiny".
        trainable: Enables drop-path 0.1 and activation checkpointing for
            fine-tuning.

    Returns:
        The encoder, on the CPU.
    """
    return getattr(_vit(), f"vit_{size}")(
        patch_size=PATCH,
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=TUBELET,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        drop_path_rate=0.1 if trainable else 0.0,
        use_activation_checkpointing=trainable,
    )


def checkpoint_path(
    size: str = "base",
    cache_dir: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """Returns the local V-JEPA 2.1 checkpoint, downloading it if needed.

    Args:
        size: Encoder size, a key of `CHECKPOINTS`.
        cache_dir: Where to keep it; defaults to torch hub's checkpoint dir.

    Raises:
        ValueError: If `CHECKPOINTS` has no checkpoint for `size`.
    """
    if size not in CHECKPOINTS:
        raise ValueError(
            f"no V-JEPA 2.1 checkpoint for size {size!r}; "
            f"use one of {sorted(CHECKPOINTS)}"
        )
    name, sha256_prefix = CHECKPOINTS[size]
    root = pathlib.Path(
        cache_dir or pathlib.Path(torch.hub.get_dir()) / "checkpoints"
    )
    path = root / name
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            f"{CHECKPOINT_ROOT}/{name}", str(path), hash_prefix=sha256_prefix
        )
    return path


def load_pretrained(encoder: nn.Module, path: str | pathlib.Path) -> None:
    """Loads the EMA encoder weights of an official checkpoint, strictly."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    encoder.load_state_dict(
        {
            k.replace("module.", "").replace("backbone.", ""): v
            for k, v in state["ema_encoder"].items()
        },
        strict=True,
    )


def pooled_tokens(
    encoder: nn.Module, clips: torch.Tensor, res: int = INPUT_RES
) -> torch.Tensor:
    """Encodes clips and average-pools the patch grid 2×2.

    Args:
        encoder: V-JEPA encoder.
        clips: uint8 (batch, frames, height, width) greyscale ΔT crops, fed
            to all three colour channels, or (batch, frames, 3, height,
            width) crops whose channels are fed as the colour channels.
        res: Square input resolution; crops are resized bicubically.

    Returns:
        float32 (batch, frames / 2 · (res / 32)², dim) tokens, ordered by
        tubelet, then row, then column.
    """
    device = next(encoder.parameters()).device
    b, n_frames = clips.shape[:2]
    grid = res // PATCH
    x = clips.to(device, non_blocking=True).float().div(255)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)
    if clips.ndim == 4:
        x = F.interpolate(
            x.flatten(0, 1)[:, None], size=(res, res), mode="bicubic"
        )
        x = x.clamp(0, 1).view(b, n_frames, res, res)
        x = (x[:, None].expand(-1, 3, -1, -1, -1) - mean) / std
    else:
        x = F.interpolate(x.flatten(0, 1), size=(res, res), mode="bicubic")
        x = x.clamp(0, 1).view(b, n_frames, 3, res, res).transpose(1, 2)
        x = (x - mean) / std
    t = encoder(x).float().view(b, n_frames // TUBELET, grid, grid, -1)
    t = F.avg_pool2d(t.permute(0, 1, 4, 2, 3).flatten(0, 1), POOL)
    t = t.view(b, n_frames // TUBELET, -1, grid // POOL, grid // POOL)
    return t.permute(0, 1, 3, 4, 2).reshape(b, -1, t.shape[2])
