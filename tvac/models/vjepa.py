"""V-JEPA 2.1 encoder and its pooled patch tokens for thermal track crops.

The model code comes from Meta's repository, pinned as the git submodule
`third_party/vjepa2`.
"""

import contextlib
import functools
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
POOLING = ("grid", "foveated")


_ORIG_SDP_KERNEL = getattr(torch.backends.cuda, "sdp_kernel", None)
_SDP_PATCHED = False


def _sdp_kernel_no_break(
    *args: object, **kwargs: object
) -> contextlib.AbstractContextManager[None]:
    """No-op for zero-arg `sdp_kernel()` calls to avoid dynamo graph breaks."""
    if not args and not kwargs:
        return contextlib.nullcontext()
    assert _ORIG_SDP_KERNEL is not None
    return _ORIG_SDP_KERNEL(*args, **kwargs)


def _patch_sdp_kernel() -> None:
    """Avoids 24 dynamo graph breaks in vendored `vjepa2` attention blocks.

    `third_party/vjepa2` wraps every SDPA call in the deprecated zero-arg
    `with torch.backends.cuda.sdp_kernel():`, which `torch.compile` cannot
    trace and hits `recompile_limit`. PyTorch already enables Flash/MemEff
    SDPA by default, so a zero-arg call can safely return `nullcontext()`.
    """
    global _SDP_PATCHED
    if _SDP_PATCHED or _ORIG_SDP_KERNEL is None:
        return
    torch.backends.cuda.sdp_kernel = _sdp_kernel_no_break  # type: ignore[assignment]
    _SDP_PATCHED = True


def _vit() -> ModuleType:
    if not (VJEPA_ROOT / "app").is_dir():
        raise ImportError(
            f"V-JEPA 2 code not found at {VJEPA_ROOT}; run "
            "`git submodule update --init`"
        )
    if str(VJEPA_ROOT) not in sys.path:
        sys.path.insert(0, str(VJEPA_ROOT))
    _patch_sdp_kernel()
    from app.vjepa_2_1.models import vision_transformer

    return vision_transformer


def build_encoder(
    size: str = "base",
    trainable: bool = False,
    *,
    grad_checkpoint: bool | None = None,
) -> nn.Module:
    """Builds a randomly initialised V-JEPA 2.1 video ViT.

    Args:
        size: Architecture name in the V-JEPA code, e.g. "base" or "tiny".
        trainable: Enables drop-path 0.1 and activation checkpointing for
            fine-tuning.
        grad_checkpoint: Override activation checkpointing (defaults to
            `trainable`).

    Returns:
        The encoder, on the CPU.
    """
    use_ckpt = trainable if grad_checkpoint is None else grad_checkpoint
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
        use_activation_checkpointing=use_ckpt,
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


@functools.cache
def _imagenet_norm(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)
    return mean, std


def input_clips(
    clips: torch.Tensor, res: int, device: torch.device
) -> torch.Tensor:
    """Resizes and normalises uint8 crops as the encoders' input.

    Args:
        clips: uint8 (batch, frames, height, width) greyscale ΔT crops, fed
            to all three colour channels, or (batch, frames, 3, height,
            width) crops whose channels are fed as the colour channels.
        res: Square input resolution; crops are resized bicubically.
        device: Where to put the result.

    Returns:
        float32 (batch, frames, 3, res, res).
    """
    b, n_frames = clips.shape[:2]
    x = clips.to(device, non_blocking=True).float().div(255)
    mean, std = _imagenet_norm(torch.device(device))
    if clips.ndim == 4:
        x = F.interpolate(
            x.flatten(0, 1)[:, None], size=(res, res), mode="bicubic"
        )
        x = x.clamp(0, 1).view(b, n_frames, 1, res, res)
        return (x.expand(-1, -1, 3, -1, -1) - mean) / std
    x = F.interpolate(x.flatten(0, 1), size=(res, res), mode="bicubic")
    return (x.clamp(0, 1).view(b, n_frames, 3, res, res) - mean) / std


def _fovea_bounds(side: int) -> tuple[int, int]:
    """Coarse-grid `[lo, hi)` rows and columns kept at 1×1 patch resolution."""
    f = side - 4 if side >= 5 else max(1, side - 2)
    lo = (side - f) // 2
    return lo, lo + f


def _fovea_counts(grid: int) -> tuple[int, int]:
    """(outer 2×2 cells, inner 1×1 patches) per tubelet for `grid`."""
    side = grid // POOL
    lo, hi = _fovea_bounds(side)
    f = hi - lo
    return side * side - f * f, (f * POOL) ** 2


@functools.cache
def _fovea_tables(
    grid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precomputed (outer_mask, outer_patches, inner_patches) on CPU."""
    side = grid // POOL
    lo, hi = _fovea_bounds(side)
    outer_mask = torch.ones((side, side), dtype=torch.bool)
    outer_mask[lo:hi, lo:hi] = False
    outer_rc = outer_mask.nonzero(as_tuple=False)
    offsets = torch.arange(POOL)
    rows = outer_rc[:, 0:1] * POOL + offsets
    cols = outer_rc[:, 1:2] * POOL + offsets
    outer_p = (rows[:, :, None] * grid + cols[:, None, :]).reshape(-1, POOL**2)
    inner_r = torch.arange(lo * POOL, hi * POOL)
    inner_p = (inner_r[:, None] * grid + inner_r[None, :]).reshape(-1)
    return outer_mask, outer_p, inner_p


def pool_grid(t: torch.Tensor) -> torch.Tensor:
    """Average-pools (batch, tubelets, grid, grid, dim) tokens 2×2.

    Returns:
        float32 (batch, tubelets · (grid / 2)², dim), ordered by tubelet,
        then row, then column.
    """
    b, n, grid = t.shape[:3]
    t = F.avg_pool2d(t.float().permute(0, 1, 4, 2, 3).flatten(0, 1), POOL)
    t = t.view(b, n, -1, grid // POOL, grid // POOL)
    return t.permute(0, 1, 3, 4, 2).reshape(b, -1, t.shape[2])


def pool_foveated(t: torch.Tensor) -> torch.Tensor:
    """2×2-pools the outer border and keeps the centre patches unpooled (1×1).

    For a 14×14 patch grid (224 px), the centre 6×6 patches (36 tokens) stay
    at full resolution and the surrounding 2-cell border is pooled 2×2 (40
    tokens), giving 76 tokens per tubelet: all outer cells first (by tubelet,
    row, column), then all inner patches (by tubelet, row, column).

    Returns:
        float32 (batch, tubelets · (n_outer + n_inner), dim).
    """
    b, n, grid, _, dim = t.shape
    side = grid // POOL
    lo, hi = _fovea_bounds(side)
    outer_mask, _, _ = _fovea_tables(grid)
    tf = t.float()
    coarse = F.avg_pool2d(tf.permute(0, 1, 4, 2, 3).flatten(0, 1), POOL)
    coarse = coarse.view(b, n, dim, side, side).permute(0, 1, 3, 4, 2)
    outer = coarse[:, :, outer_mask.to(t.device), :].reshape(b, -1, dim)
    inner = tf[:, :, lo * POOL : hi * POOL, lo * POOL : hi * POOL, :].reshape(
        b, -1, dim
    )
    return torch.cat([outer, inner], dim=1)


def pool_tokens(t: torch.Tensor, pool: str = "grid") -> torch.Tensor:
    """Pools (batch, tubelets, grid, grid, dim) tokens with `pool`."""
    if pool == "grid":
        return pool_grid(t)
    if pool == "foveated":
        return pool_foveated(t)
    raise ValueError(f"unknown pool {pool!r}; use one of {POOLING}")


def n_cells(n_frames: int, res: int = INPUT_RES, pool: str = "grid") -> int:
    """Pooled tokens per track for `pool` ("grid" or "foveated")."""
    tubelets = n_frames // TUBELET
    grid = res // PATCH
    if pool == "grid":
        return tubelets * (grid // POOL) ** 2
    if pool == "foveated":
        n_outer, n_inner = _fovea_counts(grid)
        return tubelets * (n_outer + n_inner)
    raise ValueError(f"unknown pool {pool!r}; use one of {POOLING}")


def random_cells(
    batch: int,
    n_frames: int,
    res: int,
    keep: float,
    device: torch.device | str,
    generator: torch.Generator | None = None,
    pool: str = "grid",
) -> torch.Tensor:
    """Draws the pooled cells each track keeps, uniformly.

    Args:
        batch: Number of tracks.
        n_frames: Frames per clip.
        res: Encoder input resolution.
        keep: Fraction of the track's cells to keep, in (0, 1].
        device: Where to put the result.
        generator: CPU generator to draw from (default: the global one).
        pool: Token pooling layout ("grid" or "foveated").

    Returns:
        int64 (batch, k) cell indices in `pooled_tokens`'s order, ascending,
        with k = round(keep × cells), at least 1.

    Raises:
        ValueError: If `keep` is not in (0, 1] or `pool` is unknown.
    """
    if not 0 < keep <= 1:
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    if pool == "grid":
        n = n_cells(n_frames, res, pool)
        k = max(1, round(keep * n))
        draw = torch.rand(batch, n, generator=generator).argsort(1)[:, :k]
        return draw.sort(1).values.to(device)
    if pool == "foveated":
        tubelets = n_frames // TUBELET
        n_outer, n_inner = _fovea_counts(res // PATCH)
        tot_o, tot_i = tubelets * n_outer, tubelets * n_inner
        ko = max(1, round(keep * tot_o))
        ki = max(1, round(keep * tot_i))
        outer = (
            torch.rand(batch, tot_o, generator=generator)
            .argsort(1)[:, :ko]
            .sort(1)
            .values
        )
        inner = (
            torch.rand(batch, tot_i, generator=generator)
            .argsort(1)[:, :ki]
            .sort(1)
            .values
            + tot_o
        )
        return torch.cat([outer, inner], dim=1).to(device)
    raise ValueError(f"unknown pool {pool!r}; use one of {POOLING}")


def cell_patches(cells: torch.Tensor, grid: int) -> torch.Tensor:
    """Encoder token indices of pooled cells.

    Args:
        cells: int64 (batch, k) cell indices, as from `random_cells`.
        grid: Patches per side of the encoder's grid.

    Returns:
        int64 (batch, k · POOL²): each cell's patches, cell by cell.
    """
    side = grid // POOL
    tubelet = cells // (side * side)
    offsets = torch.arange(POOL, device=cells.device)
    rows = (cells // side % side)[..., None] * POOL + offsets
    cols = (cells % side)[..., None] * POOL + offsets
    patches = (
        tubelet[..., None, None] * grid * grid
        + rows[..., :, None] * grid
        + cols[..., None, :]
    )
    return patches.flatten(1)


MULTILAYER_COUNT = 3


def multilayer_indices(depth: int) -> tuple[int, ...]:
    """0-indexed transformer blocks read out when `multilayer=True`.

    Picks evenly spaced mid-to-late blocks: `(5, 8, 11)` for 12-block ViT-B
    (1-indexed blocks 6, 9, 12) and `(11, 17, 23)` for 24-block ViT-L.
    """
    if depth < MULTILAYER_COUNT:
        raise ValueError(
            f"encoder depth {depth} < {MULTILAYER_COUNT} for multilayer readout"
        )
    return (depth // 2 - 1, (3 * depth) // 4 - 1, depth - 1)


def _pool_foveated_raw(
    t: torch.Tensor,
    is_outer: torch.Tensor,
    k_outer: int,
    n_cells_k: int,
) -> torch.Tensor:
    b = len(t)
    n_op = k_outer * POOL * POOL
    t_outer = t[:, :n_op].view(b, k_outer, POOL * POOL, -1).mean(2)
    t_inner = t[:, n_op:]
    if is_outer[:, :k_outer].all():
        return torch.cat([t_outer, t_inner], dim=1)
    out = torch.empty(
        (b, n_cells_k, t.shape[-1]), dtype=t.dtype, device=t.device
    )
    out[is_outer] = t_outer.reshape(-1, t.shape[-1])
    out[~is_outer] = t_inner.reshape(-1, t.shape[-1])
    return out


def _run_encoder_layers(
    encoder: nn.Module,
    x: torch.Tensor,
    masks: torch.Tensor | None,
    multilayer: bool,
) -> list[torch.Tensor]:
    if not multilayer:
        out = encoder(x) if masks is None else encoder(x, masks=masks)
        return [out.float()]
    blocks = encoder.blocks
    assert isinstance(blocks, nn.ModuleList)
    indices = multilayer_indices(len(blocks))
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for slot, idx in enumerate(indices):

        def _make_hook(s: int):
            def _hook(_mod: nn.Module, _inp: object, out: object) -> None:
                val = out[0] if isinstance(out, tuple) else out
                assert isinstance(val, torch.Tensor)
                captured[s] = val

            return _hook

        hooks.append(blocks[idx].register_forward_hook(_make_hook(slot)))
    try:
        _ = encoder(x) if masks is None else encoder(x, masks=masks)
    finally:
        for h in hooks:
            h.remove()
    layers = []
    for slot in range(len(indices)):
        t = captured[slot].float()
        layers.append(F.layer_norm(t, (t.shape[-1],)))
    return layers


def _encode_foveated_cells(
    encoder: nn.Module,
    x: torch.Tensor,
    cells: torch.Tensor,
    n_tubelets: int,
    grid: int,
    multilayer: bool = False,
) -> torch.Tensor:
    b = len(x)
    n_outer, n_inner = _fovea_counts(grid)
    tot_o = n_tubelets * n_outer
    is_outer = cells < tot_o
    k_outer = int(is_outer[0].sum().item())
    if not (is_outer.sum(1) == k_outer).all():
        raise ValueError(
            "each track in a batch must keep the same number of outer cells"
        )
    _, outer_tbl, inner_tbl = _fovea_tables(grid)
    outer_tbl = outer_tbl.to(cells.device)
    inner_tbl = inner_tbl.to(cells.device)
    outer_c = cells[is_outer].view(b, k_outer)
    inner_c = cells[~is_outer].view(b, cells.shape[1] - k_outer) - tot_o
    outer_p = (
        (outer_c // n_outer)[..., None] * (grid * grid)
        + outer_tbl[outer_c % n_outer]
    ).flatten(1)
    inner_p = (inner_c // n_inner) * (grid * grid) + inner_tbl[
        inner_c % n_inner
    ]
    masks = torch.cat([outer_p, inner_p], dim=1)
    layers = _run_encoder_layers(encoder, x, masks, multilayer)
    pooled = [
        _pool_foveated_raw(t, is_outer, k_outer, cells.shape[1]) for t in layers
    ]
    return torch.stack(pooled, dim=1) if multilayer else pooled[0]


def pooled_tokens(
    encoder: nn.Module,
    clips: torch.Tensor,
    res: int = INPUT_RES,
    cells: torch.Tensor | None = None,
    pool: str = "grid",
    multilayer: bool = False,
) -> torch.Tensor:
    """Encodes clips and pools the patch grid according to `pool`.

    Args:
        encoder: V-JEPA encoder.
        clips: uint8 crops, as for `input_clips`.
        res: Square input resolution; crops are resized bicubically.
        cells: int64 (batch, k) pooled cells to keep, as from
            `random_cells`; the encoder then only sees their patches.
        pool: "grid" (uniform 2×2 average pool) or "foveated" (centre
            patches kept unpooled, outer border pooled 2×2).
        multilayer: If True, reads out `MULTILAYER_COUNT` evenly spaced
            mid-to-late blocks and returns `(batch, L, n_tokens, dim)`.

    Returns:
        float32 `(batch, n_cells(frames, res, pool), dim)` tokens (or
        `(batch, MULTILAYER_COUNT, ..., dim)` when `multilayer=True`).
    """
    device = next(encoder.parameters()).device
    b, n_frames = clips.shape[:2]
    grid = res // PATCH
    x = input_clips(clips, res, device).transpose(1, 2)
    if cells is None:
        layers = _run_encoder_layers(encoder, x, None, multilayer)
        pooled = [
            pool_tokens(t.view(b, n_frames // TUBELET, grid, grid, -1), pool)
            for t in layers
        ]
        return torch.stack(pooled, dim=1) if multilayer else pooled[0]
    cells = cells.to(device)
    if pool == "foveated":
        return _encode_foveated_cells(
            encoder, x, cells, n_frames // TUBELET, grid, multilayer=multilayer
        )
    if pool != "grid":
        raise ValueError(f"unknown pool {pool!r}; use one of {POOLING}")
    layers = _run_encoder_layers(
        encoder, x, cell_patches(cells, grid), multilayer
    )
    pooled = [
        t.view(b, cells.shape[1], POOL * POOL, -1).mean(2) for t in layers
    ]
    return torch.stack(pooled, dim=1) if multilayer else pooled[0]
