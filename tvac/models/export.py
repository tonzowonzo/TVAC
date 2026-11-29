"""ONNX export and inference benchmarking helpers for TVAC models."""

import time
from typing import Any

import numpy as np
import torch
from torch import nn

from tvac.data import classes
from tvac.features import physics
from tvac.models import augment
from tvac.models import backbone
from tvac.models import head as head_lib
from tvac.models import vjepa


class ExportableTVAC(nn.Module):
    """End-to-end wrapper taking uint8/float crops (+ optional physics)."""

    def __init__(
        self,
        encoder: nn.Module,
        head: head_lib.TokenHead,
        pool: str = "foveated",
        res: int = vjepa.INPUT_RES,
    ) -> None:
        """Initialises the export wrapper.

        Args:
            encoder: V-JEPA 2.1 or LeVJEPA encoder.
            head: Attentive classification head.
            pool: Token pooling layout (`"grid"` or `"foveated"`).
            res: Spatial input resolution.
        """
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.pool = pool
        self.res = res

    def forward(
        self,
        crops: torch.Tensor,
        phys: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Maps `(B, T, 3, H, W)` or `(B, T, H, W)` crops to `(B, C)` logits."""
        tok = backbone.pooled_tokens(
            self.encoder, crops, self.res, pool=self.pool
        )
        return self.head(tok, phys)


def build_synthetic_model(
    pool: str = "foveated",
    with_physics: bool = True,
    res: int = vjepa.INPUT_RES,
    size: str = "base",
) -> tuple[nn.Module, head_lib.TokenHead]:
    """Builds an untrained V-JEPA + TokenHead for benchmarking or export."""
    encoder = vjepa.build_encoder(size)
    n_tokens = vjepa.n_cells(augment.N_FRAMES, res, pool)
    n_physics = len(physics.TOKEN_COLUMNS) if with_physics else 0
    embed_dim = int(encoder.embed_dim)  # type: ignore[arg-type]
    head = head_lib.TokenHead(
        len(classes.CLASSES),
        n_tokens,
        embed_dim,
        n_physics=n_physics,
    )
    return encoder.eval(), head.eval()


@torch.no_grad()
def benchmark_model(
    encoder: nn.Module,
    head: head_lib.TokenHead,
    *,
    pool: str,
    device: str,
    batch_sizes: tuple[int, ...] = (1, 8, 16),
    warmup: int = 2,
    iters: int = 10,
    res: int = vjepa.INPUT_RES,
    has_physics: bool = True,
) -> list[dict[str, Any]]:
    """Measures latency, throughput, and peak CUDA memory across batch sizes.

    Args:
        encoder: Loaded encoder in eval mode.
        head: Loaded head in eval mode.
        pool: Token pooling layout (`"grid"` or `"foveated"`).
        device: Target torch device string.
        batch_sizes: Batch sizes to benchmark.
        warmup: Untimed warmup iterations per batch size.
        iters: Timed iterations per batch size.
        res: Encoder spatial resolution.
        has_physics: Whether `head` expects a physics feature tensor.

    Returns:
        List of benchmark result dicts, one per batch size.
    """
    dev = torch.device(device)
    encoder = encoder.to(dev).eval()
    head = head.to(dev).eval()
    if dev.type == "cuda":
        amp_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        amp = torch.autocast("cuda", dtype=amp_dtype)
    elif dev.type == "mps":
        amp = torch.autocast("mps", dtype=torch.float16)
    else:
        amp = torch.autocast("cpu", enabled=False)

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elif dev.type == "mps":
            torch.mps.synchronize()

    rows: list[dict[str, Any]] = []
    for bs in batch_sizes:
        x = torch.randint(
            0, 256, (bs, augment.N_FRAMES, 3, 48, 48), dtype=torch.uint8
        )
        ph = (
            torch.zeros((bs, len(physics.TOKEN_COLUMNS)), dtype=torch.float32)
            if has_physics
            else None
        )
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        with amp:
            for _ in range(warmup):
                tok = backbone.pooled_tokens(encoder, x, res, pool=pool)
                _ = head(tok, None if ph is None else ph.to(dev))
            _sync()
            times_ms: list[float] = []
            for _ in range(iters):
                t0 = time.perf_counter()
                tok = backbone.pooled_tokens(encoder, x, res, pool=pool)
                _ = head(tok, None if ph is None else ph.to(dev))
                _sync()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms, dtype=np.float64)
        p50_batch = float(np.median(arr))
        p95_batch = float(np.percentile(arr, 95))
        peak_mb = (
            round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1)
            if dev.type == "cuda"
            else None
        )
        rows.append(
            {
                "device": device,
                "pool": pool,
                "batch_size": bs,
                "batch_p50_ms": round(p50_batch, 2),
                "ms_per_track_p50": round(p50_batch / bs, 2),
                "ms_per_track_p95": round(p95_batch / bs, 2),
                "tracks_per_s": round(1000.0 * bs / max(p50_batch, 1e-6), 2),
                "peak_vram_mb": peak_mb,
            }
        )
    return rows
