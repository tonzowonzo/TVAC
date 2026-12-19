"""Thermal-native V-JEPA 2.1 + LeJEPA SIGReg self-supervised pretraining.

Trains a native 3D tubelet Vision Transformer directly on 32-frame 3-channel
48x48 radiometric thermal track tubes without RGB upscaling or supervised
class collapse, incorporating 2025-2026 SSL advances:

- **3D-RoPE (V-JEPA 2 / 2.1):** Rotary positional embeddings split across
  `(t, h, w)` applied to Q/K for translation-equivariant thermal motion.
- **Register tokens (DINOv3):** Learned dummy tokens that absorb global
  background/sensor-noise artifacts so spatial patch tokens stay sharp.
- **Dense predictive loss (V-JEPA 2.1):** Supervises both masked target tokens
  and visible context tokens against LayerNorm'd EMA targets to prevent
  context tokens from collapsing into global sinks.
- **SIGReg (LeJEPA, Balestriero & LeCun 2025):** Epps-Pulley characteristic-
  function sketched isotropic Gaussian regularizer that provably prevents
  dimensional collapse without heuristic centering or multi-crop tuning.
- **Stochastic depth (`drop_path`):** Regularizes ViT-Small/Base on pilot runs.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tvac.models import vjepa_ssl
from tvac.ood import CosineKNNOOD

SSLSize = Literal["tiny", "small", "base"]


@dataclasses.dataclass(frozen=True)
class ThermalSSLConfig:
    """Architecture hyperparameters for `ThermalJEPA`."""

    embed_dim: int
    depth: int
    num_heads: int
    pred_dim: int
    pred_depth: int
    pred_heads: int
    n_frames: int = 32
    side: int = 48
    tubelet_t: int = 2
    patch_hw: int = 8
    num_registers: int = 4
    drop_path: float = 0.1

    @property
    def n_t(self) -> int:
        """Temporal token grid size."""
        return self.n_frames // self.tubelet_t

    @property
    def grid(self) -> int:
        """Spatial token grid side."""
        return self.side // self.patch_hw

    @property
    def n_tokens(self) -> int:
        """Total number of 3D tubelet tokens."""
        return self.n_t * self.grid * self.grid


SSL_CONFIGS: dict[SSLSize, ThermalSSLConfig] = {
    "tiny": ThermalSSLConfig(
        embed_dim=192,
        depth=6,
        num_heads=3,
        pred_dim=128,
        pred_depth=3,
        pred_heads=4,
        drop_path=0.05,
    ),
    "small": ThermalSSLConfig(
        embed_dim=384,
        depth=12,
        num_heads=6,
        pred_dim=192,
        pred_depth=4,
        pred_heads=6,
        drop_path=0.1,
    ),
    "base": ThermalSSLConfig(
        embed_dim=768,
        depth=12,
        num_heads=12,
        pred_dim=384,
        pred_depth=6,
        pred_heads=6,
        drop_path=0.1,
    ),
}


def _rope_1d(
    length: int, dim: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(cos, sin)` of shape `(length, dim)` for 1D RoPE."""
    if dim % 2 != 0:
        raise ValueError(f"RoPE axis dim must be even, got {dim}")
    half = dim // 2
    freqs = 1.0 / (
        theta ** (torch.arange(half, dtype=torch.float32) / max(1, half))
    )
    pos = torch.arange(length, dtype=torch.float32)
    angles = torch.outer(pos, freqs)
    angles = torch.cat([angles, angles], dim=-1)
    return torch.cos(angles), torch.sin(angles)


def build_3d_rope(
    n_t: int, grid_h: int, grid_w: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds 3D-RoPE `(cos, sin)` tables `(n_t * h * w, head_dim)`."""
    d_t = (head_dim // 3) // 2 * 2
    d_h = (head_dim // 3) // 2 * 2
    d_w = head_dim - d_t - d_h
    ct, st = _rope_1d(n_t, d_t)
    ch, sh = _rope_1d(grid_h, d_h)
    cw, sw = _rope_1d(grid_w, d_w)
    cos = torch.cat(
        [
            ct[:, None, None, :].expand(n_t, grid_h, grid_w, d_t),
            ch[None, :, None, :].expand(n_t, grid_h, grid_w, d_h),
            cw[None, None, :, :].expand(n_t, grid_h, grid_w, d_w),
        ],
        dim=-1,
    ).reshape(n_t * grid_h * grid_w, head_dim)
    sin = torch.cat(
        [
            st[:, None, None, :].expand(n_t, grid_h, grid_w, d_t),
            sh[None, :, None, :].expand(n_t, grid_h, grid_w, d_h),
            sw[None, None, :, :].expand(n_t, grid_h, grid_w, d_w),
        ],
        dim=-1,
    ).reshape(n_t * grid_h * grid_w, head_dim)
    return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    prefix_tokens: int = 0,
) -> torch.Tensor:
    """Applies 3D-RoPE to `(B, H, N, D)` skipping `prefix_tokens` registers."""
    if prefix_tokens > 0:
        reg = x[:, :, :prefix_tokens]
        tok = x[:, :, prefix_tokens:]
        tok = tok * cos + _rotate_half(tok) * sin
        return torch.cat([reg, tok], dim=2)
    return x * cos + _rotate_half(x) * sin


def _drop_path(
    x: torch.Tensor, drop_prob: float, training: bool
) -> torch.Tensor:
    """Stochastic depth per sample."""
    if drop_prob <= 0.0 or not training:
        return x
    keep = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
    return x * mask


class _TransformerBlock(nn.Module):
    """Pre-norm ViT block with 3D-RoPE and optional stochastic depth."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.drop_path = drop_path
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        *,
        prefix_tokens: int = 0,
    ) -> torch.Tensor:
        b, n, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = apply_rope(q, rope_cos, rope_sin, prefix_tokens=prefix_tokens)
        k = apply_rope(k, rope_cos, rope_sin, prefix_tokens=prefix_tokens)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, c)
        x = x + _drop_path(self.proj(attn), self.drop_path, self.training)
        x = x + _drop_path(
            self.mlp(self.norm2(x)), self.drop_path, self.training
        )
        return x


class ThermalViTEncoder(nn.Module):
    """Native 3D tubelet ViT with 3D-RoPE and DINOv3 register tokens."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(self, cfg: ThermalSSLConfig) -> None:
        """Initializes the 3D tubelet encoder."""
        super().__init__()
        self.cfg = cfg
        self.patch_embed = nn.Conv3d(
            3,
            cfg.embed_dim,
            kernel_size=(cfg.tubelet_t, cfg.patch_hw, cfg.patch_hw),
            stride=(cfg.tubelet_t, cfg.patch_hw, cfg.patch_hw),
        )
        head_dim = cfg.embed_dim // cfg.num_heads
        cos, sin = build_3d_rope(cfg.n_t, cfg.grid, cfg.grid, head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        if cfg.num_registers > 0:
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, cfg.num_registers, cfg.embed_dim)
            )
            nn.init.trunc_normal_(self.registers, std=0.02)
        else:
            self.registers = None

        dpr = [
            cfg.drop_path * i / max(1, cfg.depth - 1) for i in range(cfg.depth)
        ]
        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(
                    cfg.embed_dim, cfg.num_heads, drop_path=dpr[i]
                )
                for i in range(cfg.depth)
            ]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)

    def _gather_rope(
        self, batch: int, indices: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if indices is None:
            cos = self.rope_cos[None, None, :, :]
            sin = self.rope_sin[None, None, :, :]
            return cos, sin
        d = self.rope_cos.shape[-1]
        idx = indices.unsqueeze(-1).expand(-1, -1, d)
        cos = torch.gather(
            self.rope_cos.unsqueeze(0).expand(batch, -1, -1), dim=1, index=idx
        ).unsqueeze(1)
        sin = torch.gather(
            self.rope_sin.unsqueeze(0).expand(batch, -1, -1), dim=1, index=idx
        ).unsqueeze(1)
        return cos, sin

    def forward_tokens(
        self, x: torch.Tensor, indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encodes all tubelets or only those selected by `indices`.

        Args:
            x: Float tensor `(B, T, 3, H, W)` in `[0, 1]`.
            indices: Optional int64 `(B, K)` token indices to keep before
                running Transformer blocks.

        Returns:
            Float tensor `(B, N, D)` or `(B, K, D)` after final LayerNorm
            (register tokens stripped).
        """
        b = x.shape[0]
        h = self.patch_embed(x.permute(0, 2, 1, 3, 4))
        tokens = h.flatten(2).transpose(1, 2)
        if indices is not None:
            idx = indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
            tokens = torch.gather(tokens, dim=1, index=idx)

        n_reg = 0
        if self.registers is not None:
            n_reg = self.registers.shape[1]
            tokens = torch.cat(
                [self.registers.expand(b, -1, -1), tokens], dim=1
            )

        cos, sin = self._gather_rope(b, indices)
        for blk in self.blocks:
            tokens = blk(tokens, cos, sin, prefix_tokens=n_reg)
        tokens = self.norm(tokens)
        return tokens[:, n_reg:].contiguous() if n_reg > 0 else tokens

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Returns mean-pooled `(B, D)` clip embeddings."""
        return self.forward_tokens(x).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for `encode(x)`."""
        return self.encode(x)


class ThermalJEPAPredictor(nn.Module):
    """Narrow 3D-RoPE Transformer predictor reconstructing masked latents."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(self, cfg: ThermalSSLConfig) -> None:
        """Initializes the narrow 3D predictor."""
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.embed_dim, cfg.pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        head_dim = cfg.pred_dim // cfg.pred_heads
        cos, sin = build_3d_rope(cfg.n_t, cfg.grid, cfg.grid, head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(cfg.pred_dim, cfg.pred_heads)
                for _ in range(cfg.pred_depth)
            ]
        )
        self.norm = nn.LayerNorm(cfg.pred_dim)
        self.out_proj = nn.Linear(cfg.pred_dim, cfg.embed_dim)

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_idx: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Predicts masked target token representations `(B, N_tgt, D)`."""
        b, n_ctx, _ = context_tokens.shape
        n_tgt = target_idx.shape[1]
        all_idx = torch.cat([context_idx, target_idx], dim=1)
        d = self.rope_cos.shape[-1]
        idx_exp = all_idx.unsqueeze(-1).expand(-1, -1, d)
        cos = torch.gather(
            self.rope_cos.unsqueeze(0).expand(b, -1, -1), dim=1, index=idx_exp
        ).unsqueeze(1)
        sin = torch.gather(
            self.rope_sin.unsqueeze(0).expand(b, -1, -1), dim=1, index=idx_exp
        ).unsqueeze(1)

        ctx = self.in_proj(context_tokens)
        tgt = self.mask_token.expand(b, n_tgt, -1)
        h = torch.cat([ctx, tgt], dim=1)
        for blk in self.blocks:
            h = blk(h, cos, sin, prefix_tokens=0)
        h = self.norm(h[:, n_ctx:])
        return self.out_proj(h)


def sigreg_loss(
    embeddings: torch.Tensor,
    *,
    n_slices: int = 64,
    n_knots: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    """LeJEPA SIGReg: Epps-Pulley Sketched Isotropic Gaussian Regularizer.

    Projects `(B, D)` embeddings onto `n_slices` random unit directions and
    penalizes squared deviation of the empirical 1D characteristic function
    from the standard normal characteristic function `exp(-t^2 / 2)`.

    Args:
        embeddings: Float tensor `(B, D)`.
        n_slices: Number of random 1D unit projections.
        n_knots: Number of quadrature points in `[-t_max, t_max]`.
        t_max: Integration bound for the Epps-Pulley test.

    Returns:
        Scalar non-negative regularization loss.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        return embeddings.new_zeros(())
    z = embeddings.float()
    d = z.shape[-1]
    proj = torch.randn((d, n_slices), device=z.device, dtype=torch.float32)
    proj = F.normalize(proj, dim=0)
    # 1D projected samples: (B, n_slices).
    u = z @ proj
    t = torch.linspace(
        -t_max, t_max, n_knots, device=z.device, dtype=torch.float32
    )
    # (B, n_slices, n_knots)
    angles = u.unsqueeze(-1) * t
    ecf_real = torch.cos(angles).mean(dim=0)
    ecf_imag = torch.sin(angles).mean(dim=0)
    target_cf = torch.exp(-0.5 * (t**2))
    weight = torch.exp(-0.5 * (t**2))
    diff_sq = (ecf_real - target_cf) ** 2 + ecf_imag**2
    return (diff_sq * weight).mean()


@dataclasses.dataclass
class SSLStepOutput:
    """Loss terms and collapse-health telemetry from one `ThermalJEPA` step."""

    loss: torch.Tensor
    pred_loss: torch.Tensor
    context_loss: torch.Tensor
    sigreg_loss: torch.Tensor
    target_std: float
    eff_rank: float


def effective_rank(embeddings: torch.Tensor) -> float:
    """Computes Shannon effective rank of `(B, D)` embeddings."""
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        return 1.0
    z = embeddings.detach().float()
    z = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(z)
    s = s[s > 1e-7]
    if s.numel() == 0:
        return 1.0
    p = s / s.sum()
    entropy = -(p * torch.log(p)).sum().item()
    return float(math.exp(entropy))


def augment_thermal_tube(
    x: torch.Tensor,
    *,
    flip_prob: float = 0.5,
    shift_px: int = 3,
    gain_jitter: float = 0.15,
    offset_jitter: float = 0.05,
    noise_std: float = 0.02,
) -> torch.Tensor:
    """Applies thermal-native GPU augmentations to `(B, T, 3, H, W)` tubes.

    - Random horizontal flip across the full tube.
    - Random zero-padded spatial translation (`±shift_px`).
    - Mild radiometric gain/offset jitter on channels 0 & 1 (ΔT and stretched
      ΔT), leaving channel 2 (background-subtracted warmth) consistent.
    - Light Gaussian sensor noise on channels 0 & 1 to prevent FPN overfitting.
    """
    b, _, _, h, w = x.shape
    out = x.clone()
    if flip_prob > 0.0:
        flip = torch.rand(b, device=x.device) < flip_prob
        if flip.any():
            out[flip] = torch.flip(out[flip], dims=[-1])
    if shift_px > 0:
        dy = torch.randint(-shift_px, shift_px + 1, (b,), device=x.device)
        dx = torch.randint(-shift_px, shift_px + 1, (b,), device=x.device)
        shifted = torch.zeros_like(out)
        for i in range(b):
            yi = int(dy[i].item())
            xi = int(dx[i].item())
            src_y0 = max(0, -yi)
            src_y1 = min(h, h - yi)
            dst_y0 = max(0, yi)
            dst_y1 = min(h, h + yi)
            src_x0 = max(0, -xi)
            src_x1 = min(w, w - xi)
            dst_x0 = max(0, xi)
            dst_x1 = min(w, w + xi)
            shifted[i, :, :, dst_y0:dst_y1, dst_x0:dst_x1] = out[
                i, :, :, src_y0:src_y1, src_x0:src_x1
            ]
        out = shifted
    if gain_jitter > 0.0 or offset_jitter > 0.0:
        gain = (
            1.0
            + (torch.rand((b, 1, 2, 1, 1), device=x.device) * 2 - 1)
            * gain_jitter
        )
        offset = (
            torch.rand((b, 1, 2, 1, 1), device=x.device) * 2 - 1
        ) * offset_jitter
        out[:, :, :2] = (out[:, :, :2] * gain + offset).clamp_(0.0, 1.0)
    if noise_std > 0.0:
        noise = torch.randn_like(out[:, :, :2]) * noise_std
        out[:, :, :2] = (out[:, :, :2] + noise).clamp_(0.0, 1.0)
    return out


class ThermalJEPA(nn.Module):
    """Thermal-native V-JEPA 2.1 + LeJEPA SIGReg SSL model."""

    def __init__(
        self,
        cfg: ThermalSSLConfig,
        *,
        context_loss_weight: float = 0.25,
        sigreg_weight: float = 0.1,
    ) -> None:
        """Initializes online encoder, EMA target encoder, and predictor."""
        super().__init__()
        self.cfg = cfg
        self.context_loss_weight = context_loss_weight
        self.sigreg_weight = sigreg_weight
        self.context_encoder = ThermalViTEncoder(cfg)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = ThermalJEPAPredictor(cfg)

    @torch.no_grad()
    def update_ema(self, momentum: float) -> None:
        """Updates `target_encoder` parameters with EMA momentum `m`."""
        for p_tgt, p_ctx in zip(
            self.target_encoder.parameters(),
            self.context_encoder.parameters(),
            strict=True,
        ):
            p_tgt.data.mul_(momentum).add_(p_ctx.data, alpha=1.0 - momentum)

    def forward(
        self,
        x: torch.Tensor,
        context_idx: torch.Tensor | None = None,
        target_idx: torch.Tensor | None = None,
        *,
        mask_ratio: float = 0.75,
        n_blocks: int = 4,
    ) -> SSLStepOutput:
        """Runs one dense predictive + SIGReg SSL forward pass.

        Args:
            x: Float tensor `(B, T, 3, H, W)` in `[0, 1]`.
            context_idx: Optional `(B, N_ctx)` visible token indices.
            target_idx: Optional `(B, N_tgt)` masked target token indices.
            mask_ratio: Fraction of tokens masked when indices are sampled.
            n_blocks: Number of 3D spatiotemporal mask blocks.

        Returns:
            `SSLStepOutput` with total loss, components, and collapse metrics.
        """
        if context_idx is None or target_idx is None:
            context_idx, target_idx = vjepa_ssl.sample_tubelet_masks(
                x.shape[0],
                self.cfg.n_t,
                self.cfg.grid,
                mask_ratio=mask_ratio,
                n_blocks=n_blocks,
                device=x.device,
            )

        ctx_tokens = self.context_encoder.forward_tokens(x, indices=context_idx)
        pred_tokens = self.predictor(ctx_tokens, context_idx, target_idx)

        with torch.no_grad():
            full_tgt = self.target_encoder.forward_tokens(x)
            full_tgt = F.layer_norm(full_tgt, (full_tgt.shape[-1],))
            d = full_tgt.shape[-1]
            tgt_tokens = torch.gather(
                full_tgt,
                dim=1,
                index=target_idx.unsqueeze(-1).expand(-1, -1, d),
            )
            ctx_targets = torch.gather(
                full_tgt,
                dim=1,
                index=context_idx.unsqueeze(-1).expand(-1, -1, d),
            )
            tgt_std = float(full_tgt.float().std(dim=(0, 1)).mean().item())

        pred_loss = F.smooth_l1_loss(pred_tokens, tgt_tokens)
        context_loss = (
            F.smooth_l1_loss(ctx_tokens, ctx_targets)
            if self.context_loss_weight > 0.0
            else pred_loss.new_zeros(())
        )

        pooled = ctx_tokens.mean(dim=1)
        sreg = (
            sigreg_loss(pooled)
            if self.sigreg_weight > 0.0
            else pred_loss.new_zeros(())
        )

        loss = (
            pred_loss
            + self.context_loss_weight * context_loss
            + self.sigreg_weight * sreg
        )
        rank = effective_rank(pooled)
        return SSLStepOutput(
            loss=loss,
            pred_loss=pred_loss,
            context_loss=context_loss,
            sigreg_loss=sreg,
            target_std=tgt_std,
            eff_rank=rank,
        )


@torch.no_grad()
def extract_ssl_embeddings(
    encoder: ThermalViTEncoder,
    tubes_u8: np.ndarray,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
) -> np.ndarray:
    """Extracts float32 `(N, D)` embeddings from `uint8` thermal tubes."""
    was_training = encoder.training
    encoder.eval()
    out: list[np.ndarray] = []
    for s in range(0, len(tubes_u8), batch_size):
        xb = (
            torch.from_numpy(np.ascontiguousarray(tubes_u8[s : s + batch_size]))
            .to(device=device, dtype=torch.float32)
            .div_(255.0)
        )
        emb = encoder.encode(xb).detach().cpu().numpy().astype(np.float32)
        out.append(emb)
    if was_training:
        encoder.train()
    return (
        np.concatenate(out, axis=0)
        if out
        else np.zeros((0, encoder.cfg.embed_dim), np.float32)
    )


def evaluate_ssl_knn_ood(
    encoder: ThermalViTEncoder,
    id_ref_u8: np.ndarray,
    id_eval_u8: np.ndarray,
    ood_eval_u8: np.ndarray,
    *,
    k: int = 10,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
) -> float:
    """Computes CosineKNNOOD AUROC for `encoder` on ID vs. OOD thermal tubes."""
    ref_emb = extract_ssl_embeddings(
        encoder, id_ref_u8, device=device, batch_size=batch_size
    )
    id_emb = extract_ssl_embeddings(
        encoder, id_eval_u8, device=device, batch_size=batch_size
    )
    ood_emb = extract_ssl_embeddings(
        encoder, ood_eval_u8, device=device, batch_size=batch_size
    )
    knn = CosineKNNOOD.fit(ref_emb, k=min(k, max(1, len(ref_emb))))
    id_scores = knn.score(id_emb)
    ood_scores = knn.score(ood_emb)
    scores = np.concatenate([id_scores, ood_scores])
    labels = np.concatenate(
        [
            np.zeros(len(id_scores), dtype=np.int32),
            np.ones(len(ood_scores), dtype=np.int32),
        ]
    )
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    pos_rank_sum = float(ranks[labels == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
