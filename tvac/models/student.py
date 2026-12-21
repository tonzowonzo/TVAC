"""Compact native-48px 2.5D thermal video student for edge/server distillation.

Designed specifically for 48x48 thermal track tubes containing small animals
(6-13 px across) paired with 71-feature track physics:

* **Stride-8 spatial backbone (48 -> 24 -> 12 -> 6):** avoids stock ImageNet
  stride-32 downsampling (which crushes 48x48 inputs to 1x1) and eliminates
  224x224 upsampling overhead (~100x fewer FLOPs than V-JEPA ViT-B).
* **Temporal Shift Module (TSM) + depthwise 1D temporal convs:** captures
  frame-to-frame gait and motion across 16 or 32 frames using only standard
  Conv2d/Conv1d/Slice ops for clean ONNX/TFLite/INT8 export.
* **Learned spatial attention pooling over the 6x6 grid:** focuses on tiny
  centred animals instead of diluting them with average pooling over clutter.
* **Dual physics fusion (FiLM + physics token):** uses the same signed-log
  robust standardisation and missing-value mask as `TokenHead`, modulating
  per-frame visual features via FiLM and joining the temporal Transformer
  head as an explicit physics token.
"""

import dataclasses
import math
from typing import Any

import timm
import torch
import torch.nn.functional as F
from torch import nn

PHYSICS_DROPOUT = 0.2
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclasses.dataclass(frozen=True)
class PretrainedSpec:
    """Truncated pretrained 2D `timm` backbone preset for 2.5D distillation."""

    backbone: str
    out_index: int
    head_dim: int
    head_layers: int
    head_heads: int
    input_size: int


PRETRAINED_PRESETS: dict[str, PretrainedSpec] = {
    # ~2.1M params (stage 2 = stride 16, 4x4 grid at 64px; LayerNorm, Pi-ready).
    "convnext-atto": PretrainedSpec(
        backbone="convnext_atto",
        out_index=2,
        head_dim=192,
        head_layers=1,
        head_heads=4,
        input_size=64,
    ),
    # ~9.15M params (fast CPU/GPU server student).
    "convnext-nano": PretrainedSpec(
        backbone="convnext_nano",
        out_index=2,
        head_dim=256,
        head_layers=2,
        head_heads=4,
        input_size=64,
    ),
    # ~16.0M params (stage 2 = stride 16; EffNetV2-B3 / ConvNeXt-Tiny tier).
    "convnext-tiny": PretrainedSpec(
        backbone="convnext_tiny",
        out_index=2,
        head_dim=384,
        head_layers=2,
        head_heads=6,
        input_size=64,
    ),
    # ~3.4M params (layer3 = stride 16).
    "resnet18d": PretrainedSpec(
        backbone="resnet18d",
        out_index=3,
        head_dim=192,
        head_layers=1,
        head_heads=4,
        input_size=64,
    ),
}


@dataclasses.dataclass(frozen=True)
class StudentSpec:
    """Architecture hyperparameters for a `ThermalStudent` preset."""

    channels: tuple[int, int, int]
    depths: tuple[int, int, int]
    head_dim: int
    head_layers: int
    head_heads: int


PRESETS: dict[str, StudentSpec] = {
    # ~1.5M params: targets Raspberry Pi 4/5 CPU (<50 ms/track at 16 frames).
    "nano": StudentSpec(
        channels=(48, 96, 160),
        depths=(2, 2, 2),
        head_dim=160,
        head_layers=1,
        head_heads=4,
    ),
    # ~8M params: targets fast CPU/GPU server deployment at 16-32 frames.
    "small": StudentSpec(
        channels=(96, 192, 320),
        depths=(2, 3, 3),
        head_dim=256,
        head_layers=2,
        head_heads=4,
    ),
}


def temporal_shift(x: torch.Tensor, t: int, fold_div: int = 8) -> torch.Tensor:
    """Zero-FLOP Temporal Shift Module on `(B*T, C, H, W)` feature maps."""
    bt, c, h, w = x.shape
    b = bt // t
    fold = max(1, c // fold_div)
    v = x.view(b, t, c, h, w)
    out = torch.zeros_like(v)
    if t > 1:
        out[:, :-1, :fold] = v[:, 1:, :fold]
        out[:, 1:, fold : 2 * fold] = v[:, :-1, fold : 2 * fold]
    out[:, :, 2 * fold :] = v[:, :, 2 * fold :]
    return out.reshape(bt, c, h, w)


class _TSMResBlock(nn.Module):
    """Depthwise-separable 3x3 spatial + 1D temporal residual block."""

    def __init__(self, channels: int, expand: int = 2) -> None:
        super().__init__()
        mid = channels * expand
        self.dw_spatial = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.bn1 = nn.GroupNorm(8, channels)
        self.pw1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.bn2 = nn.GroupNorm(8, mid)
        self.pw2 = nn.Conv2d(mid, channels, kernel_size=1, bias=False)
        self.bn3 = nn.GroupNorm(8, channels)
        self.dw_temporal = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False,
        )

    def forward(self, x: torch.Tensor, t: int) -> torch.Tensor:
        """Applies TSM, spatial depthwise-separable conv, and temporal conv."""
        h = temporal_shift(x, t)
        h = F.gelu(self.bn1(self.dw_spatial(h)))
        h = F.gelu(self.bn2(self.pw1(h)))
        h = self.bn3(self.pw2(h))
        # Lightweight temporal mixing across frame-pooled channel residuals.
        bt, c, height, width = h.shape
        b = bt // t
        pooled = h.mean(dim=(2, 3)).view(b, t, c).transpose(1, 2)
        t_gate = self.dw_temporal(pooled).transpose(1, 2).reshape(bt, c, 1, 1)
        return x + h + t_gate


class CosineClassifier(nn.Module):
    """L2-normalized hyperspherical prototype head (v9 Pillar 3).

    Bounds logit magnitudes by projecting embeddings and class prototypes onto
    the unit sphere with a learnable positive temperature scale, preventing
    unbounded feature norms from producing overconfident wrong OOD guesses.
    """

    def __init__(
        self,
        in_features: int,
        n_classes: int,
        init_scale: float = 16.0,
        min_scale: float = 4.0,
        max_scale: float = 64.0,
    ) -> None:
        """Initializes the cosine prototype classifier.

        Args:
            in_features: Input embedding dimension `D`.
            n_classes: Number of target species classes `C`.
            init_scale: Initial logit temperature scale (default `16.0`).
            min_scale: Lower clamp for the learned scale (default `4.0`).
            max_scale: Upper clamp for the learned scale (default `64.0`).
        """
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.log_scale = nn.Parameter(
            torch.tensor(float(math.log(max(init_scale, min_scale))))
        )
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes scaled cosine similarities `(B, C)` in fp32."""
        # Disable autocast so F.normalize + F.linear stay strictly in fp32.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_norm = F.normalize(x.float(), p=2, dim=-1, eps=1e-6)
            w_norm = F.normalize(self.weight.float(), p=2, dim=-1, eps=1e-6)
            scale = (
                self.log_scale.float()
                .exp()
                .clamp(self.min_scale, self.max_scale)
            )
            return F.linear(x_norm, w_norm) * scale


class _PhysicsEncoder(nn.Module):
    """Signed-log robust-standardised physics encoder with FiLM + token."""

    def __init__(
        self,
        n_physics: int,
        dim: int,
        physics_dropout: float = PHYSICS_DROPOUT,
        physics_noise: float = 0.0,
        physics_feature_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_physics = n_physics
        self.physics_dropout = physics_dropout
        self.physics_noise = physics_noise
        self.physics_feature_dropout = physics_feature_dropout
        self.phys_center: torch.Tensor
        self.phys_scale: torch.Tensor
        self.register_buffer("phys_center", torch.zeros(n_physics))
        self.register_buffer("phys_scale", torch.ones(n_physics))
        self.mlp = nn.Sequential(
            nn.Linear(2 * n_physics, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.film = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.phys_type = nn.Parameter(torch.zeros(1, 1, dim))
        self.phys_missing = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    @staticmethod
    def _signed_log(x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.log1p(torch.abs(x))

    def set_norm(self, features: torch.Tensor) -> None:
        """Sets robust median/IQR standardisation statistics from train data."""
        x = self._signed_log(features.float())
        x = torch.where(torch.isfinite(x), x, torch.nan)
        q = torch.nanquantile(
            x, torch.tensor([0.25, 0.5, 0.75], device=x.device), dim=0
        )
        iqr = (q[2] - q[0]) / 1.349
        mean = torch.nanmean(x, 0)
        std = torch.sqrt(torch.nanmean((x - mean) ** 2, 0))
        scale = torch.where(iqr > 1e-6, iqr, std)
        scale = torch.where(torch.nan_to_num(scale) > 1e-6, scale, 1.0)
        self.phys_center.copy_(torch.nan_to_num(q[1], nan=0.0))
        self.phys_scale.copy_(torch.nan_to_num(scale, nan=1.0))

    def forward(
        self, physics: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(token (B,1,D), gamma (B,1,D), beta (B,1,D))`."""
        n = len(physics)
        x = self._signed_log(physics.float().to(self.phys_center.device))
        known = torch.isfinite(x)
        z = ((x - self.phys_center) / self.phys_scale).clamp(-5, 5)
        if self.training:
            if self.physics_noise > 0.0:
                z = (z + torch.randn_like(z) * self.physics_noise).clamp(-5, 5)
            if self.physics_feature_dropout > 0.0:
                known = known & (
                    torch.rand_like(z) >= self.physics_feature_dropout
                )
        z = torch.where(known, z, torch.zeros_like(z))
        emb = self.mlp(torch.cat([z, known.float()], dim=1))
        tok = emb[:, None, :] + self.phys_type
        none = ~known.any(1)[:, None, None]
        if self.training and self.physics_dropout > 0:
            none = none | (
                torch.rand(n, 1, 1, device=tok.device) < self.physics_dropout
            )
        missing = self.phys_missing.expand(n, -1, -1)
        tok = torch.where(none, missing, tok)
        gb = self.film(tok[:, 0, :]).chunk(2, dim=-1)
        zero = torch.zeros_like(gb[0])
        mask = none[:, 0, :]
        gamma = torch.where(mask, zero, gb[0])[:, None, :]
        beta = torch.where(mask, zero, gb[1])[:, None, :]
        return tok, gamma, beta


class ThermalStudent(nn.Module):
    """Native-48px 2.5D thermal video classifier with physics fusion."""

    def __init__(
        self,
        n_classes: int,
        size: str = "nano",
        n_physics: int = 0,
        max_frames: int = 32,
        physics_dropout: float = PHYSICS_DROPOUT,
        cosine_head: bool = False,
        physics_noise: float = 0.0,
        physics_feature_dropout: float = 0.0,
    ) -> None:
        """Initialises the student model.

        Args:
            n_classes: Number of output species classes (17 for TVAC).
            size: Preset name (`"nano"` for Pi/edge, `"small"` for server).
            n_physics: Physics feature count (`0` disables physics fusion).
            max_frames: Maximum input frame count for temporal positional bias.
            physics_dropout: Probability of dropping physics token during train.
            cosine_head: Use L2-normalized `CosineClassifier` prototype head.
            physics_noise: Standardized physics Gaussian noise std during train.
            physics_feature_dropout: Per-feature physics dropout during train.
        """
        super().__init__()
        if size not in PRESETS:
            raise ValueError(
                f"unknown student size {size!r}; choose from {sorted(PRESETS)}"
            )
        spec = PRESETS[size]
        self.size = size
        self.n_classes = n_classes
        self.n_physics = n_physics
        self.max_frames = max_frames
        c0, c1, c2 = spec.channels
        d = spec.head_dim

        # Stride-2 stem: 48x48 -> 24x24 (keeps 6-13 px animals crisp).
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.GELU(),
        )
        self.stage1 = nn.ModuleList(
            [_TSMResBlock(c0) for _ in range(spec.depths[0])]
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, c1),
            nn.GELU(),
        )
        self.stage2 = nn.ModuleList(
            [_TSMResBlock(c1) for _ in range(spec.depths[1])]
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, c2),
            nn.GELU(),
        )
        self.stage3 = nn.ModuleList(
            [_TSMResBlock(c2) for _ in range(spec.depths[2])]
        )

        # Learned spatial attention over the 6x6 grid (preserves tiny targets).
        self.spatial_attn = nn.Conv2d(c2, 1, kernel_size=1)
        self.proj = nn.Sequential(nn.LayerNorm(c2), nn.Linear(c2, d))
        self.t_pos = nn.Parameter(torch.zeros(1, max_frames, d))
        self.physics_enc = (
            _PhysicsEncoder(
                n_physics,
                d,
                physics_dropout,
                physics_noise=physics_noise,
                physics_feature_dropout=physics_feature_dropout,
            )
            if n_physics > 0
            else None
        )
        self.temporal_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d,
                spec.head_heads,
                2 * d,
                dropout=0.1,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=spec.head_layers,
            enable_nested_tensor=False,
        )
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(
            d, spec.head_heads, batch_first=True, dropout=0.1
        )
        head_layer: nn.Module = (
            CosineClassifier(d, n_classes)
            if cosine_head
            else nn.Linear(d, n_classes)
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(d), nn.Dropout(0.1), head_layer
        )

    def set_physics_norm(self, features: torch.Tensor) -> None:
        """Sets robust physics standardisation statistics from training data."""
        if self.physics_enc is not None:
            self.physics_enc.set_norm(features)

    def forward_features(
        self,
        crops: torch.Tensor,
        physics: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(logits (B, C), pooled_embedding (B, D))`."""
        if bool(self.n_physics) != (physics is not None):
            raise ValueError(
                "physics features must be passed exactly when n_physics > 0 "
                f"(n_physics={self.n_physics})"
            )
        x = crops
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        if x.ndim == 4:
            x = x.unsqueeze(2).expand(-1, -1, 3, -1, -1)
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        x = self.stem(x)
        for blk in self.stage1:
            x = blk(x, t)
        x = self.down1(x)
        for blk in self.stage2:
            x = blk(x, t)
        x = self.down2(x)
        for blk in self.stage3:
            x = blk(x, t)

        # Spatial attention pooling over the 6x6 grid.
        weights = self.spatial_attn(x).flatten(2).softmax(dim=-1)
        pooled = (x.flatten(2) * weights).sum(dim=-1).view(b, t, -1)
        tok = self.proj(pooled)
        pos = self.t_pos[:, :t, :]
        if t > self.max_frames:
            pos = F.interpolate(
                self.t_pos.transpose(1, 2), size=t, mode="linear"
            ).transpose(1, 2)
        tok = tok + pos

        if self.physics_enc is not None and physics is not None:
            p_tok, gamma, beta = self.physics_enc(physics)
            tok = tok * (1.0 + gamma) + beta
            tok = torch.cat([tok, p_tok], dim=1)

        seq = self.temporal_enc(tok)
        q = self.query.expand(b, -1, -1)
        emb = self.attn(q, seq, seq, need_weights=False)[0][:, 0]
        return self.classifier(emb), emb

    def forward(
        self,
        crops: torch.Tensor,
        physics: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Maps `(B, T, 3, 48, 48)` crops (+ optional physics) to logits."""
        logits, _ = self.forward_features(crops, physics)
        return logits


class PretrainedThermalStudent(nn.Module):
    """Truncated pretrained `timm` 2D encoder + 2.5D temporal & physics head.

    Truncates the backbone at stride 16 (before final stride-32 crushing) so
    small 6-13 px thermal animals retain spatial structure, then applies
    learned spatial attention pooling, depthwise 1D temporal mixing, and
    dual physics fusion (FiLM + Transformer physics token).
    """

    def __init__(
        self,
        n_classes: int,
        arch: str = "convnext-atto",
        n_physics: int = 0,
        max_frames: int = 16,
        pretrained: bool = True,
        physics_dropout: float = PHYSICS_DROPOUT,
        cosine_head: bool = False,
        physics_noise: float = 0.0,
        physics_feature_dropout: float = 0.0,
    ) -> None:
        """Initialises the pretrained 2.5D thermal student.

        Args:
            n_classes: Number of output species classes.
            arch: Key in `PRETRAINED_PRESETS`.
            n_physics: Physics feature count (`0` disables physics fusion).
            max_frames: Maximum input frame count for temporal positional bias.
            pretrained: Load ImageNet pretrained weights for the 2D backbone.
            physics_dropout: Probability of dropping physics token during train.
            cosine_head: Use L2-normalized `CosineClassifier` prototype head.
            physics_noise: Standardized physics Gaussian noise std during train.
            physics_feature_dropout: Per-feature physics dropout during train.
        """
        super().__init__()
        if arch not in PRETRAINED_PRESETS:
            raise ValueError(
                f"unknown pretrained arch {arch!r}; "
                f"choose from {sorted(PRETRAINED_PRESETS)}"
            )
        spec = PRETRAINED_PRESETS[arch]
        self.arch = arch
        self.n_classes = n_classes
        self.n_physics = n_physics
        self.max_frames = max_frames
        self.input_size = spec.input_size

        self.backbone = timm.create_model(
            spec.backbone,
            pretrained=pretrained,
            features_only=True,
            out_indices=(spec.out_index,),
        )
        feat_info: Any = self.backbone.feature_info
        c_out = int(feat_info.channels()[0])
        d = spec.head_dim
        self.spatial_attn = nn.Conv2d(c_out, 1, kernel_size=1)
        self.proj = nn.Sequential(nn.LayerNorm(c_out), nn.Linear(c_out, d))
        self.t_pos = nn.Parameter(torch.zeros(1, max_frames, d))
        self.dw_temporal = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
        self.physics_enc = (
            _PhysicsEncoder(
                n_physics,
                d,
                physics_dropout,
                physics_noise=physics_noise,
                physics_feature_dropout=physics_feature_dropout,
            )
            if n_physics > 0
            else None
        )
        self.temporal_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d,
                spec.head_heads,
                2 * d,
                dropout=0.1,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=spec.head_layers,
            enable_nested_tensor=False,
        )
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(
            d, spec.head_heads, batch_first=True, dropout=0.1
        )
        head_layer: nn.Module = (
            CosineClassifier(d, n_classes)
            if cosine_head
            else nn.Linear(d, n_classes)
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(d), nn.Dropout(0.1), head_layer
        )
        self.mean: torch.Tensor
        self.std: torch.Tensor
        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        )
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def set_physics_norm(self, features: torch.Tensor) -> None:
        """Sets robust physics standardisation statistics from training data."""
        if self.physics_enc is not None:
            self.physics_enc.set_norm(features)

    def forward_features(
        self,
        crops: torch.Tensor,
        physics: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(logits (B, C), pooled_embedding (B, D))`."""
        if bool(self.n_physics) != (physics is not None):
            raise ValueError(
                "physics features must be passed exactly when n_physics > 0 "
                f"(n_physics={self.n_physics})"
            )
        x = crops.float().div_(255.0) if crops.dtype == torch.uint8 else crops
        if x.ndim == 4:
            x = x.unsqueeze(2).expand(-1, -1, 3, -1, -1)
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        if h != self.input_size or w != self.input_size:
            x = F.interpolate(
                x,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )
        x = (x - self.mean) / self.std
        feat = self.backbone(x)[0]
        w_sp = self.spatial_attn(feat).flatten(2).softmax(dim=-1)
        pooled = (feat.flatten(2) * w_sp).sum(dim=-1).view(b, t, -1)
        pos = self.t_pos[:, :t, :]
        if t > self.max_frames:
            pos = F.interpolate(
                self.t_pos.transpose(1, 2), size=t, mode="linear"
            ).transpose(1, 2)
        tok = self.proj(pooled) + pos
        tok = tok + self.dw_temporal(tok.transpose(1, 2)).transpose(1, 2)
        if self.physics_enc is not None and physics is not None:
            p_tok, gamma, beta = self.physics_enc(physics)
            tok = tok * (1.0 + gamma) + beta
            tok = torch.cat([tok, p_tok], dim=1)
        seq = self.temporal_enc(tok)
        q = self.query.expand(b, -1, -1)
        emb = self.attn(q, seq, seq, need_weights=False)[0][:, 0]
        return self.classifier(emb), emb

    def forward(
        self,
        crops: torch.Tensor,
        physics: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Maps `(B, T, 3, H, W)` crops (+ optional physics) to logits."""
        logits, _ = self.forward_features(crops, physics)
        return logits


ALL_ARCHS: tuple[str, ...] = tuple(sorted((*PRESETS, *PRETRAINED_PRESETS)))


def build_student(
    arch: str,
    n_classes: int,
    n_physics: int = 0,
    max_frames: int = 16,
    *,
    pretrained: bool = True,
    cosine_head: bool = False,
    physics_noise: float = 0.0,
    physics_feature_dropout: float = 0.0,
) -> ThermalStudent | PretrainedThermalStudent:
    """Builds a from-scratch TSM or pretrained 2.5D thermal student."""
    if arch in PRESETS:
        return ThermalStudent(
            n_classes,
            size=arch,
            n_physics=n_physics,
            max_frames=max_frames,
            cosine_head=cosine_head,
            physics_noise=physics_noise,
            physics_feature_dropout=physics_feature_dropout,
        )
    if arch in PRETRAINED_PRESETS:
        return PretrainedThermalStudent(
            n_classes,
            arch=arch,
            n_physics=n_physics,
            max_frames=max_frames,
            pretrained=pretrained,
            cosine_head=cosine_head,
            physics_noise=physics_noise,
            physics_feature_dropout=physics_feature_dropout,
        )
    raise ValueError(
        f"unknown student arch {arch!r}; choose from {list(ALL_ARCHS)}"
    )
