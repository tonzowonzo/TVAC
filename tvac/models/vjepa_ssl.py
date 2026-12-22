"""Continued V-JEPA 2.1 masked latent prediction on thermal track tubes.

Adapts Meta's pretrained V-JEPA 2.1 video ViT to LWIR thermal tubes via
3D multi-block tubelet masking: an online context encoder sees only visible
tokens, a narrow Transformer predictor reconstructs the masked tokens' latent
representations, and a frozen EMA target encoder provides LayerNorm'd targets
from the full unmasked clip.
"""

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from tvac.models import augment
from tvac.models import train


def pretraining_rows(tracks: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """Checks that no tube to pretrain on comes from the official test split.

    Args:
        tracks: Track table with the `official` split column.
        rows: Track-table rows of the tubes.

    Returns:
        `rows`, unchanged.

    Raises:
        ValueError: If any row is an official-test track.
    """
    test = tracks["official"].to_numpy()[rows] == "test"
    if test.any():
        raise ValueError(
            f"{int(test.sum())} tubes are official-test tracks; pretrain on "
            "a run prepared with --pool official-train"
        )
    return rows


def centre(frames: np.ndarray) -> np.ndarray:
    """The centre `augment.CROP` px of (..., side, side) frames."""
    lo = (frames.shape[-1] - augment.CROP) // 2
    return frames[..., lo : lo + augment.CROP, lo : lo + augment.CROP]


class TubeClips(train.MemmapByPath, torch.utils.data.Dataset):
    """Training clips of v3 tubes: `N_FRAMES` frames of the centre window."""

    def __init__(
        self, tubes: np.ndarray, lengths: np.ndarray, index: np.ndarray
    ) -> None:
        """Initialises the dataset.

        Args:
            tubes: uint8 (n, frames, 3, side, side), may be a memmap.
            lengths: Real frames per tube.
            index: Rows of `tubes` in this dataset.

        Raises:
            ValueError: If `tubes` are not three-channel, are narrower than
                the centre window, or an indexed tube is empty.
        """
        if tubes.ndim != 5 or tubes.shape[2] != 3:
            raise ValueError(f"tubes have shape {tubes.shape}, not v3 tubes")
        if tubes.shape[-1] < augment.CROP:
            raise ValueError(f"tubes are narrower than {augment.CROP} px")
        if (lengths[index] < 1).any():
            raise ValueError("empty tubes in index; filter lengths > 0")
        self.tubes, self.lengths, self.index = tubes, lengths, index
        self.rng: np.random.Generator | None = None

    def __len__(self) -> int:
        """Returns the number of tubes."""
        return len(self.index)

    def __getitem__(self, k: int) -> torch.Tensor:
        """uint8 (N_FRAMES, 3, CROP, CROP)."""
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed())
        i = self.index[k]
        n = int(self.lengths[i])
        pos = augment.train_frames(n, self.rng)
        clip = centre(np.asarray(self.tubes[i, :n])[pos])
        return torch.from_numpy(np.ascontiguousarray(clip))


def wsd(
    step: int,
    total: int,
    warmup: int,
    start_factor: float = 0.25,
    decay_frac: float = 0.1,
) -> float:
    """Warmup-stable-decay learning-rate factor."""
    if step < warmup:
        return start_factor + (1 - start_factor) * step / warmup
    decay = round(decay_frac * total)
    start = total - decay
    if decay == 0 or step < start:
        return 1.0
    return 1 - math.sqrt(min(1.0, (step - start) / decay))


def ema_decay(
    step: int,
    total: int,
    start: float = 0.996,
    end: float = 0.9995,
) -> float:
    """Cosine EMA momentum from `start` to `end` over `total` steps."""
    if total <= 1:
        return end
    progress = min(max(step / (total - 1), 0.0), 1.0)
    return end - 0.5 * (end - start) * (1.0 + math.cos(math.pi * progress))


def sample_tubelet_masks(
    batch: int,
    n_tubelets: int,
    grid: int,
    *,
    mask_ratio: float = 0.75,
    n_blocks: int = 4,
    future_prob: float = 0.0,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draws 3D multi-block context and target token indices for a batch.

    Every clip in the batch gets the exact same number of context (`n_ctx`)
    and target (`n_tgt`) tokens so both index tensors stack cleanly without
    padding.

    Args:
        batch: Number of clips.
        n_tubelets: Temporal token count (`T // 2`).
        grid: Spatial grid side (`res // 16`).
        mask_ratio: Fraction of tokens masked as prediction targets in (0, 1).
        n_blocks: Number of 3D spatiotemporal blocks sampled per clip.
        future_prob: Probability of causal future-frame masking per clip.
        generator: Optional CPU random generator for reproducibility.
        device: Target torch device for returned index tensors.

    Returns:
        `(context_idx, target_idx)`, each sorted int64 `(batch, k)`.

    Raises:
        ValueError: If `mask_ratio` is not in (0, 1).
    """
    if not 0.0 < mask_ratio < 1.0:
        raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}")
    n_total = n_tubelets * grid * grid
    n_tgt = max(1, min(n_total - 1, round(mask_ratio * n_total)))
    n_ctx = n_total - n_tgt

    ctx_list: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []
    for _ in range(batch):
        if (
            future_prob > 0.0
            and float(torch.rand((1,), generator=generator).item())
            < future_prob
        ):
            # Causal future-frame prediction: visible prefix -> masked suffix.
            ctx_list.append(torch.arange(0, n_ctx, dtype=torch.long))
            tgt_list.append(torch.arange(n_ctx, n_total, dtype=torch.long))
            continue
        mask = torch.zeros((n_tubelets, grid, grid), dtype=torch.bool)
        for _ in range(n_blocks):
            t_len = max(
                1,
                int(
                    torch.randint(
                        max(1, n_tubelets // 2),
                        n_tubelets + 1,
                        (1,),
                        generator=generator,
                    ).item()
                ),
            )
            h_len = max(
                1,
                int(
                    torch.randint(
                        max(1, grid // 4),
                        max(2, grid // 2 + 1),
                        (1,),
                        generator=generator,
                    ).item()
                ),
            )
            w_len = max(
                1,
                int(
                    torch.randint(
                        max(1, grid // 4),
                        max(2, grid // 2 + 1),
                        (1,),
                        generator=generator,
                    ).item()
                ),
            )
            t0 = int(
                torch.randint(
                    0, n_tubelets - t_len + 1, (1,), generator=generator
                ).item()
            )
            h0 = int(
                torch.randint(
                    0, grid - h_len + 1, (1,), generator=generator
                ).item()
            )
            w0 = int(
                torch.randint(
                    0, grid - w_len + 1, (1,), generator=generator
                ).item()
            )
            mask[t0 : t0 + t_len, h0 : h0 + h_len, w0 : w0 + w_len] = True

        flat = mask.reshape(-1)
        # Reconcile exact target count by flipping random excess/deficit tokens.
        masked_pos = flat.nonzero(as_tuple=False).squeeze(1)
        unmasked_pos = (~flat).nonzero(as_tuple=False).squeeze(1)
        if len(masked_pos) > n_tgt:
            perm = torch.randperm(len(masked_pos), generator=generator)
            drop = masked_pos[perm[: len(masked_pos) - n_tgt]]
            flat[drop] = False
        elif len(masked_pos) < n_tgt:
            perm = torch.randperm(len(unmasked_pos), generator=generator)
            add = unmasked_pos[perm[: n_tgt - len(masked_pos)]]
            flat[add] = True

        tgt = flat.nonzero(as_tuple=False).squeeze(1)
        ctx = (~flat).nonzero(as_tuple=False).squeeze(1)
        assert len(tgt) == n_tgt and len(ctx) == n_ctx
        ctx_list.append(ctx)
        tgt_list.append(tgt)

    dev = torch.device(device)
    return torch.stack(ctx_list).to(dev), torch.stack(tgt_list).to(dev)


class MaskedLatentPredictor(nn.Module):
    """Narrow Transformer predictor for V-JEPA masked latent prediction.

    Projects visible context tokens to `pred_dim`, adds factorized 3D
    `(tubelet, row, col)` positional embeddings to both context tokens and
    learned `[MASK]` target queries, runs `depth` Pre-LN Transformer blocks,
    and projects the predicted target tokens back to `embed_dim`.
    """

    def __init__(
        self,
        embed_dim: int,
        n_tubelets: int,
        grid: int,
        pred_dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
    ) -> None:
        """Initialises the predictor.

        Args:
            embed_dim: Encoder output token width (768 ViT-B, 1024 ViT-L).
            n_tubelets: Temporal tubelet count (`T // 2`).
            grid: Spatial patch grid side (`res // 16`).
            pred_dim: Internal predictor Transformer width.
            depth: Number of Transformer encoder layers.
            num_heads: Attention heads per layer.
        """
        super().__init__()
        self.n_tubelets = n_tubelets
        self.grid = grid
        self.in_proj = nn.Linear(embed_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pos_t = nn.Parameter(torch.zeros(1, n_tubelets, pred_dim))
        self.pos_h = nn.Parameter(torch.zeros(1, grid, pred_dim))
        self.pos_w = nn.Parameter(torch.zeros(1, grid, pred_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=pred_dim,
            nhead=num_heads,
            dim_feedforward=pred_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, embed_dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_t, std=0.02)
        nn.init.trunc_normal_(self.pos_h, std=0.02)
        nn.init.trunc_normal_(self.pos_w, std=0.02)

    def _pos_for(self, idx: torch.Tensor) -> torch.Tensor:
        g2 = self.grid * self.grid
        t = idx // g2
        rem = idx % g2
        h = rem // self.grid
        w = rem % self.grid
        return self.pos_t[0, t] + self.pos_h[0, h] + self.pos_w[0, w]

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_idx: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Predicts target token representations `(B, N_tgt, embed_dim)`."""
        b, n_ctx, _ = context_tokens.shape
        n_tgt = target_idx.shape[1]
        ctx = self.in_proj(context_tokens) + self._pos_for(context_idx)
        tgt = self.mask_token.expand(b, n_tgt, -1) + self._pos_for(target_idx)
        seq = self.blocks(torch.cat([ctx, tgt], dim=1))
        return self.out_proj(self.norm(seq[:, n_ctx:]))


def foreground_token_weights(
    clips_btchw_u8: torch.Tensor,
    n_tubelets: int,
    grid: int,
    *,
    min_weight: float = 0.2,
) -> torch.Tensor:
    """Computes per-token foreground+motion weights `(B, n_tubelets*grid*grid)`.

    Uses channel 1 (background-subtracted thermal) and channel 2 (temporal
    frame delta) so masked prediction focuses on moving animal silhouettes
    rather than empty background sensor noise. Mean weight per clip is 1.0.
    """
    x = clips_btchw_u8.float()  # (B, T, 3, H, W)
    if x.shape[2] >= 3:
        energy = (x[:, :, 1] - 128.0).abs() + (x[:, :, 2] - 128.0).abs()
    else:
        energy = x[:, :, 0]
    pooled = F.adaptive_avg_pool3d(
        energy.unsqueeze(1), (n_tubelets, grid, grid)
    ).flatten(1)
    hi = pooled.amax(dim=1, keepdim=True).clamp(min=1.0)
    w = min_weight + (1.0 - min_weight) * (pooled / hi)
    return w / w.mean(dim=1, keepdim=True).clamp(min=1e-6)


def ssl_loss(
    encoder: nn.Module,
    target_encoder: nn.Module,
    predictor: MaskedLatentPredictor,
    clips_bcthw: torch.Tensor,
    context_idx: torch.Tensor,
    target_idx: torch.Tensor,
    *,
    target_clips_bcthw: torch.Tensor | None = None,
    token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes V-JEPA smooth-L1 masked latent prediction loss.

    Args:
        encoder: Online V-JEPA encoder (receives gradients).
        target_encoder: Frozen EMA target encoder (no gradients).
        predictor: `MaskedLatentPredictor` reconstructing masked tokens.
        clips_bcthw: Normalised context video batch `(B, 3, T, H, W)`.
        context_idx: Visible token indices `(B, N_ctx)`.
        target_idx: Masked target token indices `(B, N_tgt)`.
        target_clips_bcthw: Optional clean target video batch `(B, 3, T, H, W)`
            sharing geometry with `clips_bcthw`.
        token_weights: Optional per-token loss weights `(B, N_total)`.

    Returns:
        `(loss, target_std)` where `target_std` is the mean per-dimension
        standard deviation of EMA target tokens (collapse monitor).
    """
    ctx_tokens = encoder(clips_bcthw, masks=context_idx)
    pred = predictor(ctx_tokens, context_idx, target_idx)
    tgt_in = clips_bcthw if target_clips_bcthw is None else target_clips_bcthw
    with torch.no_grad():
        full_tgt = target_encoder(tgt_in).float()
        full_tgt = F.layer_norm(full_tgt, (full_tgt.shape[-1],))
        b, _, d = full_tgt.shape
        gather_idx = target_idx.unsqueeze(-1).expand(b, -1, d)
        targets = torch.gather(full_tgt, 1, gather_idx)
        target_std = full_tgt.reshape(-1, d).std(dim=0).mean()
    if token_weights is None:
        loss = F.smooth_l1_loss(pred.float(), targets, beta=1.0)
    else:
        per_tok = F.smooth_l1_loss(
            pred.float(), targets, beta=1.0, reduction="none"
        ).mean(dim=-1)
        w_tgt = torch.gather(token_weights.to(per_tok.device), 1, target_idx)
        loss = (per_tok * w_tgt).sum() / w_tgt.sum().clamp(min=1e-6)
    return loss, target_std


def sample_multiview_pair(
    clips_btchw_u8: torch.Tensor,
    *,
    shift_px: int = 8,
    flip_prob: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Splits a 32-frame tube `(B, 32, C, H, W)` into two 16-frame views.

    View 1 samples the first half (`0:16`) and View 2 samples the second half
    (`16:32`), each with independent random horizontal flip, spatial shift,
    random zoom crop (0.80x–1.15x), and mild radiometric jitter so the only
    shared invariant is the animal's species, silhouette, and gait.
    """
    b, t, c, h, w = clips_btchw_u8.shape
    half = max(2, t // 2)
    v1_raw = clips_btchw_u8[:, :half].float().div_(255.0)
    v2_raw = clips_btchw_u8[:, t - half :].float().div_(255.0)

    def _aug(x: torch.Tensor, jitter: float) -> torch.Tensor:
        dev = x.device
        # Independent random horizontal flip per clip
        flips = torch.rand(b, device=dev) < flip_prob
        if flips.any():
            x = x.clone()
            x[flips] = x[flips].flip(-1)
        # Random shift + mild zoom via affine_grid (fast GPU op)
        scale = 1.0 + (torch.rand(b, device=dev) * 0.30 - 0.15)  # [0.85, 1.15]
        tx = (torch.rand(b, device=dev) * 2.0 - 1.0) * (shift_px * 2.0 / w)
        ty = (torch.rand(b, device=dev) * 2.0 - 1.0) * (shift_px * 2.0 / h)
        theta = torch.zeros((b, 2, 3), device=dev, dtype=x.dtype)
        theta[:, 0, 0] = scale
        theta[:, 1, 1] = scale
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, [b, c, h, w], align_corners=False)
        x_flat = x.reshape(b, half * c, h, w)
        x_aug = F.grid_sample(
            x_flat,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).reshape(b, half, c, h, w)
        # Radiometric jitter on channel 0 (thermal intensity)
        if jitter > 0.0:
            gain = (
                1.0
                + (torch.rand((b, 1, 1, 1), device=dev) * 2.0 - 1.0) * jitter
            )
            bias = (torch.rand((b, 1, 1, 1), device=dev) * 2.0 - 1.0) * (
                jitter * 0.5
            )
            x_aug = x_aug.clone()
            x_aug[:, :, 0] = (x_aug[:, :, 0] * gain + bias).clamp(0.0, 1.0)
        return (x_aug * 255.0).round().clamp_(0, 255).byte()

    return _aug(v1_raw, jitter=0.18), _aug(v2_raw, jitter=0.08)


class ClipPredictor(nn.Module):
    """Lightweight BYOL-style MLP predicting EMA clip embedding across time."""

    def __init__(self, embed_dim: int) -> None:
        """Initializes the cross-time clip predictor."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predicts target view embedding `(B, D)` in fp32."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.net(x.float())


def byol_vjepa_loss(
    encoder: nn.Module,
    target_encoder: nn.Module,
    predictor: MaskedLatentPredictor,
    clip_pred: ClipPredictor,
    v1_bcthw: torch.Tensor,
    v2_bcthw: torch.Tensor,
    ctx1: torch.Tensor,
    tgt1: torch.Tensor,
    ctx2: torch.Tensor,
    tgt2: torch.Tensor,
    *,
    byol_weight: float = 0.5,
    w1: torch.Tensor | None = None,
    w2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hybrid V-JEPA masked patch loss + direct cross-time BYOL cosine loss.

    Returns:
        `(total_loss, target_std, byol_loss)`
    """
    s1_ctx = encoder(v1_bcthw, masks=ctx1)
    s2_ctx = encoder(v2_bcthw, masks=ctx2)
    pred1 = predictor(s1_ctx, ctx1, tgt1)
    pred2 = predictor(s2_ctx, ctx2, tgt2)

    p1 = F.normalize(clip_pred(s1_ctx.float().mean(dim=1)), dim=-1, eps=1e-6)
    p2 = F.normalize(clip_pred(s2_ctx.float().mean(dim=1)), dim=-1, eps=1e-6)

    with torch.no_grad():
        t1_full = target_encoder(v1_bcthw).float()
        t2_full = target_encoder(v2_bcthw).float()
        t1_ln = F.layer_norm(t1_full, (t1_full.shape[-1],))
        t2_ln = F.layer_norm(t2_full, (t2_full.shape[-1],))
        b, _, d = t1_ln.shape
        y1 = torch.gather(t1_ln, 1, tgt1.unsqueeze(-1).expand(b, -1, d))
        y2 = torch.gather(t2_ln, 1, tgt2.unsqueeze(-1).expand(b, -1, d))
        target_std = 0.5 * (
            t1_ln.reshape(-1, d).std(dim=0).mean()
            + t2_ln.reshape(-1, d).std(dim=0).mean()
        )
        z1 = F.normalize(t1_full.mean(dim=1), dim=-1, eps=1e-6)
        z2 = F.normalize(t2_full.mean(dim=1), dim=-1, eps=1e-6)

    if w1 is None or w2 is None:
        loss_jepa = 0.5 * (
            F.smooth_l1_loss(pred1.float(), y1, beta=1.0)
            + F.smooth_l1_loss(pred2.float(), y2, beta=1.0)
        )
    else:
        pt1 = F.smooth_l1_loss(
            pred1.float(), y1, beta=1.0, reduction="none"
        ).mean(dim=-1)
        pt2 = F.smooth_l1_loss(
            pred2.float(), y2, beta=1.0, reduction="none"
        ).mean(dim=-1)
        wt1 = torch.gather(w1.to(pt1.device), 1, tgt1)
        wt2 = torch.gather(w2.to(pt2.device), 1, tgt2)
        loss_jepa = 0.5 * (
            (pt1 * wt1).sum() / wt1.sum().clamp(min=1e-6)
            + (pt2 * wt2).sum() / wt2.sum().clamp(min=1e-6)
        )
    loss_byol = 0.5 * (
        (1.0 - (p1 * z2).sum(dim=-1)).mean()
        + (1.0 - (p2 * z1).sum(dim=-1)).mean()
    )
    total = loss_jepa + byol_weight * loss_byol
    return total, target_std, loss_byol.detach()
