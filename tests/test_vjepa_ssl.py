import copy
import pathlib
import subprocess
import sys

import pytest
import torch
from torch import nn

from tvac.models import vjepa
from tvac.models import vjepa_ssl


class _TinyVideoEncoder(nn.Module):
    """Minimal stand-in matching V-JEPA 2.1's `(x, masks=...)` interface."""

    def __init__(self, n_tokens: int, embed_dim: int = 32) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_tokens = n_tokens
        self.proj = nn.Linear(3, embed_dim)

    def forward(
        self, x: torch.Tensor, masks: torch.Tensor | None = None
    ) -> torch.Tensor:
        b = x.shape[0]
        # Reduce (B, 3, T, H, W) into (B, n_tokens, 3) then project.
        pooled = x.mean(dim=(2, 3, 4)).unsqueeze(1).expand(b, self.n_tokens, 3)
        tokens = self.proj(pooled)
        if masks is None:
            return tokens
        idx = masks.unsqueeze(-1).expand(b, -1, self.embed_dim)
        return torch.gather(tokens, 1, idx)


def test_sample_tubelet_masks_disjoint_and_reproducible():
    n_t, grid = 4, 6
    n_total = n_t * grid * grid
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    ctx1, tgt1 = vjepa_ssl.sample_tubelet_masks(
        3, n_t, grid, mask_ratio=0.75, n_blocks=4, generator=g1
    )
    ctx2, tgt2 = vjepa_ssl.sample_tubelet_masks(
        3, n_t, grid, mask_ratio=0.75, n_blocks=4, generator=g2
    )
    assert torch.equal(ctx1, ctx2)
    assert torch.equal(tgt1, tgt2)
    assert ctx1.shape[1] + tgt1.shape[1] == n_total
    for i in range(3):
        c_set = set(ctx1[i].tolist())
        t_set = set(tgt1[i].tolist())
        assert c_set.isdisjoint(t_set)
        assert len(c_set | t_set) == n_total

    with pytest.raises(ValueError, match="mask_ratio"):
        vjepa_ssl.sample_tubelet_masks(1, n_t, grid, mask_ratio=1.0)


def test_ema_decay_schedule():
    d0 = vjepa_ssl.ema_decay(0, 100, start=0.996, end=0.9995)
    dm = vjepa_ssl.ema_decay(50, 100, start=0.996, end=0.9995)
    d1 = vjepa_ssl.ema_decay(99, 100, start=0.996, end=0.9995)
    assert pytest.approx(d0) == 0.996
    assert 0.996 < dm < 0.9995
    assert pytest.approx(d1) == 0.9995


def test_ssl_loss_flows_gradients_only_to_online_and_predictor():
    n_t, grid, dim = 4, 4, 32
    enc = _TinyVideoEncoder(n_t * grid * grid, embed_dim=dim)
    tgt_enc = copy.deepcopy(enc).eval()
    for p in tgt_enc.parameters():
        p.requires_grad_(False)
    pred = vjepa_ssl.MaskedLatentPredictor(
        embed_dim=dim,
        n_tubelets=n_t,
        grid=grid,
        pred_dim=16,
        depth=2,
        num_heads=4,
    )
    x = torch.randn(2, 3, 8, 16, 16)
    ctx, tgt = vjepa_ssl.sample_tubelet_masks(
        2,
        n_t,
        grid,
        mask_ratio=0.75,
        generator=torch.Generator().manual_seed(0),
    )
    loss, tgt_std = vjepa_ssl.ssl_loss(enc, tgt_enc, pred, x, ctx, tgt)
    assert torch.isfinite(loss)
    assert torch.isfinite(tgt_std)
    loss.backward()

    assert any(p.grad is not None for p in enc.parameters())
    assert any(p.grad is not None for p in pred.parameters())
    assert all(p.grad is None for p in tgt_enc.parameters())


def test_ssl_loss_uses_separate_clean_target_clips():
    n_t, grid, dim = 4, 4, 32
    enc = _TinyVideoEncoder(n_t * grid * grid, embed_dim=dim)
    tgt_enc = copy.deepcopy(enc).eval()
    for p in tgt_enc.parameters():
        p.requires_grad_(False)
    pred = vjepa_ssl.MaskedLatentPredictor(
        embed_dim=dim,
        n_tubelets=n_t,
        grid=grid,
        pred_dim=16,
        depth=2,
        num_heads=4,
    )
    x_ctx = torch.randn(2, 3, 8, 16, 16)
    x_tgt = torch.randn(2, 3, 8, 16, 16) * 2.0 + 1.0
    ctx, tgt = vjepa_ssl.sample_tubelet_masks(
        2,
        n_t,
        grid,
        mask_ratio=0.75,
        generator=torch.Generator().manual_seed(0),
    )
    loss_same, _ = vjepa_ssl.ssl_loss(enc, tgt_enc, pred, x_ctx, ctx, tgt)
    loss_pair, tgt_std = vjepa_ssl.ssl_loss(
        enc, tgt_enc, pred, x_ctx, ctx, tgt, target_clips_bcthw=x_tgt
    )
    assert torch.isfinite(loss_pair)
    assert torch.isfinite(tgt_std)
    assert not torch.allclose(loss_same, loss_pair)


def test_byol_vjepa_hybrid_loss_and_fg_weights():
    n_t, grid, dim = 4, 4, 32
    enc = _TinyVideoEncoder(n_t * grid * grid, embed_dim=dim)
    tgt_enc = copy.deepcopy(enc).eval()
    for p in tgt_enc.parameters():
        p.requires_grad_(False)
    pred = vjepa_ssl.MaskedLatentPredictor(
        embed_dim=dim,
        n_tubelets=n_t,
        grid=grid,
        pred_dim=16,
        depth=1,
        num_heads=4,
    )
    cp = vjepa_ssl.ClipPredictor(dim)
    raw = torch.randint(0, 256, (3, 16, 3, 16, 16), dtype=torch.uint8)
    v1_u8, v2_u8 = vjepa_ssl.sample_multiview_pair(raw)
    assert v1_u8.shape == (3, 8, 3, 16, 16)
    assert v2_u8.shape == (3, 8, 3, 16, 16)
    w1 = vjepa_ssl.foreground_token_weights(v1_u8, n_t, grid, min_weight=0.2)
    w2 = vjepa_ssl.foreground_token_weights(v2_u8, n_t, grid, min_weight=0.2)
    assert w1.shape == (3, n_t * grid * grid)
    assert torch.allclose(w1.mean(dim=1), torch.ones(3), atol=1e-4)
    v1 = v1_u8.float().permute(0, 2, 1, 3, 4) / 255.0
    v2 = v2_u8.float().permute(0, 2, 1, 3, 4) / 255.0
    g = torch.Generator().manual_seed(0)
    c1, t1 = vjepa_ssl.sample_tubelet_masks(
        3, n_t, grid, mask_ratio=0.5, future_prob=0.5, generator=g
    )
    c2, t2 = vjepa_ssl.sample_tubelet_masks(
        3, n_t, grid, mask_ratio=0.5, generator=g
    )
    loss, tgt_std, b_loss = vjepa_ssl.byol_vjepa_loss(
        enc,
        tgt_enc,
        pred,
        cp,
        v1,
        v2,
        c1,
        t1,
        c2,
        t2,
        byol_weight=0.5,
        w1=w1,
        w2=w2,
    )
    assert (
        torch.isfinite(loss)
        and torch.isfinite(tgt_std)
        and torch.isfinite(b_loss)
    )
    loss.backward()
    assert any(p.grad is not None for p in enc.parameters())
    assert any(p.grad is not None for p in cp.parameters())
    assert all(p.grad is None for p in tgt_enc.parameters())


def test_saved_ema_checkpoint_loads_with_vjepa_load_pretrained(tmp_path):
    enc = _TinyVideoEncoder(16, embed_dim=16)
    ckpt = tmp_path / "step_10.pt"
    torch.save(
        {"ema_encoder": enc.state_dict(), "size": "base", "step": 10}, ckpt
    )
    fresh = _TinyVideoEncoder(16, embed_dim=16)
    vjepa.load_pretrained(fresh, ckpt)
    for k, v in enc.state_dict().items():
        assert torch.equal(fresh.state_dict()[k], v)


def test_pretrain_vjepa_cli_help():
    script = (
        pathlib.Path(__file__).resolve().parents[1]
        / "scripts"
        / "pretrain_vjepa.py"
    )
    res = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--mask-ratio" in res.stdout
    assert "--init-checkpoint" in res.stdout
