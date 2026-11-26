import pytest
import torch
from torch import nn

from tvac.models import augment
from tvac.models import backbone
from tvac.models import head as head_lib
from tvac.models import levjepa
from tvac.models import train
from tvac.models import vjepa

RES = 64
N_TOKENS = augment.N_FRAMES // 2 * (RES // 32) ** 2
needs_levjepa = pytest.mark.skipif(
    not (levjepa.ROOT / "model.py").is_file(),
    reason="third_party/levjepa submodule not checked out",
)


class _FrameIndexEncoder(nn.Module):
    """Returns each patch token's (frame, row, column) index as its value."""

    def __init__(self, grid):
        super().__init__()
        self.grid = grid
        self.w = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        b, t = x.shape[:2]
        n = self.grid * self.grid
        idx = torch.arange(t * n, dtype=torch.float32).view(1, t, n, 1)
        return None, idx.expand(b, t, n, 2) + self.w, None


def test_levjepa_tokens_average_frame_pairs_then_pool_like_vjepa():
    x = torch.zeros(1, 4, 48, 48, dtype=torch.uint8)
    t = levjepa.pooled_tokens(_FrameIndexEncoder(4), x, res=64)
    frames = torch.arange(64, dtype=torch.float32).view(4, 4, 4)
    pairs = frames.view(2, 2, 4, 4).mean(1)
    pooled = pairs.view(2, 2, 2, 2, 2).mean((2, 4))
    torch.testing.assert_close(t[0, :, 0], pooled.flatten())


def test_size_for_width():
    assert levjepa.size_for_width(192) == "tiny"
    assert levjepa.size_for_width(768) == "base"
    with pytest.raises(ValueError, match="1024 wide"):
        levjepa.size_for_width(1024)


@needs_levjepa
def test_levjepa_tokens_fit_the_head():
    torch.manual_seed(0)
    enc = levjepa.build_encoder("tiny")
    grey = torch.zeros(2, augment.N_FRAMES, 48, 48, dtype=torch.uint8)
    three = torch.zeros(2, augment.N_FRAMES, 3, 48, 48, dtype=torch.uint8)
    assert levjepa.pooled_tokens(enc, grey, RES).shape == (2, N_TOKENS, 192)
    assert levjepa.pooled_tokens(enc, three, RES).shape == (2, N_TOKENS, 192)


@needs_levjepa
def test_dispatch_picks_the_encoders_own_tokens():
    torch.manual_seed(0)
    x = torch.randint(0, 256, (1, augment.N_FRAMES, 48, 48), dtype=torch.uint8)
    lev = levjepa.build_encoder("tiny")
    vit = vjepa.build_encoder("tiny")
    assert levjepa.is_levjepa(lev) and not levjepa.is_levjepa(vit)
    assert levjepa.is_levjepa(torch.compile(lev))
    torch.testing.assert_close(
        backbone.pooled_tokens(lev, x, RES),
        levjepa.pooled_tokens(lev, x, RES),
    )
    torch.testing.assert_close(
        backbone.pooled_tokens(vit, x, RES), vjepa.pooled_tokens(vit, x, RES)
    )


@needs_levjepa
def test_fine_tuning_levjepa_trains_blocks_stem_and_norm_only():
    enc = levjepa.build_encoder("tiny", checkpointing=True)
    head = head_lib.TokenHead(3, N_TOKENS, enc.embed_dim)
    cfg = train.TrainConfig(trainable_blocks=12, train_stem=True)
    groups = train.param_groups(enc, head, cfg, fine_tune=True)
    assert len(groups) == 1 + 12 + 1 + 1
    trained = {n for n, p in enc.named_parameters() if p.requires_grad}
    assert "readout" not in trained
    assert {"patch_embed.proj.weight", "norm.weight"} <= trained
    assert all(p.requires_grad for p in enc.blocks.parameters())
    frozen = train.param_groups(enc, head, cfg, fine_tune=False)
    assert len(frozen) == 1
    assert not any(p.requires_grad for p in enc.parameters())


def test_from_checkpoint_detects_backbone_and_rejects_unknown_width():
    ckpt = {
        "encoder": {},
        "head": {"inp.0.weight": torch.zeros(768)},
    }
    enc = backbone.from_checkpoint(ckpt)
    assert not levjepa.is_levjepa(enc) and enc.embed_dim == 768
    bad = {"encoder": {}, "head": {"inp.0.weight": torch.zeros(123)}}
    with pytest.raises(ValueError, match="123 wide"):
        backbone.from_checkpoint(bad)


@needs_levjepa
def test_from_checkpoint_builds_levjepa_when_readout_present():
    ckpt = {
        "encoder": {"readout": torch.zeros(1, 1, 192)},
        "head": {"inp.0.weight": torch.zeros(192)},
    }
    enc = backbone.from_checkpoint(ckpt)
    assert levjepa.is_levjepa(enc) and enc.embed_dim == 192
