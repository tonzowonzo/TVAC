import pytest
import torch

from tvac.models import augment
from tvac.models import backbone
from tvac.models import vjepa

RES = 64


def test_dispatch_matches_vjepa_pooled_tokens():
    torch.manual_seed(0)
    x = torch.randint(0, 256, (1, augment.N_FRAMES, 48, 48), dtype=torch.uint8)
    vit = vjepa.build_encoder("tiny")
    torch.testing.assert_close(
        backbone.pooled_tokens(vit, x, RES), vjepa.pooled_tokens(vit, x, RES)
    )


def test_from_checkpoint_detects_width_and_rejects_unknown():
    ckpt = {
        "encoder": {},
        "head": {"inp.0.weight": torch.zeros(768)},
    }
    enc = backbone.from_checkpoint(ckpt)
    assert enc.embed_dim == 768
    bad = {"encoder": {}, "head": {"inp.0.weight": torch.zeros(123)}}
    with pytest.raises(ValueError, match="123 wide"):
        backbone.from_checkpoint(bad)
