import numpy as np
import pytest
import torch

from tvac.models import augment
from tvac.models import ema
from tvac.models import head as head_lib
from tvac.models import infer
from tvac.models import train
from tvac.models import vjepa

RES = 64
N_TOKENS = augment.N_FRAMES // 2 * (RES // 32) ** 2


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return vjepa.build_encoder("tiny", trainable=False)


def _tubes(n=8, seed=0):
    rng = np.random.default_rng(seed)
    shape = (n, augment.TUBE_FRAMES, augment.TUBE_SIDE, augment.TUBE_SIDE)
    tubes = rng.integers(0, 256, shape, dtype=np.uint8)
    lengths = rng.integers(10, augment.TUBE_FRAMES + 1, n)
    labels = np.arange(n) % 3
    return tubes, lengths, labels


def test_pooled_tokens_shape(tiny):
    x = torch.zeros(2, augment.N_FRAMES, 48, 48, dtype=torch.uint8)
    assert vjepa.pooled_tokens(tiny, x, RES).shape == (2, N_TOKENS, 192)


def test_eval_view_is_centre_crop_of_evenly_spaced_frames():
    tube = np.zeros((96, 64, 64), np.uint8)
    tube[:, 8, 8] = np.arange(96)
    v = augment.eval_view(tube, 63)
    assert v.shape == (32, 48, 48)
    assert v[:, 0, 0].tolist() == np.linspace(0, 62, 32).round().tolist()


def test_train_view_keeps_delta_t_scale_without_jitter(monkeypatch):
    monkeypatch.setattr(augment, "GAIN", (1.0, 1.0))
    monkeypatch.setattr(augment, "OFFSET_K", 0.0)
    tube = np.full((96, 64, 64), 100, np.uint8)
    v = augment.train_view(tube, 40, np.random.default_rng(0))
    assert v.shape == (32, 48, 48)
    assert v.dtype == torch.uint8
    assert torch.all((v == 99) | (v == 100))


def test_train_view_gain_scales_kelvin_not_pixels(monkeypatch):
    monkeypatch.setattr(augment, "GAIN", (2.0, 2.0))
    monkeypatch.setattr(augment, "OFFSET_K", 1e-9)
    tube = np.full((96, 64, 64), 95, np.uint8)
    v = augment.train_view(tube, 40, np.random.default_rng(1))
    kelvin = 95 / 255 * 16 - 2
    expected = (2 * kelvin + 2) / 16 * 255
    assert torch.all((v.float() - expected).abs() <= 1)


def test_sampling_weights():
    labels = np.array([0, 0, 0, 1])
    sites = np.array([5, 5, 6, 6])
    w = train.sampling_weights(labels, sites)
    expected = [1 / np.sqrt(3 * 2)] * 2 + [1 / np.sqrt(3), 1.0]
    np.testing.assert_allclose(w, expected)


def test_class_loss_weights_reject_empty_class():
    with pytest.raises(ValueError, match="without tracks"):
        train.class_loss_weights(np.array([0, 0, 2]), 3)


def test_layer_decay_and_frozen_blocks(tiny):
    cfg = train.TrainConfig()
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    groups = train.param_groups(tiny, h, cfg, fine_tune=True)
    block_lrs = [g["lr"] for g in groups[1:-1]]
    assert block_lrs == pytest.approx(
        [5e-5 * 0.75 ** (11 - i) for i in range(4, 12)]
    )
    assert not any(
        p.requires_grad for b in tiny.blocks[:4] for p in b.parameters()
    )
    assert all(p.requires_grad for p in tiny.blocks[4].parameters())
    train.param_groups(tiny, h, cfg, fine_tune=False)
    assert not any(p.requires_grad for p in tiny.parameters())


def test_lr_schedule():
    cfg = train.TrainConfig(warmup_steps=10)
    assert train.lr_scale(0, cfg, 100) == pytest.approx(0.1 * 1.0, rel=1e-3)
    assert train.lr_scale(50, cfg, 100) == pytest.approx(0.5)
    assert train.lr_scale(100, cfg, 100) == pytest.approx(0.0)
    assert train.lr_scale(50, cfg, None) == 1.0


def test_ema_warm_up():
    p = torch.nn.Parameter(torch.zeros(1))
    e = ema.Ema([p], decay=0.999)
    p.data.fill_(1.0)
    e.update(0)
    assert e.shadow[0].item() == pytest.approx(0.9)


def _loader(tubes, lengths, labels):
    ds = train.TubeDataset(tubes, lengths, labels, np.arange(len(tubes)), True)
    return torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True)


def test_fine_tune_trains_only_top_blocks_and_resumes(tmp_path):
    torch.manual_seed(0)
    enc = vjepa.build_encoder("tiny", trainable=True)
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    cfg = train.TrainConfig(res=RES, warmup_steps=1)
    tubes, lengths, labels = _tubes()
    before = {k: v.clone() for k, v in enc.state_dict().items()}
    state = train.make_state(enc, h, cfg, fine_tune=True)
    losses = []
    train.train_steps(
        enc,
        h,
        _loader(tubes, lengths, labels),
        state,
        cfg,
        torch.nn.CrossEntropyLoss(),
        2,
        10,
        True,
        lambda s, loss: losses.append(loss),
    )
    after = enc.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert all(np.isfinite(losses)) and state.step == 2
    assert not any(
        k.startswith(("patch_embed", "blocks.0.", "blocks.3.")) for k in changed
    )
    assert any(k.startswith("blocks.11.") for k in changed)
    assert any(k.startswith("blocks.4.") for k in changed)

    train.save(str(tmp_path / "ck.pt"), enc, h, state)
    enc2 = vjepa.build_encoder("tiny", trainable=True)
    h2 = head_lib.TokenHead(3, N_TOKENS, 192)
    state2 = train.make_state(enc2, h2, cfg, fine_tune=True)
    train.load(str(tmp_path / "ck.pt"), enc2, h2, state2)
    assert state2.step == 2
    assert torch.equal(state2.ema.shadow[0], state.ema.shadow[0])
    assert torch.equal(
        enc2.blocks[11].mlp.fc1.weight, enc.blocks[11].mlp.fc1.weight
    )


def test_linear_probe_leaves_encoder_untouched(tiny):
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    cfg = train.TrainConfig(res=RES, warmup_steps=1)
    before = {k: v.clone() for k, v in tiny.state_dict().items()}
    state = train.make_state(tiny, h, cfg, fine_tune=False)
    head_before = h.head[2].weight.clone()
    train.train_steps(
        tiny,
        h,
        _loader(*_tubes()),
        state,
        cfg,
        torch.nn.CrossEntropyLoss(),
        1,
        None,
        False,
    )
    assert all(torch.equal(before[k], v) for k, v in tiny.state_dict().items())
    assert not torch.equal(head_before, h.head[2].weight)


def test_predict_proba_rows_sum_to_one(tiny):
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    crops = np.random.default_rng(0).integers(
        0, 256, (5, 32, 48, 48), dtype=np.uint8
    )
    p = infer.predict_proba(tiny, h, crops, batch_size=2, res=RES)
    assert p.shape == (5, 3)
    np.testing.assert_allclose(p.sum(1), 1, rtol=1e-3)


def test_official_checkpoint_loads_strictly():
    import pathlib

    path = (
        pathlib.Path(torch.hub.get_dir())
        / "checkpoints"
        / (vjepa.CHECKPOINT_URL.rsplit("/", 1)[1])
    )
    if not path.exists():
        pytest.skip("V-JEPA 2.1 ViT-B checkpoint not downloaded")
    vjepa.load_pretrained(vjepa.build_encoder("base"), path)
