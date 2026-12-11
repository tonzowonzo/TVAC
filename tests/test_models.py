import pathlib
import pickle

import numpy as np
import pytest
import torch
from torch import nn

from tvac import device as device_lib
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


@pytest.mark.parametrize("checkpointed", [False, True])
def test_kept_cells_are_the_whole_grids_tokens_when_all_are_kept(
    tiny, checkpointed
):
    if checkpointed:
        torch.manual_seed(0)
        tiny = vjepa.build_encoder("tiny", trainable=True).eval()
    x = torch.randint(0, 256, (2, augment.N_FRAMES, 48, 48), dtype=torch.uint8)
    whole = vjepa.pooled_tokens(tiny, x, RES)
    order = torch.stack([torch.randperm(N_TOKENS) for _ in range(2)])
    kept = vjepa.pooled_tokens(tiny, x, RES, order)
    index = order[..., None].expand(-1, -1, whole.shape[-1])
    torch.testing.assert_close(kept, whole.gather(1, index), atol=1e-5, rtol=0)
    half = vjepa.pooled_tokens(tiny, x, RES, order[:, : N_TOKENS // 2])
    assert half.shape == (2, N_TOKENS // 2, 192)
    assert not torch.allclose(half, kept[:, : N_TOKENS // 2], atol=1e-3)


def test_foveated_pooling_counts_and_masked_parity(tiny):
    assert vjepa.n_cells(augment.N_FRAMES, vjepa.INPUT_RES, "foveated") == 1216
    n_fov = vjepa.n_cells(augment.N_FRAMES, RES, "foveated")
    assert n_fov == augment.N_FRAMES // 2 * 7
    x = torch.randint(0, 256, (2, augment.N_FRAMES, 48, 48), dtype=torch.uint8)
    whole = vjepa.pooled_tokens(tiny, x, RES, pool="foveated")
    assert whole.shape == (2, n_fov, 192)
    all_cells = vjepa.random_cells(
        2, augment.N_FRAMES, RES, 1.0, "cpu", pool="foveated"
    )
    kept = vjepa.pooled_tokens(tiny, x, RES, all_cells, pool="foveated")
    torch.testing.assert_close(kept, whole, atol=1e-5, rtol=0)
    # Permuted order across outer and inner cells still matches gathered whole.
    order = torch.stack([torch.randperm(n_fov) for _ in range(2)])
    perm = vjepa.pooled_tokens(tiny, x, RES, order, pool="foveated")
    index = order[..., None].expand(-1, -1, whole.shape[-1])
    torch.testing.assert_close(perm, whole.gather(1, index), atol=1e-5, rtol=0)
    # Token dropping works with foveated pooling in training steps.
    tubes, lengths, labels = _tubes(4)
    cfg = train.TrainConfig(
        res=RES,
        accumulate=1,
        warmup_steps=1,
        pool="foveated",
        decay_1d=False,
        keep_tokens=0.5,
    )
    torch.manual_seed(0)
    enc = vjepa.build_encoder("tiny", trainable=True)
    h = head_lib.TokenHead(3, n_fov, 192)
    state = train.make_state(enc, h, cfg, fine_tune=True)
    losses = []
    _steps(
        enc,
        h,
        _loader(tubes, lengths, labels),
        state,
        cfg,
        1,
        on_step=lambda _, loss: losses.append(loss),
    )
    assert np.isfinite(losses[0]) and state.step == 1


def test_no_decay_1d_excludes_biases_norms_and_head_tokens(tiny):
    h = head_lib.TokenHead(3, N_TOKENS, 192, n_physics=5)
    cfg = train.TrainConfig(decay_1d=False)
    groups = train.param_groups(tiny, h, cfg, fine_tune=True)
    no_decay = {
        id(p)
        for g in groups
        if g.get("weight_decay") == 0.0
        for p in g["params"]
    }
    decay = {
        id(p)
        for g in groups
        if g.get("weight_decay") != 0.0
        for p in g["params"]
    }
    for token in (h.pos, h.q, h.phys_type, h.phys_missing):
        assert id(token) in no_decay
    for p in h.parameters():
        if p.ndim < 2:
            assert id(p) in no_decay
    assert id(h.head[2].weight) in decay
    assert id(tiny.blocks[11].mlp.fc1.weight) in decay
    assert id(tiny.blocks[11].mlp.fc1.bias) in no_decay


def test_multilayer_vjepa_readout_grid_foveated_and_token_drop(tiny):
    assert vjepa.multilayer_indices(12) == (5, 8, 11)
    assert vjepa.multilayer_indices(24) == (11, 17, 23)
    crops = torch.randint(
        0, 256, (2, augment.N_FRAMES, 3, 48, 48), dtype=torch.uint8
    )
    for pool in vjepa.POOLING:
        n_tok = vjepa.n_cells(augment.N_FRAMES, RES, pool)
        tok = vjepa.pooled_tokens(tiny, crops, RES, pool=pool, multilayer=True)
        assert tok.shape == (2, vjepa.MULTILAYER_COUNT, n_tok, 192)
        h = head_lib.TokenHead(3, n_tok, 192, n_layers=vjepa.MULTILAYER_COUNT)
        logits = h(tok)
        assert logits.shape == (2, 3)
        logits.sum().backward()
        assert h.layer_logits.grad is not None

        cells = vjepa.random_cells(
            2, augment.N_FRAMES, RES, 0.5, "cpu", pool=pool
        )
        tok_sub = vjepa.pooled_tokens(
            tiny, crops, RES, cells=cells, pool=pool, multilayer=True
        )
        assert tok_sub.shape == (
            2,
            vjepa.MULTILAYER_COUNT,
            cells.shape[1],
            192,
        )
        assert h(tok_sub, cells=cells).shape == (2, 3)

    h_grid = head_lib.TokenHead(
        3, N_TOKENS, 192, n_layers=vjepa.MULTILAYER_COUNT
    )
    p = infer.predict_proba(
        tiny, h_grid, crops.numpy(), res=RES, pool="grid", multilayer=True
    )
    assert p.shape == (2, 3)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)


def test_random_cells_keeps_a_fraction_without_repeats():
    assert vjepa.n_cells(augment.N_FRAMES, RES) == N_TOKENS
    cells = vjepa.random_cells(4, augment.N_FRAMES, RES, 0.25, "cpu")
    assert cells.shape == (4, N_TOKENS // 4)
    assert (cells[:, 1:] > cells[:, :-1]).all()
    assert cells.min() >= 0 and cells.max() < N_TOKENS
    assert not torch.equal(cells[0], cells[1])
    one = vjepa.random_cells(1, augment.N_FRAMES, RES, 1e-6, "cpu")
    assert one.shape == (1, 1)
    whole = vjepa.random_cells(1, augment.N_FRAMES, RES, 1.0, "cpu")
    assert whole[0].tolist() == list(range(N_TOKENS))
    for keep in (0.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="keep must be"):
            vjepa.random_cells(1, augment.N_FRAMES, RES, keep, "cpu")
    draws = [
        vjepa.random_cells(
            2,
            augment.N_FRAMES,
            RES,
            0.5,
            "cpu",
            torch.Generator().manual_seed(seed),
        )
        for seed in (3, 3, 4)
    ]
    assert torch.equal(draws[0], draws[1])
    assert not torch.equal(draws[0], draws[2])


def test_cell_patches_lists_each_cells_patches():
    # A 4 x 4 patch grid pools to 2 x 2 cells per tubelet; cell 5 is tubelet
    # 1, row 0, column 1.
    patches = vjepa.cell_patches(torch.tensor([[0, 5]]), 4)
    assert patches.tolist() == [[0, 1, 4, 5, 18, 19, 22, 23]]


@pytest.mark.parametrize("grid", [4, 6, 14])
def test_cell_patches_are_the_patches_pool_grid_averages(grid):
    n_tubelets = 3
    n_patches = n_tubelets * grid * grid
    onehot = torch.eye(n_patches).view(1, n_tubelets, grid, grid, -1)
    pooled = vjepa.pool_grid(onehot)[0]
    cells = torch.arange(len(pooled))[None]
    patches = vjepa.cell_patches(cells, grid).view(len(pooled), -1)
    assert patches.shape[1] == vjepa.POOL**2
    for cell, row in enumerate(pooled):
        assert sorted(patches[cell].tolist()) == row.nonzero()[:, 0].tolist()


def test_train_config_checks_the_token_fraction():
    for keep in (0.0, -0.5, 1.5, float("nan")):
        with pytest.raises(ValueError, match="keep_tokens must be"):
            train.TrainConfig(keep_tokens=keep)
    assert train.TrainConfig(keep_tokens=1.0).keep_tokens == 1.0


def test_head_places_kept_tokens_by_their_cells():
    torch.manual_seed(0)
    h = head_lib.TokenHead(3, N_TOKENS, 192).eval()
    nn.init.normal_(h.pos)
    tokens = torch.randn(2, N_TOKENS, 192)
    order = torch.stack([torch.randperm(N_TOKENS) for _ in range(2)])
    moved = tokens.gather(1, order[..., None].expand(-1, -1, 192))
    torch.testing.assert_close(
        h(moved, cells=order), h(tokens), atol=1e-5, rtol=0
    )
    assert not torch.allclose(h(moved), h(tokens), atol=1e-3)
    with pytest.raises(ValueError, match="do not match tokens"):
        h(moved, cells=order[:, :-1])


def test_fine_tuning_drops_tokens_and_the_probe_does_not(monkeypatch):
    tubes, lengths, labels = _tubes(4)
    cfg = train.TrainConfig(
        res=RES, accumulate=1, warmup_steps=1, keep_tokens=0.25
    )
    seen = []
    encode = vjepa.pooled_tokens

    def spy(encoder, clips, res, cells=None):
        tokens = encode(encoder, clips, res, cells)
        seen.append((None if cells is None else cells.shape, tokens.shape[1]))
        return tokens

    monkeypatch.setattr(vjepa, "pooled_tokens", spy)
    for fine_tune, kept in ((True, N_TOKENS // 4), (False, N_TOKENS)):
        torch.manual_seed(0)
        enc = vjepa.build_encoder("tiny", trainable=fine_tune)
        h = head_lib.TokenHead(3, N_TOKENS, 192)
        state = train.make_state(enc, h, cfg, fine_tune=fine_tune)
        losses = []
        _steps(
            enc,
            h,
            _loader(tubes, lengths, labels),
            state,
            cfg,
            2,
            on_step=lambda step, loss, losses=losses: losses.append(loss),
        )
        assert all(np.isfinite(losses)) and state.step == 2
        cells, n = seen[-1]
        assert n == kept
        assert cells == ((2, kept) if fine_tune else None)


def test_eval_view_is_centre_crop_of_evenly_spaced_frames():
    tube = np.zeros((96, 64, 64), np.uint8)
    tube[:, 8, 8] = np.arange(96)
    v = augment.eval_view(tube, 63)
    assert v.shape == (32, 48, 48)
    assert v[:, 0, 0].tolist() == np.linspace(0, 62, 32).round().tolist()


def test_train_view_keeps_delta_t_scale_without_jitter():
    still = augment.Augmentation(gain=(1.0, 1.0), offset_k=0.0)
    tube = np.full((96, 64, 64), 100, np.uint8)
    v = augment.train_view(
        tube, 40, np.random.default_rng(0), augment.GREY, still
    )
    assert v.shape == (32, 48, 48)
    assert v.dtype == torch.uint8
    assert torch.all((v == 99) | (v == 100))


def test_train_view_gain_scales_kelvin_not_pixels():
    doubled = augment.Augmentation(gain=(2.0, 2.0), offset_k=1e-9)
    tube = np.full((96, 64, 64), 95, np.uint8)
    v = augment.train_view(
        tube, 40, np.random.default_rng(1), augment.GREY, doubled
    )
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
    assert train.lr_scale(0, train.TrainConfig(warmup_steps=0), 0) == 1.0


def test_ema_warm_up():
    p = torch.nn.Parameter(torch.zeros(1))
    e = ema.Ema([p], decay=0.999)
    p.data.fill_(1.0)
    e.update(0)
    assert e.shadow[0].item() == pytest.approx(0.9)


def _loader(
    tubes, lengths, labels, train_views=True, batch_size=2, shuffle=True
):
    ds = train.TubeDataset(
        tubes, lengths, labels, np.arange(len(tubes)), train_views
    )
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle
    )


def _steps(enc, h, loader, state, cfg, n, total=10, **kw):
    train.train_steps(
        enc,
        h,
        loader,
        state,
        cfg,
        nn.CrossEntropyLoss(),
        n_steps=n,
        total_steps=total,
        **kw,
    )


def test_fine_tune_trains_only_top_blocks_and_resumes(tmp_path):
    torch.manual_seed(0)
    enc = vjepa.build_encoder("tiny", trainable=True)
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    cfg = train.TrainConfig(res=RES, warmup_steps=1)
    tubes, lengths, labels = _tubes()
    before = {k: v.clone() for k, v in enc.state_dict().items()}
    state = train.make_state(enc, h, cfg, fine_tune=True)
    losses = []
    _steps(
        enc,
        h,
        _loader(tubes, lengths, labels),
        state,
        cfg,
        2,
        on_step=lambda s, loss: losses.append(loss),
    )
    after = enc.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    frozen = ("patch_embed", "blocks.0.", "blocks.1.", "blocks.2.", "blocks.3.")
    assert all(np.isfinite(losses)) and state.step == 2
    assert not any(k.startswith(frozen) for k in changed)
    for i in range(4, 12):
        assert any(k.startswith(f"blocks.{i}.") for k in changed)

    train.save(str(tmp_path / "ck.pt"), enc, h, state)
    enc2 = vjepa.build_encoder("tiny", trainable=True)
    h2 = head_lib.TokenHead(3, N_TOKENS, 192)
    state2 = train.make_state(enc2, h2, cfg, fine_tune=True)
    train.load(str(tmp_path / "ck.pt"), enc2, h2, state2)
    assert state2.step == 2
    for s1, s2 in zip(state.ema.shadow, state2.ema.shadow, strict=True):
        assert torch.equal(s1, s2)
    opt1 = state.optimizer.state_dict()["state"]
    opt2 = state2.optimizer.state_dict()["state"]
    assert opt1.keys() == opt2.keys()
    for k in opt1:
        assert torch.equal(opt1[k]["exp_avg"], opt2[k]["exp_avg"])
    assert torch.equal(
        enc2.blocks[11].mlp.fc1.weight, enc.blocks[11].mlp.fc1.weight
    )

    lp_state = train.make_state(enc2, h2, cfg, fine_tune=False)
    with pytest.raises(ValueError, match="different phase"):
        train.load(str(tmp_path / "ck.pt"), enc2, h2, lp_state)


def _seeded_sampler(n=8, seed=3):
    return torch.utils.data.WeightedRandomSampler(
        torch.ones(n), n, generator=torch.Generator().manual_seed(seed)
    )


def test_skipped_sampler_continues_the_seeded_draw():
    draw = list(_seeded_sampler(20))
    assert draw == list(_seeded_sampler(20))
    skipped = train.SkippedSampler(_seeded_sampler(20), 6)
    assert len(skipped) == 14 and list(skipped) == draw[6:]
    exhausted = train.SkippedSampler(_seeded_sampler(20), 25)
    assert len(exhausted) == 0 and list(exhausted) == []


def test_tube_dataset_caches_rng_per_worker():
    tubes, lengths, labels = _tubes(4)
    torch.manual_seed(123)
    ds1 = train.TubeDataset(tubes, lengths, labels, np.arange(4), True)
    v1 = ds1[0][0]
    rng1 = ds1.rng
    _ = ds1[1]
    assert ds1.rng is rng1
    torch.manual_seed(123)
    ds2 = train.TubeDataset(tubes, lengths, labels, np.arange(4), True)
    assert torch.equal(v1, ds2[0][0])


@pytest.mark.parametrize("keep_tokens", [1.0, 0.5])
def test_resumed_phase_matches_the_uninterrupted_run(tmp_path, keep_tokens):
    tubes, lengths, labels = _tubes()
    cfg = train.TrainConfig(
        res=RES, warmup_steps=1, accumulate=1, keep_tokens=keep_tokens
    )

    def fresh():
        torch.manual_seed(0)
        enc = _no_dropout(vjepa.build_encoder("tiny", trainable=True))
        h = _no_dropout(head_lib.TokenHead(3, N_TOKENS, 192))
        return enc, h, train.make_state(enc, h, cfg, fine_tune=True)

    def loader(skip=0):
        ds = train.TubeDataset(tubes, lengths, labels, np.arange(8), False)
        sampler = _seeded_sampler()
        if skip:
            sampler = train.SkippedSampler(sampler, skip)
        return torch.utils.data.DataLoader(ds, batch_size=2, sampler=sampler)

    def same(h1, h2):
        return all(
            torch.allclose(a, b, atol=1e-6)
            for a, b in zip(h1.parameters(), h2.parameters(), strict=True)
        )

    enc, h, state = fresh()
    _steps(enc, h, loader(), state, cfg, 4)
    enc2, h2, state2 = fresh()
    _steps(enc2, h2, loader(), state2, cfg, 2)
    train.save(str(tmp_path / "partial.pt"), enc2, h2, state2)
    assert not (tmp_path / "partial.pt.tmp").exists()
    assert train.saved_extra(str(tmp_path / "partial.pt")) == {}

    enc3, h3, state3 = fresh()
    train.load(str(tmp_path / "partial.pt"), enc3, h3, state3)
    _steps(enc3, h3, loader(skip=2 * 2), state3, cfg, 2)
    assert state3.step == 4 and same(h, h3)
    for a, b in zip(state.ema.shadow, state3.ema.shadow, strict=True):
        assert torch.allclose(a, b, atol=1e-6)

    enc4, h4, state4 = fresh()
    train.load(str(tmp_path / "partial.pt"), enc4, h4, state4)
    _steps(enc4, h4, loader(), state4, cfg, 2)
    assert not same(h, h4)


def test_saved_extra_round_trips_plain_values(tmp_path, tiny):
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    state = train.make_state(tiny, h, train.TrainConfig(), fine_tune=False)
    extra = {"lineage": {"seed": 1, "inputs": [["tubes.npy", 2, 3]]}}
    train.save(str(tmp_path / "a.pt"), tiny, h, state, extra)
    assert train.saved_extra(str(tmp_path / "a.pt")) == extra


def test_load_for_inference_uses_ema_weights(tmp_path, tiny):
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    cfg = train.TrainConfig(res=RES, warmup_steps=1)
    state = train.make_state(tiny, h, cfg, fine_tune=False)
    _steps(tiny, h, _loader(*_tubes()), state, cfg, 1)
    train.save(str(tmp_path / "ck.pt"), tiny, h, state)
    h2 = head_lib.TokenHead(3, N_TOKENS, 192)
    train.load_for_inference(str(tmp_path / "ck.pt"), tiny, h2)
    with state.ema.swapped():
        assert torch.equal(h2.head[2].weight, h.head[2].weight)
    assert not torch.equal(h2.head[2].weight, h.head[2].weight)


def test_linear_probe_leaves_encoder_untouched(tiny):
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    cfg = train.TrainConfig(res=RES, warmup_steps=1)
    before = {k: v.clone() for k, v in tiny.state_dict().items()}
    state = train.make_state(tiny, h, cfg, fine_tune=False)
    head_before = h.head[2].weight.clone()
    _steps(tiny, h, _loader(*_tubes()), state, cfg, 1, total=None)
    assert all(torch.equal(before[k], v) for k, v in tiny.state_dict().items())
    assert not torch.equal(head_before, h.head[2].weight)


def test_learning_rate_schedule_is_applied(tiny, monkeypatch):
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    cfg = train.TrainConfig(res=RES)
    state = train.make_state(tiny, h, cfg, fine_tune=False)
    monkeypatch.setattr(train, "lr_scale", lambda *a: 0.0)
    before = h.head[2].weight.clone()
    _steps(tiny, h, _loader(*_tubes()), state, cfg, 1)
    assert torch.equal(before, h.head[2].weight)


def _no_dropout(model):
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        if isinstance(m, nn.MultiheadAttention):
            m.dropout = 0.0
        if type(m).__name__ == "DropPath":
            m.drop_prob = 0.0
    return model


def test_accumulation_averages_micro_batches(tiny):
    tubes, lengths, labels = _tubes(2)
    grads = []
    for accumulate, batch in ((1, 2), (2, 1)):
        torch.manual_seed(0)
        h = _no_dropout(head_lib.TokenHead(3, N_TOKENS, 192))
        cfg = train.TrainConfig(
            res=RES, accumulate=accumulate, warmup_steps=1, grad_clip=1e9
        )
        state = train.make_state(tiny, h, cfg, fine_tune=False)
        state.optimizer = torch.optim.SGD(state.groups, lr=1.0)
        start = h.head[2].weight.detach().clone()
        loader = _loader(
            tubes,
            lengths,
            labels,
            train_views=False,
            batch_size=batch,
            shuffle=False,
        )
        _steps(tiny, h, loader, state, cfg, 1, total=None)
        grads.append(start - h.head[2].weight.detach())
    torch.testing.assert_close(grads[0], grads[1], rtol=0.05, atol=1e-4)


class _IndexEncoder(nn.Module):
    def __init__(self, grid):
        super().__init__()
        self.grid = grid
        self.w = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        b, _, t = x.shape[:3]
        n = t // 2 * self.grid * self.grid
        idx = torch.arange(n, dtype=torch.float32)
        return idx.view(1, n, 1).expand(b, n, 2) + self.w


def test_pooled_tokens_order_is_tubelet_row_column():
    x = torch.zeros(1, 4, 48, 48, dtype=torch.uint8)
    t = vjepa.pooled_tokens(_IndexEncoder(4), x, res=64)
    grid = torch.arange(32, dtype=torch.float32).view(2, 4, 4)
    pooled = grid.view(2, 2, 2, 2, 2).mean((2, 4))
    torch.testing.assert_close(t[0, :, 0], pooled.flatten())


def test_base_profile_reproduces_the_published_views():
    # sums and position-weighted checksums of seeded views from the code
    # before profiles existed; the base profile must draw the same numbers
    rng = np.random.default_rng(0)
    shape = (augment.TUBE_FRAMES, augment.TUBE_SIDE, augment.TUBE_SIDE)
    grey = rng.integers(0, 256, shape, dtype=np.uint8)
    v3 = rng.integers(0, 256, (shape[0], 3, *shape[1:]), dtype=np.uint8)
    golden = {
        "grey": ([10457490, 9361197, 9802827], [828806, 805026, 889914]),
        "v3": ([29326703, 28290474, 28669547], [788991, 609437, 898745]),
    }
    for name, tube, geometry in (
        ("grey", grey, augment.GREY),
        ("v3", v3, augment.V3),
    ):
        views = [
            augment.train_view(tube, 40, np.random.default_rng(s), geometry)
            for s in range(3)
        ]
        sums = [int(v.long().sum()) for v in views]
        checks = [
            int(
                (v.long() * torch.arange(1, v.numel() + 1).view(v.shape)).sum()
                % 1_000_003
            )
            for v in views
        ]
        assert (sums, checks) == golden[name], name


def test_train_view_handles_single_frame_tubes():
    tube = np.zeros((96, 64, 64), np.uint8)
    assert augment.train_view(tube, 1, np.random.default_rng(0)).shape == (
        32,
        48,
        48,
    )


def test_dataset_rejects_empty_tubes():
    tubes, lengths, labels = _tubes(3)
    lengths[1] = 0
    with pytest.raises(ValueError, match="empty tubes"):
        train.TubeDataset(tubes, lengths, labels, np.arange(3), True)


def test_make_loss_uses_smoothing_and_class_weights():
    loss = train.make_loss(train.TrainConfig(), np.array([0, 0, 0, 1]), 2)
    assert loss.label_smoothing == 0.1
    assert loss.weight[1] > loss.weight[0]


def test_predict_proba_rows_sum_to_one(tiny):
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    crops = np.random.default_rng(0).integers(
        0, 256, (5, 32, 48, 48), dtype=np.uint8
    )
    p = infer.predict_proba(tiny, h, crops, batch_size=2, res=RES)
    assert p.shape == (5, 3)
    np.testing.assert_allclose(p.sum(1), 1, rtol=1e-3)
    assert infer.predict_proba(tiny, h, crops[:0], res=RES).shape == (0, 3)


@pytest.mark.parametrize("size", sorted(vjepa.CHECKPOINTS))
def test_official_checkpoint_loads_strictly(size):
    encoder = vjepa.build_encoder(size)
    assert encoder.embed_dim == vjepa.EMBED_DIMS[size]
    path = (
        pathlib.Path(torch.hub.get_dir())
        / "checkpoints"
        / vjepa.CHECKPOINTS[size][0]
    )
    if not path.exists():
        pytest.skip(f"V-JEPA 2.1 {size} checkpoint not downloaded")
    vjepa.load_pretrained(encoder, path)


def test_checkpoint_path_downloads_the_named_file(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch.hub,
        "download_url_to_file",
        lambda url, dst, hash_prefix: calls.append((url, dst, hash_prefix)),
    )
    vjepa.checkpoint_path("large", tmp_path)
    assert calls == [
        (
            "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
            str(tmp_path / "vjepa2_1_vitl_dist_vitG_384.pt"),
            "7ea9b7cb4a75d106",
        )
    ]


def test_checkpoint_path_finds_each_size_without_downloading(tmp_path):
    for size, (name, _) in vjepa.CHECKPOINTS.items():
        (tmp_path / name).touch()
        assert vjepa.checkpoint_path(size, tmp_path) == tmp_path / name
    with pytest.raises(ValueError, match="tiny"):
        vjepa.checkpoint_path("tiny", tmp_path)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("lp1", (False, 1)), ("ft1", (True, 1)), ("ft4", (True, 4))],
)
def test_parse_phase(name, expected):
    assert train.parse_phase(name, train.TrainConfig()) == expected


@pytest.mark.parametrize("name", ["ft0", "ft5", "ftx", "lp2", "ft", "ft01"])
def test_parse_phase_rejects(name):
    with pytest.raises(ValueError):
        train.parse_phase(name, train.TrainConfig())


def test_phase_seeds_differ_between_phases_and_seeds():
    seeds = {
        train.phase_seed(s, p) for s in (0, 1) for p in ("lp1", "ft1", "ft2")
    }
    assert len(seeds) == 6


def test_three_identical_channels_encode_like_grey(tiny):
    x = torch.from_numpy(
        np.random.default_rng(0).integers(
            0, 256, (2, 32, 48, 48), dtype=np.uint8
        )
    )
    grey = vjepa.pooled_tokens(tiny, x, RES)
    three = vjepa.pooled_tokens(
        tiny, x[:, :, None].expand(-1, -1, 3, -1, -1), RES
    )
    torch.testing.assert_close(grey, three)


def test_v3_views_and_dataset_have_a_channel_axis():
    rng = np.random.default_rng(0)
    tubes = rng.integers(0, 256, (4, 48, 3, 56, 56), dtype=np.uint8)
    lengths = np.array([48, 10, 1, 30])
    ds = train.TubeDataset(
        tubes, lengths, np.zeros(4, int), np.arange(4), True, augment.V3
    )
    assert ds[2][0].shape == (32, 3, 48, 48)
    view = augment.eval_view(tubes[0], 48, augment.V3)
    torch.testing.assert_close(
        view,
        torch.from_numpy(
            tubes[0][np.linspace(0, 47, 32).round().astype(int), :, 4:52, 4:52]
        ),
    )


def test_v3_gain_jitter_touches_only_the_fixed_scale_channel():
    tube = np.zeros((48, 3, 56, 56), np.uint8)
    tube[:, 0] = 100
    tube[:, 1] = 50
    tube[:, 2] = 200
    view = augment.train_view(tube, 48, np.random.default_rng(0), augment.V3)
    assert (view[:, 1] == 50).all() and (view[:, 2] == 200).all()
    assert not (view[:, 0] == 100).all()


def test_logit_adjusted_loss_is_minimised_by_balanced_logits():
    prior = np.array([0.7, 0.2, 0.1])
    loss = train.LogitAdjustedLoss(prior, label_smoothing=0.0)
    target = torch.tensor([1])
    z = torch.zeros(1, 3, requires_grad=True)
    opt = torch.optim.SGD([z], lr=1.0)
    for _ in range(300):
        opt.zero_grad()
        loss(z, target).backward()
        opt.step()
    adjusted = (
        z + torch.log(torch.tensor(prior, dtype=torch.float32))
    ).softmax(1)
    assert adjusted[0, 1] > 0.99


def test_logit_adjusted_loss_smooths_uniformly_and_shifts_by_the_prior():
    prior = np.array([0.5, 0.25, 0.25])
    loss = train.LogitAdjustedLoss(prior, label_smoothing=0.1)
    z = torch.randn(4, 3)
    y = torch.tensor([0, 1, 2, 0])
    expected = nn.functional.cross_entropy(
        z + torch.log(torch.tensor(prior, dtype=torch.float32)),
        y,
        label_smoothing=0.1,
    )
    torch.testing.assert_close(loss(z, y), expected)


def test_make_loss_logit_adjusted_uses_the_sampled_prior():
    cfg = train.TrainConfig(loss="logit-adjusted")
    labels = np.array([0, 0, 0, 1])
    weights = np.array([1.0, 1.0, 1.0, 3.0])
    loss = train.make_loss(cfg, labels, 2, weights)
    torch.testing.assert_close(
        loss.log_prior, torch.log(torch.tensor([0.5, 0.5]))
    )
    with pytest.raises(ValueError, match="sampling weights"):
        train.make_loss(cfg, labels, 2)


def test_v3_geometry_matches_the_tube_builder():
    from tvac.data import crops

    assert augment.V3.tube_side == crops.V3_TUBE_SIDE
    assert augment.CROP == crops.V3_VIEW
    assert sum(augment.V3.crop_side) / 2 == augment.CROP


def test_full_fine_tune_with_the_stem(tiny):
    h = head_lib.TokenHead(3, N_TOKENS, 192)
    depth = len(tiny.blocks)
    cfg = train.TrainConfig(
        trainable_blocks=depth, train_stem=True, layer_decay=0.85
    )
    groups = train.param_groups(tiny, h, cfg, fine_tune=True)
    stem = {id(p) for p in tiny.patch_embed.parameters()}
    stem_groups = [g for g in groups if {id(p) for p in g["params"]} == stem]
    assert len(stem_groups) == 1
    assert stem_groups[0]["lr"] == pytest.approx(cfg.encoder_lr * 0.85**depth)
    assert all(p.requires_grad for p in tiny.parameters() if id(p) in stem)
    assert all(p.requires_grad for b in tiny.blocks for p in b.parameters())
    plain = train.param_groups(tiny, h, train.TrainConfig(), fine_tune=True)
    assert not any(p.requires_grad for p in tiny.patch_embed.parameters())
    assert len(plain) == len(groups) - 1 - (
        depth - train.TrainConfig.trainable_blocks
    )


def _phys_head(n_physics=5, dropout=0.0):
    torch.manual_seed(0)
    return head_lib.TokenHead(
        3, N_TOKENS, 192, n_physics=n_physics, physics_dropout=dropout
    )


def test_physics_norm_values_and_round_trip():
    h = _phys_head(2)
    x = torch.tensor(
        [[0.0, 7.0], [1.0, 7.0], [3.0, 7.0], [7.0, 7.0], [float("nan"), 7.0]]
    )
    h.set_physics_norm(x)
    logs = torch.log1p(torch.tensor([0.0, 1.0, 3.0, 7.0]))
    q = torch.quantile(logs, torch.tensor([0.25, 0.5, 0.75]))
    torch.testing.assert_close(h.phys_center[0], q[1])
    torch.testing.assert_close(h.phys_scale[0], (q[2] - q[0]) / 1.349)
    assert h.phys_scale[1] == 1.0
    fresh = _phys_head(2)
    fresh.load_state_dict(h.state_dict())
    torch.testing.assert_close(fresh.phys_center, h.phys_center)
    torch.testing.assert_close(fresh.phys_scale, h.phys_scale)


def test_physics_wiring_mismatch_is_an_error():
    tok = torch.randn(2, N_TOKENS, 192)
    with pytest.raises(ValueError, match="physics"):
        _phys_head().eval()(tok)
    with pytest.raises(ValueError, match="physics"):
        head_lib.TokenHead(3, N_TOKENS, 192).eval()(tok, torch.zeros(2, 5))


def test_physics_token_changes_the_call_and_handles_missing_values():
    h = _phys_head().eval()
    tok = torch.randn(2, N_TOKENS, 192)
    with torch.no_grad():
        a = h(tok, torch.zeros(2, 5))
        assert not torch.allclose(a, h(tok, torch.full((2, 5), 3.0)))
        part = torch.tensor([[0.0, float("nan"), 0.0, 0.0, 0.0]] * 2)
        assert torch.isfinite(h(tok, part)).all()
        assert not torch.allclose(a, h(tok, part))


def test_no_features_and_training_dropout_give_the_missing_token():
    h = _phys_head(dropout=1.0)
    missing = h.phys_missing.expand(4, -1, -1)
    x = torch.full((4, 5), 2.0)
    h.train()
    torch.testing.assert_close(h._physics_token(x, 4), missing)
    h.eval()
    assert not torch.allclose(h._physics_token(x, 4), missing)
    nan = torch.full((4, 5), float("nan"))
    torch.testing.assert_close(h._physics_token(nan, 4), missing)


def test_training_step_reaches_the_physics_layers(tiny):
    tubes, lengths, labels = _tubes(4)
    phys = np.random.default_rng(0).normal(size=(4, 5)).astype(np.float32)
    ds = train.TubeDataset(
        tubes, lengths, labels, np.arange(4), True, physics=phys
    )
    assert len(ds[0]) == 3
    loader = torch.utils.data.DataLoader(ds, batch_size=2)
    h = _phys_head()
    h.set_physics_norm(torch.from_numpy(phys))
    before = h.phys[0].weight.detach().clone()
    cfg = train.TrainConfig(res=RES, accumulate=1, warmup_steps=1)
    state = train.make_state(tiny, h, cfg, fine_tune=False)
    _steps(tiny, h, loader, state, cfg, 1)
    assert not torch.equal(before, h.phys[0].weight)
    views = np.stack([augment.eval_view(t, 10).numpy() for t in tubes])
    p = infer.predict_proba(tiny, h, views, res=RES, physics=phys)
    assert p.shape == (4, 3) and np.allclose(p.sum(1), 1, atol=1e-4)


def test_physics_token_leaves_out_camera_tracker_and_place_proxies():
    from tvac.features import physics

    for c in (
        "hdf_month",
        "n_tracks_clip",
        "hdf_mass_med",
        "hdf_mass_p90",
        "hdf_mass_cv",
        "hdf_box_w_med",
        "hdf_box_h_med",
        "hdf_box_aspect_med",
        "hdf_t_abs_max_c",
        "hdf_ambient_c",
    ):
        assert c not in physics.TOKEN_COLUMNS
    for c in (
        "start_t",
        "hdf_hour_sin",
        "hdf_dt_max_med",
        "bw_med",
        "area_med",
    ):
        assert c in physics.TOKEN_COLUMNS
    assert len(physics.TOKEN_COLUMNS) == len(physics.PHYSICS_COLUMNS) - 10


@pytest.mark.parametrize(
    ("cuda", "mps", "macos14", "want"),
    [
        (True, True, True, "cuda"),
        (False, True, True, "mps"),
        (False, True, False, "cpu"),
        (False, False, True, "cpu"),
    ],
)
def test_default_device_prefers_cuda_then_mps(
    monkeypatch, cuda, mps, macos14, want
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(
        torch.backends.mps, "is_macos_or_newer", lambda *_: macos14
    )
    assert device_lib.default() == want


def test_tube_dataset_pickles_a_memmap_by_path(tmp_path):
    tubes, lengths, labels = _tubes(4)
    np.save(tmp_path / "tubes.npy", tubes)
    mm = np.load(tmp_path / "tubes.npy", mmap_mode="r")
    ds = train.TubeDataset(mm, lengths, labels, np.arange(4), False)
    blob = pickle.dumps(ds)
    assert len(blob) < tubes.nbytes // 10
    back = pickle.loads(blob)
    assert isinstance(back.tubes, np.memmap)
    np.testing.assert_array_equal(back.tubes, tubes)
    torch.testing.assert_close(back[2][0], ds[2][0])


def test_vjepa_patches_zero_arg_sdp_kernel_to_nullcontext(tiny):
    import contextlib

    ctx = torch.backends.cuda.sdp_kernel()
    assert isinstance(ctx, contextlib.nullcontext)
