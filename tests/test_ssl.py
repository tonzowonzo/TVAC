"""Unit tests for v9 Pillar 1 ThermalJEPA SSL model and leak-free shards."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import torch

from tvac.data import ssl_shards
from tvac.models import ssl as ssl_lib


def _write_synthetic_shards(
    out_dir: pathlib.Path, n_shards: int = 3, per_shard: int = 5
) -> None:
    rng = np.random.default_rng(7)
    shards = []
    for i in range(n_shards):
        fname = f"shard_{i:05d}.npz"
        tubes = rng.integers(
            0, 256, size=(per_shard, 32, 3, 48, 48), dtype=np.uint8
        )
        np.savez_compressed(
            out_dir / fname,
            tubes=tubes,
            lengths=np.full(per_shard, 32, dtype=np.uint16),
            clip_ids=np.arange(
                i * per_shard, (i + 1) * per_shard, dtype=np.int64
            ),
            tags=np.full(per_shard, "unidentified"),
        )
        shards.append({"filename": fname, "n_tracks": per_shard})
    manifest = {
        "version": 1,
        "n_frames": 32,
        "side": 48,
        "channels": 3,
        "total_tracks": n_shards * per_shard,
        "shards": shards,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest))


def test_load_excluded_clip_ids_formats(tmp_path: pathlib.Path) -> None:
    jpath = tmp_path / "official.json"
    jpath.write_text(
        json.dumps({"train": [{"id": 1}], "test": [{"id": 10}, {"id": 20}]})
    )
    cpath = tmp_path / "dev.csv"
    cpath.write_text("clip,group\n30,1\n40,2\n")
    tpath = tmp_path / "extra.txt"
    tpath.write_text("50\n# comment\n60\n")

    ids = ssl_shards.load_excluded_clip_ids([jpath, cpath, tpath])
    assert ids == {10, 20, 30, 40, 50, 60}


def test_load_excluded_track_ids_formats(tmp_path: pathlib.Path) -> None:
    jpath = tmp_path / "test-tracks.json"
    jpath.write_text(
        json.dumps([{"track_id": 638787, "true": "possum"}, {"track_id": 99}])
    )
    cpath = tmp_path / "tracks.csv"
    cpath.write_text("track_id\n101\n202\n")
    assert ssl_shards.load_excluded_track_ids([jpath, cpath]) == {
        638787,
        99,
        101,
        202,
    }


def test_fingerprint_exclusion_firewall() -> None:
    rng = np.random.default_rng(0)
    bank = rng.standard_normal((5, 768)).astype(np.float32)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)

    # Identical or slightly perturbed fingerprint must be rejected.
    near = bank[2] + 0.01 * rng.standard_normal(768).astype(np.float32)
    near /= np.linalg.norm(near)
    assert ssl_shards.is_fingerprint_excluded(near, bank, corr_threshold=0.93)

    # Unrelated fingerprint must pass.
    other = rng.standard_normal(768).astype(np.float32)
    other /= np.linalg.norm(other)
    assert not ssl_shards.is_fingerprint_excluded(
        other, bank, corr_threshold=0.93
    )
    assert not ssl_shards.is_fingerprint_excluded(None, bank)


def test_shard_tube_dataset_streaming_and_lru(tmp_path: pathlib.Path) -> None:
    _write_synthetic_shards(tmp_path, n_shards=4, per_shard=3)
    ds = ssl_shards.ShardTubeDataset(tmp_path, max_cached_shards=2)
    assert len(ds) == 12

    for idx in (0, 3, 6, 9, -1):
        t = ds[idx]
        assert t.shape == (32, 3, 48, 48)
        assert t.dtype == torch.uint8
        assert len(ds._cache) <= 2

    # ShardShuffleSampler must visit every sample while loading each shard once.
    ds.shard_loads = 0
    ds._cache.clear()
    sampler = ssl_shards.ShardShuffleSampler(ds, window_shards=2, seed=0)
    seen = list(sampler)
    assert sorted(seen) == list(range(len(ds)))
    for idx in seen:
        _ = ds[idx]
    assert ds.shard_loads == 4


def test_thermal_jepa_forward_backward_ema_and_rank() -> None:
    torch.manual_seed(0)
    cfg = ssl_lib.SSL_CONFIGS["tiny"]
    model = ssl_lib.ThermalJEPA(
        cfg, context_loss_weight=0.25, sigreg_weight=0.1
    )
    x = torch.rand(4, 32, 3, 48, 48)

    out = model(x, mask_ratio=0.75, n_blocks=4)
    assert torch.isfinite(out.loss)
    assert torch.isfinite(out.pred_loss)
    assert torch.isfinite(out.context_loss)
    assert torch.isfinite(out.sigreg_loss)
    assert out.target_std > 0.1
    assert out.eff_rank > 1.0

    out.loss.backward()
    ctx_grads = [
        p.grad for p in model.context_encoder.parameters() if p.grad is not None
    ]
    pred_grads = [
        p.grad for p in model.predictor.parameters() if p.grad is not None
    ]
    tgt_grads = [
        p.grad for p in model.target_encoder.parameters() if p.grad is not None
    ]
    assert len(ctx_grads) > 0
    assert len(pred_grads) > 0
    assert len(tgt_grads) == 0

    # Perturb context encoder and verify EMA moves target toward it.
    with torch.no_grad():
        p_ctx = next(model.context_encoder.parameters())
        p_tgt = next(model.target_encoder.parameters())
        before = (p_ctx - p_tgt).abs().max().item()
        p_ctx.add_(1.0)
        dist_before = (p_ctx - p_tgt).abs().mean().item()
        model.update_ema(0.9)
        dist_after = (p_ctx - p_tgt).abs().mean().item()
        assert before == 0.0
        assert dist_after < dist_before

    # Collapsed vs. isotropic effective rank and SIGReg sanity check.
    collapsed = torch.ones(16, 32)
    iso = torch.randn(256, 32)
    assert ssl_lib.effective_rank(collapsed) == 1.0
    assert ssl_lib.effective_rank(iso) > 20.0
    assert float(ssl_lib.sigreg_loss(collapsed)) > float(
        ssl_lib.sigreg_loss(iso)
    )


def test_augment_thermal_tube_bounds_and_channels() -> None:
    torch.manual_seed(1)
    x = torch.full((4, 32, 3, 48, 48), 0.5)
    y = ssl_lib.augment_thermal_tube(
        x,
        flip_prob=0.5,
        shift_px=0,
        gain_jitter=0.15,
        offset_jitter=0.05,
        noise_std=0.02,
    )
    assert y.shape == x.shape
    assert float(y.min()) >= 0.0
    assert float(y.max()) <= 1.0
    # Channel 2 (motion diff) is untouched when shift_px=0.
    assert torch.allclose(y[:, :, 2], x[:, :, 2])


def test_evaluate_ssl_knn_ood_probe() -> None:
    torch.manual_seed(2)
    cfg = ssl_lib.SSL_CONFIGS["tiny"]
    enc = ssl_lib.ThermalViTEncoder(cfg)

    rng = np.random.default_rng(3)
    # ID tubes: bright center blob; OOD tubes: bright border ring.
    id_ref = np.zeros((12, 32, 3, 48, 48), dtype=np.uint8)
    id_ref[:, :, :, 16:32, 16:32] = rng.integers(
        180, 255, size=(12, 32, 3, 16, 16), dtype=np.uint8
    )
    id_eval = np.zeros((6, 32, 3, 48, 48), dtype=np.uint8)
    id_eval[:, :, :, 16:32, 16:32] = rng.integers(
        180, 255, size=(6, 32, 3, 16, 16), dtype=np.uint8
    )
    ood_eval = np.zeros((6, 32, 3, 48, 48), dtype=np.uint8)
    ood_eval[:, :, :, :8, :] = 230
    ood_eval[:, :, :, -8:, :] = 230

    auroc = ssl_lib.evaluate_ssl_knn_ood(
        enc, id_ref, id_eval, ood_eval, k=3, device="cpu", batch_size=4
    )
    assert 0.8 <= auroc <= 1.0


def test_patch_hw6_and_asymmetric_pair_and_isotropy() -> None:
    import dataclasses

    torch.manual_seed(4)
    cfg6 = dataclasses.replace(ssl_lib.SSL_CONFIGS["tiny"], patch_hw=6)
    assert cfg6.grid == 8
    assert cfg6.n_tokens == 1024
    model = ssl_lib.ThermalJEPA(cfg6)

    x = torch.rand(4, 32, 3, 48, 48)
    x_ctx, x_tgt = ssl_lib.augment_thermal_pair(x)
    # Channel 2 (warmth) is identical across geometrically aligned pair.
    assert torch.allclose(x_ctx[:, :, 2], x_tgt[:, :, 2])
    assert not torch.allclose(x_ctx[:, :, :2], x_tgt[:, :, :2])

    out = model(x_ctx, x_target=x_tgt, mask_ratio=0.75, n_blocks=4)
    assert torch.isfinite(out.loss)

    # Low-rank tokens must incur strictly higher isotropy_loss than full-rank.
    low_rank_tok = torch.randn(8, 16, 2) @ torch.randn(2, 32)
    full_rank_tok = torch.randn(8, 16, 32)
    assert float(
        ssl_lib.isotropy_loss(low_rank_tok, low_rank_tok.mean(dim=1))
    ) > float(ssl_lib.isotropy_loss(full_rank_tok, full_rank_tok.mean(dim=1)))
