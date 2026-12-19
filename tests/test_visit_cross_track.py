"""Unit tests for TVAC v9.2 causal visit-level cross-clip transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from tvac.fusion import visit_cross_track as vct


def _sample_phys(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "start_t": np.linspace(0.0, 5.0, n),
            "duration": np.full(n, 2.5),
            "x_mean": np.full(n, 0.5),
            "y_mean": np.full(n, 0.4),
            "x_range": np.full(n, 12.0),
            "y_range": np.full(n, 8.0),
            "n_points": np.full(n, 20),
        }
    )


def test_parse_timestamps_and_assign_visits():
    paths = [
        "camA-20250101-120000-001.cptv",
        "camA-20250101-120300-002.cptv",  # +180s -> same 300s visit
        "camA-20250101-121500-003.cptv",  # +720s -> new visit
        "camB-20250101-120100-004.cptv",  # different camera -> new visit
    ]
    ts = vct.parse_clip_timestamps(paths)
    assert (ts > 0).all()
    assert ts[1] - ts[0] == 180
    devs = np.array(["camA", "camA", "camA", "camB"])
    clips = np.array([1, 2, 3, 4])
    vid, rel = vct.assign_visits(devs, clips, ts, window_sec=300)
    assert vid[0] == vid[1]
    assert vid[2] != vid[1]
    assert vid[3] != vid[0]
    assert np.isclose(rel[0], 0.0)
    assert np.isclose(rel[1], 3.0)


def test_strict_causal_invariance_no_future_leakage():
    """Mutating future clips must produce ZERO change on earlier clips."""
    torch.manual_seed(7)
    model = vct.CausalVisitTransformer(
        n_classes=19, d_model=32, nhead=4, n_layers=2, dropout=0.0
    ).eval()
    # Non-zero output head so attention actually changes outputs.
    with torch.no_grad():
        model.out_proj.weight.normal_(0.0, 0.2)
        model.out_proj.bias.normal_(0.0, 0.1)

    rng = np.random.default_rng(1)
    probs_a = rng.dirichlet(np.ones(19), size=6)
    probs_b = probs_a.copy()
    # Radically alter clip 3 (tracks 4, 5 at t=240s).
    probs_b[4:] = rng.dirichlet(np.ones(19) * 0.1, size=2)

    devs = np.array(["cam1"] * 6)
    clips = np.array([10, 10, 20, 20, 30, 30])
    ts = np.array([1000, 1000, 1120, 1120, 1240, 1240], dtype=np.int64)
    phys = _sample_phys(6)

    out_a = vct.apply_visit_cross_track(
        probs_a,
        devs,
        clips,
        ts,
        model,
        physics_df=phys,
        window_sec=300,
        causal=True,
    )
    out_b = vct.apply_visit_cross_track(
        probs_b,
        devs,
        clips,
        ts,
        model,
        physics_df=phys,
        window_sec=300,
        causal=True,
    )

    # Clips 1 & 2 (rows 0..3) MUST stay identical despite future mutation!
    assert np.allclose(out_a[:4], out_b[:4], atol=1e-6)
    # Clip 3 (rows 4..5) must differ.
    assert not np.allclose(out_a[4:], out_b[4:], atol=1e-3)


def test_ring_buffer_matches_batch_causal_and_evicts_expired():
    torch.manual_seed(11)
    model = vct.CausalVisitTransformer(
        n_classes=19, d_model=32, nhead=4, n_layers=2, dropout=0.0
    ).eval()
    with torch.no_grad():
        model.out_proj.weight.normal_(0.0, 0.15)

    rng = np.random.default_rng(2)
    p1 = rng.dirichlet(np.ones(19), size=2)
    p2 = rng.dirichlet(np.ones(19), size=2)
    p3 = rng.dirichlet(np.ones(19), size=2)  # >300s later -> starts fresh visit
    phys_all = _sample_phys(6)

    probs = np.vstack([p1, p2, p3])
    devs = np.array(["cam1"] * 6)
    clips = np.array([1, 1, 2, 2, 3, 3])
    ts = np.array([1000, 1000, 1180, 1180, 2000, 2000], dtype=np.int64)

    batch_out = vct.apply_visit_cross_track(
        probs,
        devs,
        clips,
        ts,
        model,
        physics_df=phys_all,
        window_sec=300,
        causal=True,
        blend_alpha=0.60,
    )

    buf = vct.VisitRingBuffer(
        model, window_sec=300, blend_alpha=0.60, max_tracks=64
    )
    s1 = buf.step(p1, 1000, physics_df=phys_all.iloc[0:2])
    s2 = buf.step(p2, 1180, physics_df=phys_all.iloc[2:4])
    s3 = buf.step(p3, 2000, physics_df=phys_all.iloc[4:6])

    assert np.allclose(s1, batch_out[0:2], atol=1e-5)
    assert np.allclose(s2, batch_out[2:4], atol=1e-5)
    assert np.allclose(s3, batch_out[4:6], atol=1e-5)


def test_checkpoint_roundtrip_pt_and_safetensors(tmp_path):
    model = vct.CausalVisitTransformer(
        n_classes=19, d_model=32, nhead=4, n_layers=2, dropout=0.0
    ).eval()
    pt_path = tmp_path / "vct.pt"
    st_path = tmp_path / "vct.safetensors"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_classes": 19,
            "n_geo": vct.N_VISIT_GEO,
            "d_model": 32,
            "nhead": 4,
            "n_layers": 2,
        },
        pt_path,
    )
    save_file(model.state_dict(), str(st_path))

    m_pt = vct.load_visit_cross_track(pt_path, device="cpu")
    m_st = vct.load_visit_cross_track(st_path, device="cpu")
    rng = np.random.default_rng(3)
    probs = rng.dirichlet(np.ones(19), size=3)
    devs = np.array(["c1", "c1", "c1"])
    clips = np.array([1, 2, 2])
    ts = np.array([100, 160, 160], dtype=np.int64)
    o1 = vct.apply_visit_cross_track(probs, devs, clips, ts, m_pt)
    o2 = vct.apply_visit_cross_track(probs, devs, clips, ts, m_st)
    # Zero-init output projection starts as identity.
    assert np.allclose(o1, probs, atol=1e-5)
    assert np.allclose(o1, o2, atol=1e-6)


def test_corrupt_visit_logp_keeps_clean_anchor_and_updates_entropy():
    rng = np.random.default_rng(7)
    logp = rng.normal(0.0, 2.0, size=(4, 19)).astype(np.float32)
    logp -= logp.mean(axis=-1, keepdims=True)
    geo = np.zeros((4, vct.N_VISIT_GEO), dtype=np.float32)

    # Single-track sequence is never corrupted.
    lp1, g1 = vct.corrupt_visit_logp(
        logp[:1], geo[:1], corrupt_prob=0.99, noise_std=0.75, rng=rng
    )
    assert np.array_equal(lp1, logp[:1])
    assert np.array_equal(g1, geo[:1])

    # Even at corrupt_prob=0.999, at least one anchor track stays untouched.
    lp_c, g_c = vct.corrupt_visit_logp(
        logp, geo, corrupt_prob=0.999, noise_std=0.75, rng=rng
    )
    unchanged = [np.allclose(lp_c[i], logp[i]) for i in range(4)]
    assert sum(unchanged) >= 1
    assert sum(unchanged) < 4
    # Corrupted rows stay zero-mean and have valid normalized entropy in (0, 1].
    assert np.allclose(lp_c.mean(axis=-1), 0.0, atol=1e-5)
    for i, is_clean in enumerate(unchanged):
        if not is_clean:
            assert 0.0 < g_c[i, 7] <= 1.0


def test_pool_visit_ood_scores_is_strictly_causal():
    scores = np.array([1.0, 5.0, 9.0, 2.0], dtype=np.float64)
    devs = np.array(["camA", "camA", "camA", "camB"])
    clips = np.array([10, 11, 12, 20])
    ts = np.array([1000, 1120, 1500, 1000], dtype=np.int64)

    pooled = vct.pool_visit_ood_scores(
        scores, devs, clips, ts, window_sec=300, half_life_sec=120.0
    )
    # Clip 10 cannot see future clip 11; clip 12 is >300s after clip 11.
    assert np.isclose(pooled[0], 1.0)
    # Clip 11 sees clip 11 (w=1.0) + clip 10 (dt=120s -> w=0.5): (5 + 0.5)/1.5
    assert np.isclose(pooled[1], (5.0 + 0.5 * 1.0) / 1.5, atol=1e-6)
    assert np.isclose(pooled[2], 9.0)
    # Different camera never mixes.
    assert np.isclose(pooled[3], 2.0)
