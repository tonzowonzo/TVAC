import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from tvac.fusion import fuse

FP = 2


def test_fusion_params_round_trip_through_scores_json():
    params = fuse.FusionParams(0.9, 1.0, 0.5, 0.2, demote=0.7)
    blob = json.dumps({"params": dataclasses.asdict(params)})
    assert fuse.FusionParams(**json.loads(blob)["params"]) == params
    published = {"w": 1.0, "clip_beta": 1.0, "visit_beta": 0.5, "tau": 0.1}
    old = fuse.FusionParams(**published)
    assert (old.demote, old.trust) == (0.0, 2.0)


def test_demote_moves_low_confidence_rare_calls_to_the_best_other_class():
    p = np.array(
        [
            [0.3, 0.1, 0.6],  # rare class at 0.6: moves to class 0
            [0.05, 0.05, 0.9],  # confident rare call: stays
            [0.6, 0.3, 0.1],  # low confidence but not a rare class: stays
        ]
    )
    tracks = pd.DataFrame({"clip": [1, 2, 3], "site": 0, "t": np.nan})
    off = fuse.FusionParams(1.0, 0.0, 0.0)
    on = fuse.FusionParams(1.0, 0.0, 0.0, demote=0.8)
    prior = np.zeros(3)
    assert fuse.predict(off, p, p, tracks, prior, FP, (2,)).tolist() == [
        2,
        2,
        0,
    ]
    assert fuse.predict(on, p, p, tracks, prior, FP, (2,)).tolist() == [0, 2, 0]
    assert fuse.predict(on, p, p, tracks, prior, FP).tolist() == [2, 2, 0]


def test_demote_judges_a_pooled_call_by_the_tracks_own_probability():
    # the own call is class 0 at 0.85; pooling with two confident class-1
    # clip-mates makes it class 1, which the track itself puts at 0.1
    strong = [0.01, 0.98, 0.01]
    p = np.array([[0.85, 0.1, 0.05], strong, strong])
    tracks = pd.DataFrame({"clip": [1, 1, 1], "site": 0, "t": np.nan})
    pooled = fuse.FusionParams(1.0, 2.0, 0.0)
    on = fuse.FusionParams(1.0, 2.0, 0.0, demote=0.5)
    prior = np.zeros(3)
    assert fuse.predict(pooled, p, p, tracks, prior, FP, (1,)).tolist() == [
        1,
        1,
        1,
    ]
    assert fuse.predict(on, p, p, tracks, prior, FP, (1,)).tolist() == [0, 1, 1]


def test_tune_picks_demotion_by_f1_and_leaves_it_off_when_it_costs():
    # true class 0 tracks the model calls the rare class 2 at ~0.6; true class
    # 2 tracks called at 0.9: demotion fixes the former, keeps the latter
    rng = np.random.default_rng(1)
    over = np.array([[0.35, 0.05, 0.6]] * 60)
    sure = np.array([[0.05, 0.05, 0.9]] * 60)
    right0 = np.array([[0.9, 0.05, 0.05]] * 60)
    right1 = np.array([[0.05, 0.9, 0.05]] * 60)
    p = np.concatenate([over, sure, right0, right1]) + rng.uniform(
        0, 1e-3, (240, 3)
    )
    p /= p.sum(1, keepdims=True)
    labels = np.array([0] * 60 + [2] * 60 + [0] * 60 + [1] * 60)
    tracks = pd.DataFrame({"clip": np.arange(240), "site": 1, "t": np.nan})
    params = fuse.tune(
        labels, p, p, tracks, np.zeros(3), FP, w_grid=(1.0,), demoted=(2,)
    )
    assert 0.6 < params.demote <= 0.8
    pred = fuse.predict(params, p, p, tracks, np.zeros(3), FP, (2,))
    assert (pred == labels).all()
    # with the over-calls truly class 2, demotion only costs recall
    honest = labels.copy()
    honest[:60] = 2
    params = fuse.tune(
        honest, p, p, tracks, np.zeros(3), FP, w_grid=(1.0,), demoted=(2,)
    )
    assert params.demote == 0.0
    no_set = fuse.tune(labels, p, p, tracks, np.zeros(3), FP, w_grid=(1.0,))
    assert no_set.demote == 0.0
    no_grid = fuse.tune(
        labels, p, p, tracks, np.zeros(3), FP, w_grid=(1.0,), demote_grid=()
    )
    assert no_grid.demote == 0.0


def test_fuse_weight_one_is_vjepa_only():
    pv = np.array([[0.7, 0.2, 0.1]])
    pg = np.array([[0.1, 0.1, 0.8]])
    np.testing.assert_allclose(np.exp(fuse.fuse(1.0, pv, pg)), pv, atol=1e-5)


def test_tune_finds_the_prior_correction_for_a_biased_model():
    rng = np.random.default_rng(0)
    n = 3000
    labels = rng.integers(0, 3, n)
    logits = rng.normal(0, 1, (n, 3))
    logits[np.arange(n), labels] += 1.5
    logits[:, 0] += 1.0
    p = np.exp(fuse.pooling.log_softmax(logits))
    tracks = pd.DataFrame({"clip": np.arange(n), "site": 0, "t": np.nan})
    prior = np.log(np.array([0.6, 0.2, 0.2]))
    params = fuse.tune(labels, p, p, tracks, prior, FP)
    assert params.tau > 0.5
    pred = fuse.predict(params, p, p, tracks, prior, FP)
    base = fuse.predict(fuse.FusionParams(1.0, 0, 0), p, p, tracks, prior, FP)

    def recall(q):
        return np.mean([(q[labels == c] == c).mean() for c in range(3)])

    assert recall(pred) > recall(base) + 0.02


def test_tune_breaks_ties_towards_the_largest_settings():
    p = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05]] * 20)
    labels = np.array([0, 1] * 20)
    t = np.arange(40) * 1e5
    tracks = pd.DataFrame({"clip": np.arange(40), "site": 0, "t": t})
    params = fuse.tune(labels, p, p, tracks, np.zeros(3), FP)
    assert (params.w, params.clip_beta, params.visit_beta) == (1.0, 2.0, 1.0)
    assert params.tau == 0.0
    assert params.trust == 2.0


def test_tune_leaves_visit_smoothing_off_without_times():
    p = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05]] * 20)
    labels = np.array([0, 1] * 20)
    tracks = pd.DataFrame({"clip": np.arange(40), "site": 0, "t": np.nan})
    params = fuse.tune(labels, p, p, tracks, np.zeros(3), FP)
    assert params.visit_beta == 0.0 and params.clip_beta == 2.0


def test_predict_trust_keeps_a_confident_own_call_from_pooling():
    p = np.array([[0.95, 0.025, 0.025], [0.05, 0.9, 0.05], [0.05, 0.9, 0.05]])
    tracks = pd.DataFrame({"clip": [1, 1, 1], "site": 0, "t": np.nan})
    pooled = fuse.FusionParams(1.0, 2.0, 0.0)
    gated = fuse.FusionParams(1.0, 2.0, 0.0, trust=0.9)
    assert fuse.predict(pooled, p, p, tracks, np.zeros(3), FP).tolist() == [
        1,
        1,
        1,
    ]
    assert fuse.predict(gated, p, p, tracks, np.zeros(3), FP).tolist() == [
        0,
        1,
        1,
    ]


def test_tune_turns_the_gate_on_when_pooling_breaks_confident_minorities():
    # clips A: a confident class-0 track with two very confident class-1 tracks
    # clips B: a wrong, unsure class-1 track that pooling with its clip fixes
    strong = [0.001, 0.998, 0.001]
    a = [[0.92, 0.04, 0.04], strong, strong]
    b = [[0.5, 0.45, 0.05], strong, strong]
    p = np.array(a * 40 + b * 40)
    labels = np.array([0, 1, 1] * 40 + [1, 1, 1] * 40)
    tracks = pd.DataFrame(
        {"clip": np.repeat(np.arange(80), 3), "site": 0, "t": np.nan}
    )
    params = fuse.tune(labels, p, p, tracks, np.zeros(3), FP, w_grid=(1.0,))
    assert params.clip_beta > 0
    assert params.trust <= 0.92  # the 0.92 track must be gated
    off = fuse.tune(
        labels, p, p, tracks, np.zeros(3), FP, w_grid=(1.0,), trust_grid=(2.0,)
    )
    assert off.trust == 2.0 and off.clip_beta == 0.0
    pred = fuse.predict(params, p, p, tracks, np.zeros(3), FP)
    assert (pred == labels).all()


def test_log_prior():
    np.testing.assert_allclose(
        np.exp(fuse.log_prior(np.array([0, 0, 1, 2]), 3)), [0.5, 0.25, 0.25]
    )
    with pytest.raises(ValueError, match="without training"):
        fuse.log_prior(np.array([0, 0, 1, 1]), 3)


def test_tune_needs_a_class_with_enough_tracks():
    p = np.full((10, 3), 1 / 3)
    tracks = pd.DataFrame({"clip": np.arange(10), "site": 0, "t": np.nan})
    with pytest.raises(ValueError, match="at least 20"):
        fuse.tune(np.arange(10) % 3, p, p, tracks, np.zeros(3), FP)


def test_tune_scores_the_given_classes_regardless_of_min_tracks():
    labels = np.array([0, 0, 1, 1])
    p = np.full((4, 3), 0.1)
    p[np.arange(4), [0, 0, 1, 1]] = 0.8
    tracks = pd.DataFrame({"clip": np.arange(4), "site": 1, "t": np.nan})
    prior = np.zeros(3)
    with pytest.raises(ValueError, match="tuning class"):
        fuse.tune(labels, p, p, tracks, prior, 2, min_tracks=5, w_grid=(1.0,))
    fuse.tune(
        labels,
        p,
        p,
        tracks,
        prior,
        2,
        min_tracks=5,
        w_grid=(1.0,),
        classes=[0, 1],
    )


def test_tune_objective_f1_allows_negative_tau_and_validates_objective():
    rng = np.random.default_rng(3)
    counts = np.array([800, 100, 100])
    labels = np.repeat(np.arange(3), counts)
    prior = np.log(counts / counts.sum())
    # Simulate logit-adjusted training where logits already subtract log(prior):
    # true Bayes posterior = class_signal + log(prior), so subtracting tau*prior
    # with tau = -1 restores precision on uncertain tracks without hurting F1.
    logits = rng.normal(0, 1.1, (len(labels), 3)) - prior
    logits[np.arange(len(labels)), labels] += 2.1
    p = np.exp(fuse.pooling.log_softmax(logits))
    tracks = pd.DataFrame(
        {"clip": np.arange(len(labels)), "site": 0, "t": np.nan}
    )

    f1_params = fuse.tune(
        labels, p, p, tracks, prior, FP, w_grid=(1.0,), objective="f1"
    )
    assert f1_params.tau < 0
    rec_params = fuse.tune(
        labels, p, p, tracks, prior, FP, w_grid=(1.0,), objective="recall"
    )
    assert rec_params.tau >= 0

    def macro_f1(pred: np.ndarray) -> float:
        f1s = []
        for c in range(3):
            tp = int(((pred == c) & (labels == c)).sum())
            denom = int((pred == c).sum() + (labels == c).sum())
            f1s.append(2 * tp / denom if denom else 0.0)
        return float(np.mean(f1s))

    p_f1 = fuse.predict(f1_params, p, p, tracks, prior, FP)
    p_rec = fuse.predict(rec_params, p, p, tracks, prior, FP)
    assert macro_f1(p_f1) > macro_f1(p_rec) + 0.02

    # Flat prior keeps tau at 0.0 under objective="f1".
    eq = fuse.tune(
        np.array([0, 1] * 25),
        np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05]] * 25),
        np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05]] * 25),
        pd.DataFrame({"clip": np.arange(50), "site": 0, "t": np.nan}),
        np.zeros(3),
        FP,
        w_grid=(1.0,),
        objective="f1",
    )
    assert eq.tau == 0.0

    with pytest.raises(ValueError, match="unknown objective"):
        fuse.tune(labels, p, p, tracks, prior, FP, objective="bogus")
