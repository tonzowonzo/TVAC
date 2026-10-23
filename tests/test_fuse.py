import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from tvac.fusion import fuse

FP = 2


def test_fusion_params_round_trip_through_scores_json():
    params = fuse.FusionParams(0.9, 1.0, 0.5, 0.2)
    blob = json.dumps({"params": dataclasses.asdict(params)})
    assert fuse.FusionParams(**json.loads(blob)["params"]) == params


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
    tracks = pd.DataFrame({"clip": np.arange(40), "site": 0, "t": np.nan})
    params = fuse.tune(labels, p, p, tracks, np.zeros(3), FP)
    assert (params.w, params.clip_beta, params.visit_beta) == (1.0, 2.0, 1.0)
    assert params.tau == 0.0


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
