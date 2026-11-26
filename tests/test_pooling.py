import numpy as np
import pandas as pd
import pytest

from tvac.fusion import pooling

FP = 2


def _logp(rows):
    return np.log(np.array(rows, dtype=float))


def test_clip_pool_moves_animal_tracks_towards_their_clip_mates():
    logp = _logp([[0.6, 0.3, 0.1], [0.4, 0.5, 0.1], [0.1, 0.1, 0.8]])
    tracks = pd.DataFrame({"clip": [1, 1, 1]})
    out = pooling.clip_pool(logp, tracks, beta=1.0, fp_class=FP)
    assert out[1].argmax() == 0
    expected = pooling.log_softmax((logp[1] + logp[0])[None])[0]
    np.testing.assert_allclose(out[1], expected)
    np.testing.assert_allclose(out[2], logp[2])


def test_clip_pool_leaves_single_track_clips_alone():
    logp = _logp([[0.6, 0.3, 0.1], [0.4, 0.5, 0.1]])
    out = pooling.clip_pool(logp, pd.DataFrame({"clip": [1, 2]}), 1.0, FP)
    np.testing.assert_allclose(out, logp)


@pytest.mark.parametrize(
    ("other_site", "other_t", "pulled"),
    [
        (7, 100.0, True),
        (7, 301.0, False),
        (8, 100.0, False),
        (7, np.nan, False),
    ],
)
def test_visit_smooth_uses_same_site_clips_within_window(
    other_site, other_t, pulled
):
    logp = _logp([[0.45, 0.55, 0.0001], [0.9, 0.05, 0.05]])
    tracks = pd.DataFrame(
        {"clip": [1, 2], "site": [7, other_site], "t": [0.0, other_t]}
    )
    out = pooling.visit_smooth(logp, tracks, beta=1.0, fp_class=FP)
    assert bool(out[0].argmax() == 0) == pulled


def test_visit_window_is_inclusive():
    logp = _logp([[0.45, 0.55, 0.0001], [0.9, 0.05, 0.05]])
    tracks = pd.DataFrame({"clip": [1, 2], "site": [7, 7], "t": [0.0, 300.0]})
    out = pooling.visit_smooth(logp, tracks, beta=1.0, fp_class=FP)
    assert out[0].argmax() == 0


def test_false_positive_neighbour_still_contributes_to_visit_mean():
    logp = _logp([[0.5, 0.45, 0.05], [0.01, 0.01, 0.98]])
    tracks = pd.DataFrame({"clip": [1, 2], "site": [7, 7], "t": [0.0, 10.0]})
    out = pooling.visit_smooth(logp, tracks, beta=1.0, fp_class=FP)
    assert out[0].argmax() == FP
    np.testing.assert_allclose(out[1], pooling.log_softmax(logp[1:2])[0])


def test_non_finite_log_probabilities_are_rejected():
    logp = _logp([[0.6, 0.3, 0.1], [0.4, 0.5, 0.1]])
    logp[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        pooling.clip_pool(logp, pd.DataFrame({"clip": [1, 1]}), 1.0, FP)


def test_clip_pool_and_visit_smooth_match_reference_on_random_data():
    rng = np.random.default_rng(7)
    n_clips = 40
    clip_sites = rng.integers(0, 3, n_clips)
    clip_times = rng.choice([0.0, 100.0, 300.0, 400.0, 900.0, np.nan], n_clips)
    clips = rng.integers(0, n_clips, 120)
    tracks = pd.DataFrame(
        {"clip": clips, "site": clip_sites[clips], "t": clip_times[clips]}
    )
    logp = pooling.log_softmax(rng.normal(size=(len(tracks), 5)))

    # Brute-force clip_pool reference.
    ref_clip = logp.copy()
    pred = logp.argmax(1)
    for idx in tracks.groupby("clip").indices.values():
        if len(idx) < 2:
            continue
        for i in idx:
            others = [j for j in idx if j != i and pred[j] != FP]
            if others and pred[i] != FP:
                ref_clip[i] = logp[i] + 0.7 * logp[others].mean(0)
    np.testing.assert_allclose(
        pooling.clip_pool(logp, tracks, 0.7, FP), pooling.log_softmax(ref_clip)
    )

    # Brute-force visit_smooth reference.
    ref_visit = logp.copy()
    timed = tracks.assign(i=np.arange(len(tracks))).dropna(subset=["t"])
    by_clip = timed.groupby("clip")
    clip_idx = {c: g["i"].to_numpy() for c, g in by_clip}
    clip_mean = {c: logp[i].mean(0) for c, i in clip_idx.items()}
    clip_info = by_clip[["t", "site"]].first()
    for _, g in clip_info.groupby("site"):
        cs, ts = g.index.to_numpy(), g["t"].to_numpy()
        for c, t in zip(cs, ts, strict=True):
            near = cs[(np.abs(ts - t) <= 300.0) & (cs != c)]
            if not len(near):
                continue
            m = np.mean([clip_mean[n] for n in near], 0)
            for i in clip_idx[c]:
                if pred[i] != FP:
                    ref_visit[i] = logp[i] + 0.5 * m
    np.testing.assert_allclose(
        pooling.visit_smooth(logp, tracks, 0.5, FP, window_s=300.0),
        pooling.log_softmax(ref_visit),
    )
