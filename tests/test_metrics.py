import numpy as np
import pytest

from tvac.evaluation import metrics


def test_macro_scores_count_false_calls():
    y = np.array([0, 0, 1, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0, 0])
    precision, recall, f1 = metrics.macro_scores(y, p)
    assert precision == pytest.approx((1 / 3 + 2 / 3 + 0) / 3)
    assert recall == pytest.approx(metrics.mean_recall(y, p))
    assert f1 == pytest.approx(
        (2 * (1 / 3 * 1 / 2) / (1 / 3 + 1 / 2) + 2 / 3) / 3
    )
    assert metrics.macro_scores(y, p, classes=[1, 5]) == pytest.approx(
        (2 / 3, 2 / 3, 2 / 3)
    )


def test_mean_recall():
    y = np.array([0, 0, 1, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0, 0])
    assert metrics.mean_recall(y, p) == pytest.approx((0.5 + 2 / 3 + 0) / 3)
    assert metrics.mean_recall(y, p, min_n=2) == pytest.approx(
        (0.5 + 2 / 3) / 2
    )
    assert metrics.mean_recall(y, p, classes=[1, 5]) == pytest.approx(2 / 3)


def test_fold_insect_scores_as_false_positive():
    insect, fp = 7, 4
    y = np.array([fp, fp, fp, 1])
    p = np.array([fp, insect, 1, insect])
    folded = metrics.fold_insect(p, insect, fp)
    assert folded.tolist() == [fp, fp, 1, fp]
    assert p[1] == insect
    assert metrics.mean_recall(y, p, classes=[fp]) == pytest.approx(1 / 3)
    assert metrics.mean_recall(y, folded, classes=[fp]) == pytest.approx(2 / 3)
    assert metrics.mean_recall(y, folded, classes=[1]) == 0


def test_cacophony_published_means():
    assert metrics.cacophony_mean() == pytest.approx(71.1, abs=0.05)
    assert metrics.cacophony_mean(best_case=True) == pytest.approx(
        75.5, abs=0.05
    )


def test_site_bootstrap_draws_whole_sites():
    sites = np.array([1, 1, 2, 3, 3, 3])
    for idx in metrics.site_bootstrap(sites, n=20):
        drawn = sites[idx]
        for s in np.unique(drawn):
            assert (drawn == s).sum() % (sites == s).sum() == 0


def test_interval_is_the_central_95_percent_ignoring_nan_resamples():
    resamples = [np.array([i]) for i in range(101)]
    assert metrics.interval(lambda i: float(i[0]), resamples) == pytest.approx(
        (2.5, 97.5)
    )
    lo, hi = metrics.interval(
        lambda i: float("nan") if i[0] > 50 else float(i[0]), resamples
    )
    assert (lo, hi) == pytest.approx((1.25, 48.75))


def test_metrics_handle_empty_and_negative_predictions():
    empty = np.array([], dtype=int)
    assert np.isnan(metrics.mean_recall(empty, empty))
    assert all(np.isnan(v) for v in metrics.macro_scores(empty, empty))
    y = np.array([0, 0, 1, 1])
    p = np.array([-1, 0, -1, 1])
    assert metrics.mean_recall(y, p) == pytest.approx(0.5)
    assert metrics.macro_scores(y, p) == pytest.approx((1.0, 0.5, 2 / 3))
