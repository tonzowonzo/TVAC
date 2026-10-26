import numpy as np
import pandas as pd

from tvac.data import devsplit


def _frame(rng, offset=0.0):
    return (rng.normal(size=(120, 160)) * 50 + 30000 + offset).astype(np.uint16)


def test_fingerprint_is_unit_length_and_ignores_an_offset():
    rng = np.random.default_rng(0)
    a, b = _frame(rng), _frame(rng)
    fp = devsplit.fingerprint(a, b)
    assert fp.shape == (32 * 24,)
    assert abs(float(np.linalg.norm(fp)) - 1) < 1e-5
    shifted = devsplit.fingerprint(a + 200, b + 200)
    assert float(fp @ shifted) > 0.999
    flat = np.full((120, 160), 30000, np.uint16)
    assert devsplit.fingerprint(flat, flat) is None


def _unit(rng, n, d=8):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_camera_groups_link_by_fingerprint_site_and_visit_time():
    rng = np.random.default_rng(1)
    fp = _unit(rng, 7)
    fp[1] = fp[0]
    sites = np.array([0, 0, 5, 5, 0, 0, 7])
    starts = np.array([0.0, 1e6, 0.0, 9e6, 5e6, 5e6 + 299, 5e6 + 100])
    g = devsplit.camera_groups(fp, sites, starts, corr=0.99, window_s=300)
    assert g[0] == g[1]  # same background
    assert g[2] == g[3]  # same named site, far apart in time
    assert g[4] == g[5]  # location-less, 299 s apart
    assert g[6] != g[4]  # named sites are not linked by time
    assert len({g[0], g[2], g[4], g[6]}) == 4


def test_camera_groups_do_not_time_link_beyond_the_window_or_without_time():
    rng = np.random.default_rng(2)
    fp = _unit(rng, 3)
    g = devsplit.camera_groups(
        fp, np.zeros(3, int), np.array([0.0, 301.0, np.nan]), corr=0.99
    )
    assert len(set(g)) == 3


def test_assign_halves_balances_columns_and_keeps_forced_groups_in_dev():
    rng = np.random.default_rng(3)
    counts = pd.DataFrame(
        rng.integers(0, 20, size=(60, 3)), columns=["a", "b", "_site0"]
    )
    side, err = devsplit.assign_halves(counts, {"_site0": 3.0}, 20, [0, 1])
    assert side[0] == side[1] == 0
    dev = counts[[side[g] == 0 for g in counts.index]].sum()
    share = dev / counts.sum()
    assert (abs(share - 0.5) < 0.05).all()
    assert err < 0.05
    again, _ = devsplit.assign_halves(counts, {"_site0": 3.0}, 20, [0, 1])
    assert again == side
