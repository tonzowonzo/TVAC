import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from tvac.tracking import animalness
from tvac.tracking import fullframe


@pytest.mark.parametrize(
    ("box", "rows", "cols"),
    [
        ((0, 0, 160, 120), (0, 18), (0, 24)),
        ((80, 60, 80, 60), (9, 10), (12, 13)),
        ((10, 10, 17, 17), (1, 3), (1, 3)),
        ((160, 125, 165, 130), (17, 18), (23, 24)),
        ((-8, -6, -2, -1), (0, 1), (0, 1)),
    ],
)
def test_box_cells(box, rows, cols):
    r, c = fullframe.box_cells(*box)
    assert (r.start, r.stop) == rows
    assert (c.start, c.stop) == cols


def test_track_trajectory_pools_box_cells_per_tubelet():
    tokens = torch.zeros(4, fullframe.GRID_H, fullframe.GRID_W, 2)
    tokens[1, 1:3, 1:3, 0] = 1.0
    tokens[2, 1:3, 1:3, 0] = 3.0
    regions = np.array(
        [[10, 10, 17, 17, f, 1, 0] for f in (-2, 2, 3, 4, 9)], np.int64
    )
    steps, feats = fullframe.track_trajectory(tokens, regions, n_frames=8)
    assert steps.tolist() == [1, 2]
    np.testing.assert_allclose(feats[:, 0], [1.0, 3.0])


def test_frames_to_input_is_delta_t_scale():
    th = np.full((2, 120, 160), 29000, np.uint16)
    th[:, 0, 0] = 29000 + 1400
    x = fullframe.frames_to_input(th, 100.0)
    assert x[0, 0, 0] == pytest.approx(1.0)
    assert x[0, 5, 5] == pytest.approx(2 / 16)


def test_out_of_fold_probe_separates_animals_and_scores_unlabelled():
    rng = np.random.default_rng(0)
    y = (rng.random(600) < 0.5).astype(int)
    x = rng.normal(0, 1, (600, 8))
    x[:, 0] += 2.5 * y
    targets = y.copy()
    targets[:50] = -1
    groups = rng.integers(0, 10, 600)
    p = animalness.out_of_fold(x, targets, groups)
    assert np.isfinite(p).all()
    assert roc_auc_score(y[50:], p[50:]) > 0.9
    assert roc_auc_score(y[:50], p[:50]) > 0.9


def test_out_of_fold_does_not_learn_group_shortcuts():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(20), 40)
    group_label = rng.random(20) < 0.5
    y = group_label[groups].astype(int)
    x = np.eye(20)[groups] + rng.normal(0, 0.01, (800, 20))
    p = animalness.out_of_fold(x, y, groups)
    assert roc_auc_score(y, p) < 0.75


def test_piece_animalness_uses_only_its_frames():
    traj = [(np.array([0, 1, 2, 3, 4]), np.array([0.9, 0.9, 0.1, 0.1, np.nan]))]
    assert animalness.piece_animalness(0, 3, traj) == pytest.approx(0.9)
    assert animalness.piece_animalness(4, 9, traj) == pytest.approx(0.1)
    assert np.isnan(animalness.piece_animalness(20, 30, traj))
