import numpy as np
import pandas as pd

from tvac.fusion import physics_model


def test_predict_proba_has_a_column_for_every_class():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = np.where(x["a"] > 0, 2, 0)
    model = physics_model.PhysicsModel(n_seeds=1, n_jobs=1).fit(x, y)
    p = model.predict_proba(x, n_classes=3)
    assert p.shape == (200, 3)
    assert (p[:, 1] == 0).all()
    np.testing.assert_allclose(p.sum(1), 1)
    assert (p.argmax(1) == y).mean() > 0.95


def test_tuned_settings_and_columns():
    from tvac.features import physics
    from tvac.fusion import physics_model

    m = physics_model.PhysicsModel(n_seeds=1, params=physics_model.TUNED_PARAMS)
    assert m.models[0].get_params()["num_leaves"] == 31
    default = physics_model.PhysicsModel(n_seeds=1)
    assert default.models[0].get_params()["num_leaves"] == 63
    assert set(physics.NOT_IN_SIDE) <= set(physics.PHYSICS_COLUMNS)
    assert set(physics.NOT_IN_TOKEN) <= set(physics.PHYSICS_COLUMNS)
    assert len(physics.SIDE_COLUMNS) == len(physics.PHYSICS_COLUMNS) - 2
    assert "hdf_mass_med" in physics.SIDE_COLUMNS


def test_recorded_token_columns_round_trip_through_npz(tmp_path):
    from tvac.features import physics

    cols = np.array(physics.TOKEN_COLUMNS, dtype=str)
    np.savez(tmp_path / "token.npz", physics_columns=cols)
    np.savez(tmp_path / "old.npz", P=np.zeros(1))
    with np.load(tmp_path / "token.npz") as z:
        assert physics.recorded_token_columns(z) == physics.TOKEN_COLUMNS
    with np.load(tmp_path / "old.npz") as z:
        assert physics.recorded_token_columns(z) == ()


def test_feature_groups_cover_every_physics_column_once():
    from tvac.features import physics

    grouped = [c for cols in physics.FEATURE_GROUPS.values() for c in cols]
    assert sorted(grouped) == sorted(physics.PHYSICS_COLUMNS)
    ids = physics.group_ids(physics.TOKEN_COLUMNS)
    assert len(ids) == len(physics.TOKEN_COLUMNS)
    names = list(physics.FEATURE_GROUPS)
    assert names[ids[physics.TOKEN_COLUMNS.index("hdf_hour_sin")]] == "time"
    assert names[ids[physics.TOKEN_COLUMNS.index("area_med")]] == "shape"


def test_old_tracker_from_mass():
    from tvac.features import physics

    f = pd.DataFrame({"hdf_mass_med": [0.0, 1.0, 2.0, 28.0, np.nan]})
    assert physics.old_tracker(f).tolist() == [True, False, False, False, False]
