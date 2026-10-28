"""Checks of scripts/train.py's phase guard."""

import argparse
import importlib.util
import pathlib

import numpy as np

SCRIPT = pathlib.Path(__file__).parent.parent / "scripts" / "train.py"


def _script():
    spec = importlib.util.spec_from_file_location("train_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_records_from_another_token_recipe_are_refused(tmp_path):
    script = _script()
    np.savez(
        tmp_path / "v5.npz",
        physics_dropout=0.4,
        physics_group_dropout=0.15,
        balance_era=True,
    )
    assert script.changed_fixed_settings(np.load(tmp_path / "v5.npz")) == [
        "physics_dropout=0.4",
        "physics_group_dropout=0.15",
        "balance_era=True",
    ]
    np.savez(
        tmp_path / "v6.npz",
        physics_dropout=0.2,
        physics_group_dropout=0.0,
        balance_era=False,
    )
    np.savez(tmp_path / "v3.npz", labels="hdf5")
    for run in ("v6", "v3"):
        assert (
            script.changed_fixed_settings(np.load(tmp_path / f"{run}.npz"))
            == []
        )


def test_a_phase_refuses_inputs_prepared_from_another_source(tmp_path):
    script = _script()
    args = argparse.Namespace(**dict(script.RECORDED_SETTINGS))
    np.savez(tmp_path / "mp4.npz", source="mp4")
    np.savez(tmp_path / "old.npz", labels="metadata")
    mp4, old = np.load(tmp_path / "mp4.npz"), np.load(tmp_path / "old.npz")
    assert script.changed_flags(mp4, args, "ft1") == ["prepare.py --source"]
    assert script.changed_flags(old, args, "ft1") == []
    args.source = "mp4"
    assert script.changed_flags(mp4, args, "ft1") == []


def test_a_phase_refuses_another_encoder_size(tmp_path):
    script = _script()
    args = argparse.Namespace(**dict(script.RECORDED_SETTINGS))
    np.savez(tmp_path / "large.npz", size="large")
    np.savez(tmp_path / "old.npz", labels="metadata")
    large, old = np.load(tmp_path / "large.npz"), np.load(tmp_path / "old.npz")
    assert script.changed_flags(large, args, "lp1") == ["--size"]
    assert script.changed_flags(old, args, "lp1") == []
    args.size = "large"
    assert script.changed_flags(large, args, "lp1") == []
    assert script.changed_flags(old, args, "lp1") == ["--size"]
