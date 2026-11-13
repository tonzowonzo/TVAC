"""Checks of scripts/train.py's phase guard."""

import argparse
import importlib.util
import pathlib

import numpy as np
import pytest
import torch

from tvac.models import head as head_lib
from tvac.models import train
from tvac.models import vjepa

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
    np.savez(tmp_path / "strong.npz", augment="strong")
    assert script.changed_fixed_settings(np.load(tmp_path / "strong.npz")) == [
        "augment=strong"
    ]
    np.savez(tmp_path / "base.npz", augment="base")
    assert script.changed_fixed_settings(np.load(tmp_path / "base.npz")) == []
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


def test_resume_phase_continues_from_the_partial_checkpoint(tmp_path):
    script = _script()
    torch.manual_seed(0)
    enc = vjepa.build_encoder("tiny", trainable=False)
    cfg = train.TrainConfig()
    partial = tmp_path / "ft2.partial.pt"
    args = argparse.Namespace(
        **dict(script.RECORDED_SETTINGS), seed=0, val="none"
    )
    (tmp_path / "ft1.pt").write_bytes(b"ft1")
    lineage = script.run_lineage(args, [tmp_path / "ft1.pt"])

    def phase_start():
        h = head_lib.TokenHead(3, 8, 192)
        state = train.make_state(enc, h, cfg, fine_tune=True)
        state.step = 7  # ft1 ran 7 steps
        return h, state

    def resume(h, state, steps=10, lineage=lineage):
        return script.resume_phase(partial, enc, h, state, steps, lineage)

    h, state = phase_start()
    assert resume(h, state) == 0
    with torch.no_grad():
        h.q.fill_(0.5)
    state.step = 7 + 3
    train.save(str(partial), enc, h, state, {"lineage": lineage})

    h2, state2 = phase_start()
    assert resume(h2, state2) == 3
    assert state2.step == 10 and torch.equal(h2.q, h.q)

    other_seed = argparse.Namespace(**{**vars(args), "seed": 1})
    (tmp_path / "ft1.pt").write_bytes(b"ft1 rerun")
    for other in (
        script.run_lineage(other_seed, [tmp_path / "ft1.pt"]),
        script.run_lineage(args, [tmp_path / "ft1.pt"]),
    ):
        h3, state3 = phase_start()
        with pytest.raises(ValueError, match="another run"):
            resume(h3, state3, lineage=other)
        assert state3.step == 7 and not torch.equal(h3.q, h.q)

    state.step = 7 + 11
    train.save(str(partial), enc, h, state, {"lineage": lineage})
    h4, state4 = phase_start()
    with pytest.raises(ValueError, match="holds 11 steps"):
        resume(h4, state4)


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


def test_a_phase_refuses_another_backbone(tmp_path):
    script = _script()
    args = argparse.Namespace(**dict(script.RECORDED_SETTINGS))
    np.savez(tmp_path / "lev.npz", backbone="levjepa")
    np.savez(tmp_path / "old.npz", labels="metadata")
    lev, old = np.load(tmp_path / "lev.npz"), np.load(tmp_path / "old.npz")
    assert script.changed_flags(lev, args, "lp1") == ["--backbone"]
    assert script.changed_flags(old, args, "lp1") == []
    args.backbone = "levjepa"
    assert script.changed_flags(lev, args, "lp1") == []
    assert script.changed_flags(old, args, "lp1") == ["--backbone"]
