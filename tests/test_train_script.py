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
        **dict(script.RECORDED_SETTINGS), seed=0, val="none", keep_tokens=1.0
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


def test_a_phase_refuses_another_pretrained_encoder(tmp_path):
    script = _script()
    args = argparse.Namespace(**dict(script.RECORDED_SETTINGS))
    np.savez(tmp_path / "a.npz", backbone_checkpoint="/runs/a/step_1.pt")
    a = np.load(tmp_path / "a.npz")
    assert script.changed_flags(a, args, "lp1") == ["--backbone-checkpoint"]
    args.backbone_checkpoint = "/runs/a/step_1.pt"
    assert script.changed_flags(a, args, "lp1") == []


def test_a_phase_refuses_another_number_of_tracks_per_step(tmp_path):
    script = _script()
    args = argparse.Namespace(**dict(script.RECORDED_SETTINGS))
    np.savez(tmp_path / "small.npz", tracks_per_step=8)
    np.savez(tmp_path / "old.npz", labels="metadata")
    small, old = np.load(tmp_path / "small.npz"), np.load(tmp_path / "old.npz")
    flag = "--batch-size times --accumulate"
    assert script.changed_flags(small, args, "lp1") == [flag]
    assert script.changed_flags(old, args, "lp1") == []
    args.tracks_per_step = 8
    assert script.changed_flags(small, args, "lp1") == []
    assert script.changed_flags(old, args, "lp1") == [flag]


def _refused(monkeypatch, capsys, *argv) -> str:
    monkeypatch.setattr("sys.argv", ["train.py", *argv])
    with pytest.raises(SystemExit) as e:
        _script().main()
    assert e.value.code == 2
    return capsys.readouterr().err


def test_levjepa_flags_are_checked(tmp_path, monkeypatch, capsys):
    base = ["--run", str(tmp_path), "--phase", "lp1", "--val", "none"]
    snapshot = tmp_path / "step_1.pt"
    torch.save({"ema_encoder": {}, "config": {"size": "tiny"}}, snapshot)
    (tmp_path / "junk.pt").write_bytes(b"not a checkpoint")
    lev = [*base, "--backbone", "levjepa", "--inputs", "v3"]
    err = _refused(monkeypatch, capsys, *lev)
    assert "needs --backbone-checkpoint" in err
    err = _refused(
        monkeypatch, capsys, *lev, "--backbone-checkpoint", str(tmp_path / "x")
    )
    assert "not a pretrain_levjepa.py snapshot" in err
    err = _refused(
        monkeypatch,
        capsys,
        *lev,
        "--backbone-checkpoint",
        str(tmp_path / "junk.pt"),
    )
    assert "not a pretrain_levjepa.py snapshot" in err
    err = _refused(
        monkeypatch,
        capsys,
        *base,
        "--backbone",
        "levjepa",
        "--backbone-checkpoint",
        str(snapshot),
    )
    assert "pass --inputs v3" in err
    err = _refused(
        monkeypatch,
        capsys,
        *base,
        "--backbone-checkpoint",
        str(tmp_path / "missing.pt"),
    )
    assert "backbone checkpoint not found" in err


def test_batch_flags_are_checked(tmp_path, monkeypatch, capsys):
    base = ["--run", str(tmp_path), "--phase", "lp1", "--val", "none"]
    for flag in ("--batch-size", "--accumulate"):
        for value in ("0", "-4"):
            err = _refused(monkeypatch, capsys, *base, flag, value)
            assert "must be 1 or more" in err


def test_the_weighted_loss_keeps_its_batch_size(tmp_path):
    script = _script()
    args = argparse.Namespace(**dict(script.RECORDED_SETTINGS))
    np.savez(tmp_path / "old.npz", labels="metadata")
    np.savez(tmp_path / "small.npz", weighted_batch=4, tracks_per_step=32)
    old, small = np.load(tmp_path / "old.npz"), np.load(tmp_path / "small.npz")
    assert script.changed_flags(old, args, "ft1") == []
    assert script.changed_flags(small, args, "ft1") == [
        "--batch-size (the weighted loss is averaged per forward pass)"
    ]
    args.weighted_batch = 4
    assert script.changed_flags(small, args, "ft1") == []


def test_lineages_compare_by_setting_with_defaults_for_older_ones(tmp_path):
    script = _script()
    args = argparse.Namespace(
        **dict(script.RECORDED_SETTINGS), seed=0, val="none", keep_tokens=1.0
    )
    (tmp_path / "ft1.pt").write_bytes(b"ft1")
    lineage = script.run_lineage(args, [tmp_path / "ft1.pt"])
    older = {
        **lineage,
        "settings": {
            k: v
            for k, v in lineage["settings"].items()
            if k not in ("tracks_per_step", "weighted_batch")
        },
    }
    assert script.lineage_differences(older, lineage) == []
    small = argparse.Namespace(
        **{**vars(args), "tracks_per_step": 8, "seed": 1}
    )
    assert script.lineage_differences(
        lineage, script.run_lineage(small, [tmp_path / "ft1.pt"])
    ) == ["tracks_per_step", "seed"]
    assert script.lineage_differences({}, lineage) == [
        "seed",
        "validation split",
        "predecessor",
    ]


def test_keep_tokens_is_checked(tmp_path, monkeypatch, capsys):
    base = ["--run", str(tmp_path), "--val", "none"]
    ft = [*base, "--phase", "ft1"]
    for value in ("0", "1.5", "-0.5", "nan"):
        err = _refused(monkeypatch, capsys, *ft, "--keep-tokens", value)
        assert "above 0 and at most 1" in err
    err = _refused(
        monkeypatch, capsys, *base, "--phase", "lp1", "--keep-tokens", "0.5"
    )
    assert "fine-tuning phases" in err
    err = _refused(
        monkeypatch,
        capsys,
        *ft,
        "--keep-tokens",
        "0.5",
        "--backbone",
        "levjepa",
    )
    assert "--backbone vjepa2.1" in err


def test_a_partial_checkpoint_keeps_its_token_fraction(tmp_path):
    script = _script()
    args = argparse.Namespace(
        **dict(script.RECORDED_SETTINGS), seed=0, val="none", keep_tokens=1.0
    )
    (tmp_path / "ft1.pt").write_bytes(b"ft1")
    whole = script.run_lineage(args, [tmp_path / "ft1.pt"])
    half = script.run_lineage(
        argparse.Namespace(**{**vars(args), "keep_tokens": 0.5}),
        [tmp_path / "ft1.pt"],
    )
    assert script.lineage_differences(whole, half) == [
        "--keep-tokens (1 there)"
    ]
    assert script.lineage_differences(half, whole) == [
        "--keep-tokens (0.5 there)"
    ]
    older = {k: v for k, v in whole.items() if k != "keep_tokens"}
    assert script.lineage_differences(older, whole) == []
    assert script.lineage_differences(older, half) == [
        "--keep-tokens (1 there)"
    ]


def test_each_phase_records_the_token_fractions_so_far(tmp_path):
    script = _script()
    assert script.kept_by_phase(None, 1, 0.5) == [0.5]
    np.savez(tmp_path / "lp1.npz", keep_tokens_phases=np.array([]))
    np.savez(tmp_path / "ft1.npz", keep_tokens_phases=np.array([0.5]))
    np.savez(tmp_path / "old.npz", labels="metadata")
    lp1, ft1 = np.load(tmp_path / "lp1.npz"), np.load(tmp_path / "ft1.npz")
    old = np.load(tmp_path / "old.npz")
    assert script.kept_by_phase(lp1, 1, 0.25) == [0.25]
    assert script.kept_by_phase(ft1, 2, 1.0) == [0.5, 1.0]
    assert script.kept_by_phase(old, 3, 0.5) == [1.0, 1.0, 0.5]
