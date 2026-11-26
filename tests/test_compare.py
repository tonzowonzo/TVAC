import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

from tvac.data import classes

SCRIPT = pathlib.Path(__file__).parent.parent / "scripts" / "compare.py"
BIRD = classes.CLASSES.index("bird")
CAT = classes.CLASSES.index("cat")
INSECT = classes.CLASSES.index("insect")
HELD = "cacophony-heldout"


def _script():
    spec = importlib.util.spec_from_file_location("compare_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _preds(pred, split=HELD, tuned_on="validation"):
    n = len(pred)
    return pd.DataFrame(
        {
            "split": split,
            "row": np.arange(n),
            "label": np.tile([BIRD, CAT], n // 2),
            "pred": pred,
            "site": np.arange(n) // 2,
            "clip": 100 + np.arange(n),
            "unit": np.arange(n) // 2,
            "tuned_on": tuned_on,
        }
    )


def test_compare_gives_both_scores_and_the_paired_difference():
    script = _script()
    truth = np.tile([BIRD, CAT], 10)
    worse = truth.copy()
    worse[[0, 2, 4, 6]] = CAT
    r = script.compare(_preds(worse), _preds(truth), HELD)
    assert (r["tracks"], r["units"]) == (20, 10)
    assert (r["only_a"], r["only_b"]) == (0, 0)
    assert r["recall"] == pytest.approx((80.0, 100.0))
    delta, lo, hi = r["recall_delta"]
    assert delta == pytest.approx(20.0) and 0 < lo <= delta <= hi
    same = script.compare(_preds(worse), _preds(worse), HELD)
    assert same["recall_delta"] == (0.0, 0.0, 0.0)
    assert same["f1_delta"] == (0.0, 0.0, 0.0)
    other = script.compare(_preds(worse), _preds(truth), HELD, 50, seed=2)
    assert other["recall_delta"][0] == pytest.approx(20.0)
    assert other["recall_delta"][1:] != r["recall_delta"][1:]


def test_compare_scores_the_labelled_tracks_both_runs_scored():
    script = _script()
    pred = np.tile([BIRD, CAT], 4)
    insect_calls = pred.copy()
    insect_calls[0] = INSECT
    whole = "cacophony"
    r = script.compare(_preds(pred, whole), _preds(insect_calls, whole), whole)
    assert r["recall"] == pytest.approx((100.0, 87.5))

    unlabelled = _preds(pred, whole)
    unlabelled.loc[0, "label"] = -1
    r = script.compare(unlabelled, _preds(pred, whole), whole)
    assert (r["tracks"], r["only_a"], r["only_b"]) == (7, 0, 1)

    shorter = _preds(pred, whole).iloc[2:]
    r = script.compare(_preds(pred, whole), shorter, whole)
    assert (r["tracks"], r["units"]) == (6, 3)
    assert (r["only_a"], r["only_b"]) == (2, 0)

    one_unit = _preds(pred, whole).assign(unit=7)
    r = script.compare(one_unit, one_unit, whole)
    assert r["recall_delta"][0] == 0.0 and np.isnan(r["recall_delta"][1:]).all()


def test_compare_refuses_runs_that_do_not_match():
    script = _script()
    a = _preds(np.tile([BIRD, CAT], 4))
    for column in ("label", "unit"):
        b = a.copy()
        b.loc[0, column] += 1
        with pytest.raises(ValueError, match=f"differ in {column}"):
            script.compare(a, b, HELD)
    with pytest.raises(ValueError, match="no labelled tracks in both"):
        script.compare(a, a, "cacophony")
    other_table = a.assign(clip=a["clip"] + 1000)
    with pytest.raises(ValueError, match="share no labelled track"):
        script.compare(a, other_table, HELD)


def test_main_prints_every_shared_split(tmp_path, monkeypatch, capsys):
    pred = np.tile([BIRD, CAT], 4)
    worse = pred.copy()
    worse[0] = CAT
    both = pd.concat(
        [_preds(pred, "cacophony"), _preds(pred), _preds(pred, "x")]
    )
    both.to_parquet(tmp_path / "a.parquet")
    dev_tuned = pd.concat(
        [_preds(worse, "cacophony", "dev"), _preds(worse, tuned_on="dev")]
    )
    dev_tuned.to_parquet(tmp_path / "b.parquet")
    argv = [
        "compare.py",
        str(tmp_path / "a.parquet"),
        str(tmp_path / "b.parquet"),
    ]
    monkeypatch.setattr("sys.argv", argv)
    _script().main()
    out = capsys.readouterr().out.splitlines()
    assert out[0] == (
        "cacophony: 8 tracks at 4 camera units (includes dev-tuned tracks; "
        "report cacophony-heldout)"
    )
    assert out[3] == "cacophony-heldout: 8 tracks at 4 camera units"
    assert out[4].startswith("  mean recall: 100.0 -> 87.5, -12.5 [")
    assert len(out) == 6

    monkeypatch.setattr(
        "sys.argv", [argv[0], argv[1], argv[1], "--split", HELD]
    )
    _script().main()
    out = capsys.readouterr().out
    assert "mean recall: 100.0 -> 100.0, +0.0 [+0.0, +0.0]" in out
    assert "-0.0" not in out and "cacophony:" not in out

    for extra, message in (
        (["--split", "x"], "not in both files"),
        (["--resamples", "0"], "must be 1 or more"),
    ):
        monkeypatch.setattr("sys.argv", [*argv, *extra])
        with pytest.raises(SystemExit):
            _script().main()
        assert message in capsys.readouterr().err

    _preds(pred).drop(columns="unit").to_parquet(tmp_path / "old.parquet")
    monkeypatch.setattr("sys.argv", [*argv[:2], str(tmp_path / "old.parquet")])
    with pytest.raises(SystemExit):
        _script().main()
    assert "re-run evaluate.py" in capsys.readouterr().err


def test_compare_with_clips_and_visits(tmp_path, monkeypatch, capsys):
    script = _script()
    truth = np.tile([BIRD, CAT], 10)
    worse = truth.copy()
    worse[[0, 2, 4, 6]] = CAT
    a = _preds(worse).assign(t=np.repeat(np.arange(10) * 1000.0, 2))
    b = _preds(truth).assign(t=np.repeat(np.arange(10) * 1000.0, 2))
    r = script.compare(a, b, HELD, with_clips=True)
    assert r["clips"]["groups"] == 20 and r["visits"]["groups"] == 10
    assert r["clips"]["recall"] == pytest.approx((80.0, 100.0))
    d, lo, hi = r["clips"]["recall_delta"]
    assert d == pytest.approx(20.0) and 0 < lo <= d <= hi
    assert r["visits"]["f1_delta"][0] > 0

    no_time = _preds(worse)
    r_notime = script.compare(no_time, _preds(truth), HELD, with_clips=True)
    assert "clips" in r_notime and "visits" not in r_notime

    a.to_parquet(tmp_path / "a.parquet")
    b.to_parquet(tmp_path / "b.parquet")
    monkeypatch.setattr(
        "sys.argv",
        [
            "compare.py",
            str(tmp_path / "a.parquet"),
            str(tmp_path / "b.parquet"),
            "--clips",
        ],
    )
    script.main()
    out = capsys.readouterr().out
    assert "clips (20; 0 empty):" in out
    assert "visits (10; 0 empty):" in out
    assert "class set right:" in out
