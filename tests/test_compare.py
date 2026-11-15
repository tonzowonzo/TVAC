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


def _script():
    spec = importlib.util.spec_from_file_location("compare_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _preds(pred, split="cacophony-heldout"):
    n = len(pred)
    return pd.DataFrame(
        {
            "split": split,
            "row": np.arange(n),
            "label": np.tile([BIRD, CAT], n // 2),
            "pred": pred,
            "site": np.arange(n) // 2,
            "clip": np.arange(n),
            "unit": np.arange(n) // 2,
        }
    )


def test_compare_gives_both_scores_and_the_paired_difference():
    script = _script()
    truth = np.tile([BIRD, CAT], 10)
    worse = truth.copy()
    worse[[0, 2, 4, 6]] = CAT
    r = script.compare(_preds(worse), _preds(truth), "cacophony-heldout")
    assert (r["tracks"], r["units"]) == (20, 10)
    assert r["recall"] == pytest.approx((80.0, 100.0))
    delta, lo, hi = r["recall_delta"]
    assert delta == pytest.approx(20.0) and 0 < lo <= delta <= hi
    same = script.compare(_preds(worse), _preds(worse), "cacophony-heldout")
    assert same["recall_delta"] == (0.0, 0.0, 0.0)
    assert same["f1_delta"] == (0.0, 0.0, 0.0)


def test_compare_scores_as_evaluate_does():
    script = _script()
    pred = np.tile([BIRD, CAT], 4)
    insect_calls = pred.copy()
    insect_calls[0] = INSECT
    whole = "cacophony"
    r = script.compare(_preds(pred, whole), _preds(insect_calls, whole), whole)
    assert r["recall"] == pytest.approx((100.0, 87.5))
    unlabelled = _preds(pred, whole)
    unlabelled.loc[0, "label"] = -1
    r = script.compare(unlabelled, unlabelled, whole)
    assert r["tracks"] == 7
    with pytest.raises(ValueError, match="not in both files"):
        script.compare(_preds(pred), _preds(pred), whole)


def test_compare_refuses_runs_that_scored_other_tracks():
    script = _script()
    a = _preds(np.tile([BIRD, CAT], 4))
    for column in ("row", "label", "unit"):
        b = a.copy()
        b.loc[0, column] += 1
        with pytest.raises(ValueError, match=f"differ in {column}"):
            script.compare(a, b, "cacophony-heldout")


def test_main_prints_every_shared_split(tmp_path, monkeypatch, capsys):
    pred = np.tile([BIRD, CAT], 4)
    both = pd.concat([_preds(pred, "cacophony"), _preds(pred)])
    both.to_parquet(tmp_path / "a.parquet")
    _preds(pred).to_parquet(tmp_path / "b.parquet")
    argv = [
        "compare.py",
        str(tmp_path / "a.parquet"),
        str(tmp_path / "b.parquet"),
    ]
    monkeypatch.setattr("sys.argv", argv)
    _script().main()
    out = capsys.readouterr().out
    assert "cacophony-heldout: 8 tracks at 4 camera units" in out
    assert "mean recall: 100.0 -> 100.0, +0.0 [+0.0, +0.0]" in out
    assert "cacophony:" not in out

    monkeypatch.setattr("sys.argv", [*argv, "--split", "cacophony"])
    with pytest.raises(SystemExit):
        _script().main()
    assert "not in both files" in capsys.readouterr().err

    _preds(pred).drop(columns="unit").to_parquet(tmp_path / "old.parquet")
    monkeypatch.setattr("sys.argv", [*argv[:2], str(tmp_path / "old.parquet")])
    with pytest.raises(SystemExit):
        _script().main()
    assert "re-run evaluate.py" in capsys.readouterr().err
