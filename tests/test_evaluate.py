"""End-to-end checks of scripts/evaluate.py on a tiny synthetic run."""

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

from tvac.data import classes
from tvac.data import metadata
from tvac.data import splits
from tvac.evaluation import metrics
from tvac.features import physics

C = classes.CLASSES
SCRIPT = pathlib.Path(__file__).parent.parent / "scripts" / "evaluate.py"


def _evaluate(run: pathlib.Path, *extra: str) -> dict:
    spec = importlib.util.spec_from_file_location("evaluate_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = sys.argv
    sys.argv = [
        "evaluate.py",
        "--run",
        str(run),
        "--checkpoint",
        "ft1",
        "--min-val-tracks",
        "1",
        *extra,
    ]
    try:
        module.main()
    finally:
        sys.argv = argv
    return json.loads((run / "ft1_scores.json").read_text())


def _peaked(classes_idx: list[int]) -> np.ndarray:
    p = np.full((len(classes_idx), len(C)), 0.002)
    p[np.arange(len(classes_idx)), classes_idx] = 1 - 0.002 * (len(C) - 1)
    return p


def _run(
    tmp_path: pathlib.Path,
    val_labels_npz: str | None = None,
    neighbour: bool = False,
    val_none: bool = False,
    insects: int = 0,
) -> pathlib.Path:
    """Pool: 4 official-train tracks per class (half validation) and one
    training track with no HDF5 label; test: 4 classes x 10.

    Test predictions match the metadata labels, except that 5 bird tracks
    whose HDF5 tag is kiwi are predicted kiwi, and 3 cat tracks with no HDF5
    label are predicted possum.
    """
    rows = []
    pool_classes = list(C) * 4
    for c in pool_classes:
        rows.append(dict(label=c, label_hdf5=c, official="train", pred=c))
    rows.append(
        dict(label="cat", label_hdf5=None, official="train", pred="cat")
    )
    for c in ["bird", "cat", "false-positive", "possum"]:
        for j in range(10):
            hdf5 = "kiwi" if c == "bird" and j < 5 else c
            rows.append(
                dict(label=c, label_hdf5=hdf5, official="test", pred=hdf5)
            )
    for _ in range(3):
        rows.append(
            dict(label="cat", label_hdf5=None, official="test", pred="possum")
        )
    for _ in range(insects):
        rows.append(
            dict(
                label="insect",
                label_hdf5="insect",
                official="test",
                pred="insect",
            )
        )
    if neighbour:
        rows.append(
            dict(
                label="possum",
                label_hdf5="possum",
                official="train",
                pred="possum",
            )
        )
    t = pd.DataFrame(rows)
    n = len(t)
    t["clip"] = np.arange(n)
    t["track"] = 0
    t["site"] = 1000 + np.arange(n)
    t["raw_label"] = t["label"]
    t["n_tracks_clip"] = 1
    t["test"] = t["official"] == "test"
    cat = int(
        np.flatnonzero((t["official"] == "test") & (t["label"] == "cat"))[0]
    )
    if neighbour:
        t.loc[n - 1, ["test", "site"]] = [True, t.loc[cat, "site"]]
    t.drop(columns="pred").to_parquet(tmp_path / "tracks.parquet")
    rng = np.random.default_rng(0)
    feats = pd.DataFrame(
        rng.normal(size=(n, len(physics.PHYSICS_COLUMNS))),
        columns=list(physics.PHYSICS_COLUMNS),
    )
    feats["t"] = 1e6 * np.arange(n)
    if neighbour:
        feats.loc[n - 1, "t"] = feats.loc[cat, "t"] + 60
    feats.to_parquet(tmp_path / "physics.parquet")
    pool = np.arange(len(pool_classes) + 1)
    val = pool[:0] if val_none else pool[1 : len(pool_classes) : 2]
    test = np.arange(len(pool), n)
    np.save(tmp_path / "tube_rows.npy", pool)
    np.save(tmp_path / "matched.npy", np.ones(n, bool))
    pred = t["pred"].map(C.index).to_numpy()
    extra = {} if val_labels_npz is None else {"labels": val_labels_npz}
    np.savez(
        tmp_path / "ft1_val_probs.npz",
        P=_peaked(pred[val]),
        rows=val,
        val_rows=val,
        **extra,
    )
    p_test = _peaked(pred[test])
    if neighbour:
        weak = np.full(len(C), 0.25 / (len(C) - 2))
        weak[[C.index("cat"), C.index("possum")]] = [0.4, 0.35]
        p_test[test == cat] = weak
    np.savez(tmp_path / "ft1_test_probs.npz", P=p_test, rows=test)
    return tmp_path


def test_metadata_labels_score_every_track(tmp_path):
    out = _evaluate(_run(tmp_path), "--no-physics")
    expected = 100 * np.mean([5 / 10, 10 / 13, 1, 1])
    assert out["scores"]["cacophony"] == pytest.approx(expected)
    assert out["macro_precision"]["cacophony"] == pytest.approx(
        100 * np.mean([1, 1, 1, 10 / 13])
    )
    assert out["macro_f1"]["cacophony"] == pytest.approx(
        100 * np.mean([2 / 3, 20 / 23, 1, 20 / 23])
    )
    assert out["conventions"]["labels"] == "metadata"


def test_scores_come_with_camera_unit_intervals(tmp_path, capsys):
    run = _run(tmp_path)
    out = _evaluate(run, "--no-physics")
    lo, hi = out["intervals"]["cacophony"]
    assert 0 <= lo < out["scores"]["cacophony"] < hi <= 100
    preds = pd.read_parquet(run / "ft1_preds.parquet")
    assert (preds["unit"] == preds["site"]).all()
    assert (preds["tuned_on"] == "validation").all()

    frozen = splits.official_test_camera_batches()
    tracks = pd.read_parquet(run / "tracks.parquet")
    official = (tracks["official"] == "test").to_numpy()
    clips = np.array(sorted(frozen))[:: len(frozen) // official.sum()]
    clips = clips[: official.sum()]
    tracks.loc[official, "site"] = 0
    tracks.loc[official, "clip"] = clips
    tracks.to_parquet(run / "tracks.parquet")
    out = _evaluate(run, "--no-physics")
    preds = pd.read_parquet(run / "ft1_preds.parquet")
    assert (preds["site"] == 0).all()
    batch = np.array([frozen[c] for c in preds["clip"]])
    assert len(set(batch)) > 10 and (preds["unit"] == -1 - batch).all()
    lo, hi = out["intervals"]["cacophony"]
    assert 0 <= lo < out["scores"]["cacophony"] < hi <= 100

    tracks.loc[official, "clip"] = clips[0]
    tracks.to_parquet(run / "tracks.parquet")
    out = _evaluate(run, "--no-physics")
    assert np.isnan(out["intervals"]["cacophony"]).all()

    tracks.loc[np.where(official)[0][0], "clip"] = -1
    tracks.to_parquet(run / "tracks.parquet")
    err = _refused(run, capsys, "--no-physics")
    assert "outside the official test split's frozen camera batches" in err


def test_clips_and_visits_are_scored(tmp_path, capsys):
    run = _run(tmp_path)
    out = _evaluate(run, "--no-physics")
    for level in ("clip_scores", "visit_scores"):
        s = out[level]["cacophony"]
        assert (s["groups"], s["empty"]) == (43, 10)
        assert s["recall"] == pytest.approx(100 * (0.5 + 10 / 13 + 1) / 3)
        assert s["precision"] == pytest.approx(100 * (1 + 1 + 10 / 13) / 3)
        assert s["empty_reported_empty"] == pytest.approx(100.0)
        assert s["exactly_right"] == pytest.approx(100 * 35 / 43)

    # Every test clip at one site: started five minutes apart they are one
    # visit, twenty minutes apart one each. The 3 unlabelled tracks' clips
    # chain too but are not scored.
    tracks = pd.read_parquet(run / "tracks.parquet")
    official = (tracks["official"] == "test").to_numpy()
    tracks.loc[official, "site"] = 2000
    tracks.to_parquet(run / "tracks.parquet")
    feats = pd.read_parquet(run / "physics.parquet")
    for gap, visits in ((300.0, 1), (1200.0, 40)):
        feats["t"] = gap * np.arange(len(feats))
        feats.to_parquet(run / "physics.parquet")
        out = _evaluate(run, "--no-physics", "--labels", "hdf5")
        assert out["clip_scores"]["cacophony"]["groups"] == 40
        s = out["visit_scores"]["cacophony"]
        assert (s["groups"], s["empty"]) == (visits, 10 if visits > 1 else 0)
        assert s["exactly_right"] == 100.0

    feats.loc[np.where(official)[0][0], "t"] = np.nan
    feats.to_parquet(run / "physics.parquet")
    out = _evaluate(run, "--no-physics", "--labels", "hdf5")
    assert out["visit_scores"] == {}
    assert "no visit scores: 1 tracks" in capsys.readouterr().out

    feats["t"] = np.nan
    feats.to_parquet(run / "physics.parquet")
    out = _evaluate(run, "--no-physics", "--labels", "hdf5")
    assert out["visit_scores"] == {}
    assert "no visit scores" not in capsys.readouterr().out
    s = out["clip_scores"]["cacophony"]
    assert (s["groups"], s["empty"]) == (40, 10)
    assert (s["recall"], s["precision"], s["f1"]) == (100.0, 100.0, 100.0)
    assert s["exactly_right"] == 100.0


def test_compare_reproduces_evaluates_scores(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "compare_script", SCRIPT.parent / "compare.py"
    )
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    run = _run(tmp_path, insects=4)
    out = _evaluate(run, "--no-physics", "--labels", "hdf5", "--our-split")
    preds = pd.read_parquet(run / "ft1_preds.parquet")
    for split in ("cacophony", "ours"):
        r = compare.compare(preds, preds, split)
        assert r["recall"] == pytest.approx((out["scores"][split],) * 2)
        assert r["f1"] == pytest.approx((out["macro_f1"][split],) * 2)
        assert (r["only_a"], r["only_b"]) == (0, 0)


def test_insect_tracks_are_left_out_of_cacophony_precision(tmp_path):
    out = _evaluate(_run(tmp_path, insects=4), "--no-physics")
    assert out["scores"]["cacophony"] == pytest.approx(
        100 * np.mean([5 / 10, 10 / 13, 1, 1])
    )
    assert out["macro_precision"]["cacophony"] == pytest.approx(
        100 * np.mean([1, 1, 1, 10 / 13])
    )


def test_hdf5_labels_are_scored_and_unlabelled_tracks_stay_in_the_output(
    tmp_path,
):
    run = _run(tmp_path)
    out = _evaluate(run, "--no-physics", "--labels", "hdf5")
    assert out["scores"]["cacophony"] == pytest.approx(100.0)
    preds = pd.read_parquet(run / "ft1_preds.parquet")
    preds = preds[preds["split"] == "cacophony"]
    assert (preds["label"] == -1).sum() == 3
    assert (preds.loc[preds["label"] == -1, "pred"] == C.index("possum")).all()


def test_labels_default_to_the_ones_the_model_trained_on(tmp_path):
    out = _evaluate(_run(tmp_path, "hdf5"), "--no-physics")
    assert out["conventions"]["labels"] == "hdf5"
    assert out["conventions"]["trained_on"] == "hdf5"
    assert out["scores"]["cacophony"] == pytest.approx(100.0)


def test_our_split_scores_only_labelled_tracks(tmp_path):
    out = _evaluate(
        _run(tmp_path), "--no-physics", "--labels", "hdf5", "--our-split"
    )
    assert out["scores"]["ours"] == pytest.approx(100.0)


def test_pooling_stays_within_the_split_being_scored(tmp_path):
    """An our-split-only track next to a Cacophony test track in place and
    time must not visit-smooth it: alone, its weak cat call stands."""
    run = _run(tmp_path, neighbour=True)
    donor = _evaluate(run, "--no-physics", "--labels", "hdf5")
    donor["params"] = dict(w=1.0, clip_beta=0.0, visit_beta=1.0, tau=0.0)
    (run / "donor.json").write_text(json.dumps(donor))
    out = _evaluate(
        run,
        "--no-physics",
        "--labels",
        "hdf5",
        "--params-from",
        str(run / "donor.json"),
        "--our-split",
    )
    assert out["scores"]["cacophony"] == pytest.approx(100.0)
    preds = pd.read_parquet(run / "ft1_preds.parquet")
    cats = preds[
        (preds["split"] == "cacophony") & (preds["label"] == C.index("cat"))
    ]
    calls = preds[preds["row"] == cats["row"].min()].set_index("split")["pred"]
    assert calls["cacophony"] == C.index("cat")
    assert calls["ours"] == C.index("possum")
    alone = _evaluate(
        run,
        "--no-physics",
        "--labels",
        "hdf5",
        "--params-from",
        str(run / "donor.json"),
    )
    assert alone["scores"]["cacophony"] == out["scores"]["cacophony"]


def test_physics_fusion_runs_on_the_training_labels(tmp_path):
    out = _evaluate(_run(tmp_path, "hdf5"))
    assert out["conventions"]["no_physics"] is False
    assert out["scores"]["cacophony"] == pytest.approx(100.0)


def test_params_from_a_run_with_other_labels_is_an_error(tmp_path, capsys):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    donor = _run(tmp_path / "a")
    _evaluate(donor, "--no-physics")
    run = _run(tmp_path / "b", "hdf5")
    err = _refused(
        run,
        capsys,
        "--no-physics",
        "--params-from",
        str(donor / "ft1_scores.json"),
    )
    assert "tuned with labels" in err


def test_missing_hdf5_column_is_an_error(tmp_path):
    run = _run(tmp_path)
    pd.read_parquet(run / "tracks.parquet").drop(
        columns="label_hdf5"
    ).to_parquet(run / "tracks.parquet")
    with pytest.raises(SystemExit) as e:
        _evaluate(run, "--no-physics", "--labels", "hdf5")
    assert e.value.code == 2


def _two_runs(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    return _run(tmp_path / "a", "hdf5"), _run(
        tmp_path / "b", "hdf5", val_none=True
    )


def test_final_model_flow_scores_with_a_validated_runs_settings(tmp_path):
    validated, final = _two_runs(tmp_path)
    tuned = _evaluate(validated)
    out = _evaluate(final, "--params-from", str(validated / "ft1_scores.json"))
    assert out["params"] == tuned["params"]
    assert out["conventions"]["params_from"] is not None
    assert out["scores"]["cacophony"] == pytest.approx(100.0)


def test_final_model_flow_without_params_from_is_an_error(tmp_path):
    _, final = _two_runs(tmp_path)
    with pytest.raises(SystemExit) as e:
        _evaluate(final)
    assert e.value.code == 2


def _refused(run, capsys, *args) -> str:
    with pytest.raises(SystemExit) as e:
        _evaluate(run, *args)
    assert e.value.code == 2
    return capsys.readouterr().err


def test_params_from_refuses_another_physics_setting(tmp_path, capsys):
    validated, final = _two_runs(tmp_path)
    donor = str(validated / "ft1_scores.json")
    _evaluate(validated)
    err = _refused(final, capsys, "--no-physics", "--params-from", donor)
    assert "no_physics" in err


def test_params_from_refuses_another_checkpoint(tmp_path, capsys):
    validated, final = _two_runs(tmp_path)
    _evaluate(validated)
    scores = json.loads((validated / "ft1_scores.json").read_text())
    scores["conventions"]["checkpoint"] = "ft2"
    (validated / "ft2_scores.json").write_text(json.dumps(scores))
    err = _refused(
        final, capsys, "--params-from", str(validated / "ft2_scores.json")
    )
    assert "checkpoint ft2" in err


def test_params_from_refuses_another_physics_token(tmp_path, capsys):
    validated, final = _two_runs(tmp_path)
    _evaluate(validated)
    scores = json.loads((validated / "ft1_scores.json").read_text())
    assert scores["conventions"]["physics_columns"] is None
    scores["conventions"]["physics_columns"] = ["hdf_mass_med"]
    donor = validated / "token_scores.json"
    donor.write_text(json.dumps(scores))
    err = _refused(final, capsys, "--params-from", str(donor))
    assert "physics token" in err


def test_params_from_refuses_another_encoder_size(tmp_path, capsys):
    validated, final = _two_runs(tmp_path)
    _evaluate(validated)
    scores = json.loads((validated / "ft1_scores.json").read_text())
    assert scores["conventions"]["size"] == "base"
    scores["conventions"]["size"] = "large"
    donor = validated / "large_scores.json"
    donor.write_text(json.dumps(scores))
    err = _refused(final, capsys, "--params-from", str(donor))
    assert "encoder size large" in err


def test_params_from_refuses_another_backbone(tmp_path, capsys):
    validated, final = _two_runs(tmp_path)
    _evaluate(validated, "--no-physics")
    scores = json.loads((validated / "ft1_scores.json").read_text())
    assert scores["conventions"]["backbone"] == "vjepa2.1"
    scores["conventions"]["backbone"] = "levjepa"
    donor = validated / "levjepa_scores.json"
    donor.write_text(json.dumps(scores))
    err = _refused(final, capsys, "--no-physics", "--params-from", str(donor))
    assert "levjepa encoder; this run is vjepa2.1" in " ".join(err.split())


def test_params_from_refuses_other_token_fractions(tmp_path, capsys):
    validated, final = _two_runs(tmp_path)

    def fine_tuned_on_half(run):
        record = dict(np.load(run / "ft1_val_probs.npz"))
        np.savez(
            run / "ft1_val_probs.npz",
            **record,
            keep_tokens_phases=np.array([0.5]),
        )

    fine_tuned_on_half(final)
    out = _evaluate(validated, "--no-physics")
    assert out["conventions"]["keep_tokens"] is None
    donor = str(validated / "ft1_scores.json")
    err = _refused(final, capsys, "--no-physics", "--params-from", donor)
    assert "--keep-tokens 1 per phase; this run's phases kept [0.5]" in (
        " ".join(err.split())
    )
    fine_tuned_on_half(validated)
    out = _evaluate(validated, "--no-physics")
    assert out["conventions"]["keep_tokens"] == [0.5]
    out = _evaluate(final, "--no-physics", "--params-from", donor)
    assert out["conventions"]["keep_tokens"] == [0.5]


def test_params_from_refuses_another_pretrained_encoder(tmp_path, capsys):
    validated, final = _two_runs(tmp_path)
    _evaluate(validated, "--no-physics")
    scores = json.loads((validated / "ft1_scores.json").read_text())
    assert scores["conventions"]["backbone_checkpoint"] == ""
    scores["conventions"]["backbone_checkpoint"] = "/runs/a/step_1.pt"
    donor = validated / "snapshot_scores.json"
    donor.write_text(json.dumps(scores))
    err = _refused(final, capsys, "--no-physics", "--params-from", str(donor))
    assert "fine-tuned from /runs/a/step_1.pt" in " ".join(err.split())


def test_params_from_refuses_inputs_from_another_source(tmp_path, capsys):
    validated, final = _two_runs(tmp_path)
    _evaluate(validated)
    scores = json.loads((validated / "ft1_scores.json").read_text())
    assert scores["conventions"]["input_source"] == "hdf5"
    (final / "crop_rows.json").write_text(
        json.dumps({"crop_rows": "all", "inputs": "v3", "source": "mp4"})
    )
    donor = str(validated / "ft1_scores.json")
    err = _refused(final, capsys, "--params-from", donor)
    assert "inputs from hdf5; this run's are from mp4" in " ".join(err.split())


def test_official_halves_are_pooled_on_their_own_tracks(tmp_path, monkeypatch):
    """A dev cat with a held-out possum next to it in place and time: the
    whole split visit-smooths the cat to possum, the dev half leaves it."""
    from tvac.data import splits

    run = _run(tmp_path, neighbour=True)
    t = pd.read_parquet(run / "tracks.parquet")
    t.loc[len(t) - 1, "official"] = "test"
    t.to_parquet(run / "tracks.parquet")
    test = t[t["official"] == "test"]
    cat = int(test.index[test["label"] == "cat"][0])
    dev = set(test.loc[test["label"].isin(["bird", "false-positive"]), "clip"])
    dev.add(int(t.loc[cat, "clip"]))
    monkeypatch.setattr(splits, "official_test_dev_clips", lambda: dev)
    donor = _evaluate(run, "--no-physics", "--labels", "hdf5")
    donor["params"] = dict(w=1.0, clip_beta=0.0, visit_beta=1.0, tau=0.0)
    (run / "donor.json").write_text(json.dumps(donor))
    out = _evaluate(
        run,
        "--no-physics",
        "--labels",
        "hdf5",
        "--params-from",
        str(run / "donor.json"),
        "--score-dev",
        "--score-heldout",
    )
    preds = pd.read_parquet(run / "ft1_preds.parquet")
    calls = preds[preds["row"] == cat].set_index("split")["pred"]
    assert calls["cacophony"] == C.index("possum")
    assert calls["cacophony-dev"] == C.index("cat")
    assert "cacophony-heldout" not in calls
    by_split = preds.groupby("split")["row"].agg(set)
    in_dev = set(np.flatnonzero(t["clip"].isin(dev)))
    assert by_split["cacophony-dev"] == in_dev
    assert by_split["cacophony-heldout"] == set(test.index) - in_dev
    assert out["scores"]["cacophony-dev"] == pytest.approx(100.0)
    assert out["scores"]["cacophony"] < 100.0


def test_halves_are_scored_only_on_request(tmp_path, monkeypatch):
    from tvac.data import splits

    run = _run(tmp_path, "hdf5")
    t = pd.read_parquet(run / "tracks.parquet")
    test = t[t["official"] == "test"]
    dev = set(test.loc[test["label"].isin(["bird", "cat"]), "clip"])
    monkeypatch.setattr(splits, "official_test_dev_clips", lambda: dev)
    assert set(_evaluate(run)["scores"]) == {"cacophony"}
    out = _evaluate(run, "--score-dev")
    assert set(out["scores"]) == {"cacophony", "cacophony-dev"}


def test_a_dev_list_that_does_not_match_the_tracks_is_an_error(
    tmp_path, monkeypatch, capsys
):
    from tvac.data import splits

    monkeypatch.setattr(splits, "official_test_dev_clips", frozenset)
    err = _refused(_run(tmp_path, "hdf5"), capsys, "--score-heldout")
    assert "does not match this track table" in err


def test_no_trust_is_refused_only_when_the_donor_gate_is_on(tmp_path, capsys):
    validated, final = _two_runs(tmp_path)
    _evaluate(validated)
    donor = validated / "ft1_scores.json"
    out = _evaluate(final, "--no-trust", "--params-from", str(donor))
    assert out["params"]["trust"] == 2.0
    scores = json.loads(donor.read_text())
    scores["params"]["trust"] = 0.8
    donor.write_text(json.dumps(scores))
    err = _refused(final, capsys, "--no-trust", "--params-from", str(donor))
    assert "gate on" in err


def test_unreadable_params_from_is_an_error(tmp_path, capsys):
    _, final = _two_runs(tmp_path)
    err = _refused(
        final, capsys, "--params-from", str(tmp_path / "missing.json")
    )
    assert "cannot read settings" in err


def _capture_physics_fit(monkeypatch):
    from tvac.fusion import physics_model

    seen = {}
    fit = physics_model.PhysicsModel.fit

    def spy(self, features, labels):
        seen["columns"] = list(features.columns)
        seen["leaves"] = self.models[0].get_params()["num_leaves"]
        return fit(self, features, labels)

    monkeypatch.setattr(physics_model.PhysicsModel, "fit", spy)
    return seen


def _capture_tune(monkeypatch):
    from tvac.fusion import fuse

    seen = {}
    tune = fuse.tune

    def spy(labels, p_vjepa, p_physics, tracks, *args, **kwargs):
        seen.update(
            labels=labels.copy(),
            p=p_vjepa.copy(),
            physics=p_physics.copy(),
            clips=tracks["clip"].to_numpy().copy(),
            classes=kwargs.get("classes"),
            insect=kwargs.get("insect_class"),
        )
        return tune(labels, p_vjepa, p_physics, tracks, *args, **kwargs)

    monkeypatch.setattr(fuse, "tune", spy)
    return seen


def _with_dev(run, monkeypatch):
    from tvac.data import splits

    t = pd.read_parquet(run / "tracks.parquet")
    test = t[t["official"] == "test"]
    dev = set(test.loc[test["label"].isin(["bird", "cat"]), "clip"])
    monkeypatch.setattr(splits, "official_test_dev_clips", lambda: dev)
    rows = np.flatnonzero(t["clip"].isin(dev) & (t["official"] == "test"))
    return rows, metadata.label_indices(t, "hdf5")


def test_tune_on_dev_tunes_on_the_labelled_dev_tracks(tmp_path, monkeypatch):
    run = _run(tmp_path, "hdf5")
    rows, y = _with_dev(run, monkeypatch)
    seen = _capture_tune(monkeypatch)
    out = _evaluate(run, "--tune-on", "dev")
    keep = rows[y[rows] >= 0]
    np.testing.assert_array_equal(seen["labels"], y[keep])
    probs = np.load(run / "ft1_test_probs.npz")
    order = np.argsort(probs["rows"])
    picked = order[np.searchsorted(probs["rows"][order], keep)]
    np.testing.assert_array_equal(seen["p"], probs["P"][picked])
    t = pd.read_parquet(run / "tracks.parquet")
    np.testing.assert_array_equal(seen["clips"], t["clip"].to_numpy()[keep])
    assert seen["physics"].shape == seen["p"].shape
    assert seen["classes"] == [C.index(c) for c in metrics.CACOPHONY_RECALL]
    assert seen["insect"] == C.index("insect")
    assert out["conventions"]["tuned_on"] == "dev"
    assert "cacophony-heldout" in out["scores"]
    dev_only = _evaluate(
        run,
        "--no-physics",
        "--tune-on",
        "dev",
        "--score-dev",
        "--no-score-heldout",
    )
    assert "cacophony-dev" in dev_only["scores"]
    assert "cacophony-heldout" not in dev_only["scores"]
    _evaluate(run)
    val = np.load(run / "ft1_val_probs.npz")
    np.testing.assert_array_equal(seen["labels"], y[val["rows"]])
    assert seen["classes"] is None and seen["insect"] is None


def test_tune_on_dev_needs_no_validation_and_no_donor(tmp_path, monkeypatch):
    _, final = _two_runs(tmp_path)
    _with_dev(final, monkeypatch)
    out = _evaluate(final, "--tune-on", "dev")
    assert out["conventions"]["tuned_on"] == "dev"
    assert out["conventions"]["params_from"] is None


def test_a_dev_tuned_donor_is_recorded_and_flagged(
    tmp_path, monkeypatch, capsys
):
    validated, final = _two_runs(tmp_path)
    _with_dev(validated, monkeypatch)
    _evaluate(validated, "--tune-on", "dev")
    capsys.readouterr()
    donor = str(validated / "ft1_scores.json")
    out = _evaluate(final, "--params-from", donor)
    assert out["conventions"]["tuned_on"] == "dev"
    assert "include the tuning tracks" in capsys.readouterr().out
    scores = json.loads((validated / "ft1_scores.json").read_text())
    del scores["conventions"]["tuned_on"]
    (validated / "old_scores.json").write_text(json.dumps(scores))
    old = _evaluate(final, "--params-from", str(validated / "old_scores.json"))
    assert old["conventions"]["tuned_on"] == "validation"


def test_tune_on_dev_checks_the_dev_list(tmp_path, monkeypatch, capsys):
    from tvac.data import splits

    monkeypatch.setattr(splits, "official_test_dev_clips", frozenset)
    err = _refused(_run(tmp_path, "hdf5"), capsys, "--tune-on", "dev")
    assert "does not match this track table" in err


def test_tune_on_dev_with_params_from_is_an_error(tmp_path, capsys):
    validated, final = _two_runs(tmp_path)
    _evaluate(validated)
    donor = str(validated / "ft1_scores.json")
    err = _refused(final, capsys, "--tune-on", "dev", "--params-from", donor)
    assert "--tune-on dev" in err


def test_physics_model_settings_reach_the_fit(tmp_path, monkeypatch):
    seen = _capture_physics_fit(monkeypatch)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    out = _evaluate(_run(tmp_path / "a", "hdf5"), "--physics-model", "tuned")
    assert out["conventions"]["physics_model"] == "tuned"
    assert seen["columns"] == list(physics.SIDE_COLUMNS)
    assert seen["leaves"] == 31
    _evaluate(_run(tmp_path / "b", "hdf5"))
    assert seen["columns"] == list(physics.PHYSICS_COLUMNS)
    assert seen["leaves"] == 63


def test_params_from_checks_the_physics_model(tmp_path, capsys):
    for d in "abc":
        (tmp_path / d).mkdir()
    published, tuned = (
        _run(tmp_path / "a", "hdf5"),
        _run(tmp_path / "b", "hdf5"),
    )
    _evaluate(published)
    _evaluate(tuned, "--physics-model", "tuned")
    run = _run(tmp_path / "c", "hdf5")
    err = _refused(
        run,
        capsys,
        "--physics-model",
        "tuned",
        "--params-from",
        str(published / "ft1_scores.json"),
    )
    assert "--physics-model published" in err
    err = _refused(run, capsys, "--params-from", str(tuned / "ft1_scores.json"))
    assert "--physics-model tuned" in err
    old = json.loads((published / "ft1_scores.json").read_text())
    del old["conventions"]["physics_model"]
    (published / "old.json").write_text(json.dumps(old))
    assert _evaluate(run, "--params-from", str(published / "old.json"))


def test_physics_model_without_physics_is_an_error(tmp_path, capsys):
    err = _refused(
        _run(tmp_path), capsys, "--no-physics", "--physics-model", "tuned"
    )
    assert "no effect" in err


def test_objective_f1_passes_through_and_params_from_checks_it(
    tmp_path, monkeypatch, capsys
):
    from tvac.fusion import fuse

    seen = {}
    orig_tune = fuse.tune

    def spy(*args, **kwargs):
        seen["objective"] = kwargs.get("objective")
        return orig_tune(*args, **kwargs)

    monkeypatch.setattr(fuse, "tune", spy)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    validated, final = (
        _run(tmp_path / "a", "hdf5"),
        _run(tmp_path / "b", "hdf5", val_none=True),
    )
    out = _evaluate(validated, "--no-physics", "--objective", "f1")
    assert seen["objective"] == "f1"
    assert out["conventions"]["objective"] == "f1"

    donor = str(validated / "ft1_scores.json")
    err = _refused(final, capsys, "--no-physics", "--params-from", donor)
    assert "--objective f1" in err
    reused = _evaluate(
        final, "--no-physics", "--objective", "f1", "--params-from", donor
    )
    assert reused["conventions"]["objective"] == "f1"

    old = json.loads((validated / "ft1_scores.json").read_text())
    del old["conventions"]["objective"]
    (validated / "legacy.json").write_text(json.dumps(old))
    assert (
        _evaluate(
            final,
            "--no-physics",
            "--params-from",
            str(validated / "legacy.json"),
        )["conventions"]["objective"]
        == "recall"
    )


def test_tune_on_dev_respects_no_score_heldout(tmp_path, monkeypatch):
    run = _run(tmp_path, "hdf5")
    _with_dev(run, monkeypatch)
    out = _evaluate(
        run,
        "--no-physics",
        "--tune-on",
        "dev",
        "--score-dev",
        "--no-score-heldout",
    )
    assert "cacophony-dev" in out["scores"]
    assert "cacophony-heldout" not in out["scores"]
