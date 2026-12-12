import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd

from tvac.data import classes


def _load_script():
    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "scripts"
        / "evaluate_v8.py"
    )
    spec = importlib.util.spec_from_file_location("evaluate_v8", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fold_19_to_18_and_18_to_16_conserve_probability():
    mod = _load_script()
    rng = np.random.default_rng(0)
    raw = rng.dirichlet(np.ones(19), size=10)
    p18 = mod.fold_19_to_18(raw)
    assert p18.shape == (10, 18)
    assert np.allclose(p18.sum(axis=1), 1.0)
    fp19 = classes.V8_CLASSES.index("false-positive")
    ins19 = classes.V8_CLASSES.index("insect")
    fp18 = classes.CACOPHONY_V8_CLASSES.index("false-positive")
    assert np.allclose(p18[:, fp18], raw[:, fp19] + raw[:, ins19])

    p16 = mod.fold_18_to_16(p18)
    assert p16.shape == (10, 16)
    assert np.allclose(p16.sum(axis=1), 1.0)
    bird18 = classes.CACOPHONY_V8_CLASSES.index("bird")
    chk18 = classes.CACOPHONY_V8_CLASSES.index("chicken")
    weka18 = classes.CACOPHONY_V8_CLASSES.index("weka")
    bird16 = classes.CACOPHONY_CLASSES.index("bird")
    assert np.allclose(
        p16[:, bird16], p18[:, bird18] + p18[:, chk18] + p18[:, weka18]
    )


def test_evaluate_v8_cli_end_to_end(tmp_path):
    v8 = classes.CACOPHONY_V8_CLASSES
    rows = []
    for i in range(36):
        c = v8[i % len(v8)]
        rows.append(
            {
                "clip": 1000 + i,
                "track": 0,
                "track_id": 5000 + i,
                "label_hdf5": c,
                "site": f"cam_{i % 6}",
                "official": "test",
                "cacophony_test": True,
            }
        )
    tracks_path = tmp_path / "tracks.parquet"
    pd.DataFrame(rows).to_parquet(tracks_path, index=False)

    # Teacher gets 100% right; student misses 2 tracks.
    p_teacher = np.full((36, 19), 0.001, dtype=np.float32)
    p_student = np.full((36, 19), 0.001, dtype=np.float32)
    for i in range(36):
        c19 = classes.V8_CLASSES.index(v8[i % len(v8)])
        p_teacher[i, c19] = 0.98
        p_student[i, c19 if i >= 2 else (c19 + 1) % 19] = 0.98
    p_teacher /= p_teacher.sum(axis=1, keepdims=True)
    p_student /= p_student.sum(axis=1, keepdims=True)

    t_npz = tmp_path / "teacher.npz"
    s_npz = tmp_path / "student.npz"
    np.savez(t_npz, P=p_teacher, rows=np.arange(36, dtype=np.int64))
    np.savez(s_npz, P=p_student, rows=np.arange(36, dtype=np.int64))

    out_dir = tmp_path / "eval_out"
    script = (
        pathlib.Path(__file__).resolve().parents[1]
        / "scripts"
        / "evaluate_v8.py"
    )
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--tracks",
            str(tracks_path),
            "--run",
            f"v8_L={t_npz}",
            "--run",
            f"atto={s_npz}",
            "--out",
            str(out_dir),
            "--bootstrap",
            "50",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    scores = json.loads((out_dir / "v8_scores.json").read_text())
    assert scores["models"]["v8_L"]["cls18"]["macro_f1"] == 100.0
    assert scores["models"]["atto"]["cls18"]["macro_f1"] < 100.0
    assert "v8_L_vs_atto" in scores["paired_bootstrap_18"]
    assert (out_dir / "v8_summary.md").is_file()
    assert (out_dir / "v8_L_cm18.png").is_file()
    assert (out_dir / "atto_cm18.png").is_file()


def test_prior_tau_rescales_balanced_probs():
    mod = _load_script()
    probs = np.full((2, 19), 1.0 / 19.0, dtype=np.float64)
    prior = np.ones(19, dtype=np.float64)
    prior[0] = 100.0
    prior /= prior.sum()

    unchanged = mod.apply_prior_tau(probs, prior, 0.0)
    assert np.allclose(unchanged, probs)

    rescaled = mod.apply_prior_tau(probs, prior, 1.0)
    assert np.allclose(rescaled.sum(axis=1), 1.0)
    assert np.allclose(rescaled[0], prior)
    assert rescaled.argmax(axis=1).tolist() == [0, 0]


def test_evaluate_v8_cli_with_clip_pool(tmp_path):
    # Two tracks in the same clip: track 0 is confident mustelid, track 1 is
    # uncertain rodent (0.45) vs mustelid (0.40) -> clip_pool flips track 1 to
    # mustelid!
    must19 = classes.V8_CLASSES.index("mustelid")
    rod19 = classes.V8_CLASSES.index("rodent")
    rows = [
        {
            "clip": 777,
            "track": 0,
            "track_id": 1,
            "label_hdf5": "mustelid",
            "site": "cam_0",
            "official": "test",
            "cacophony_test": True,
        },
        {
            "clip": 777,
            "track": 1,
            "track_id": 2,
            "label_hdf5": "mustelid",
            "site": "cam_0",
            "official": "test",
            "cacophony_test": True,
        },
    ]
    tracks_path = tmp_path / "tracks.parquet"
    pd.DataFrame(rows).to_parquet(tracks_path, index=False)

    p = np.full((2, 19), 0.005, dtype=np.float32)
    p[0, must19] = 0.90
    p[1, rod19] = 0.45
    p[1, must19] = 0.40
    p /= p.sum(axis=1, keepdims=True)
    npz = tmp_path / "m.npz"
    np.savez(npz, P=p, rows=np.array([0, 1], dtype=np.int64))

    script = (
        pathlib.Path(__file__).resolve().parents[1]
        / "scripts"
        / "evaluate_v8.py"
    )
    out_raw = tmp_path / "raw"
    out_pool = tmp_path / "pool"
    for out_d, extra in [(out_raw, []), (out_pool, ["--clip-beta", "1.0"])]:
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--tracks",
                str(tracks_path),
                "--run",
                f"m={npz}",
                "--out",
                str(out_d),
                "--bootstrap",
                "10",
                *extra,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    s_raw = json.loads((out_raw / "v8_scores.json").read_text())
    s_pool = json.loads((out_pool / "v8_scores.json").read_text())
    assert s_raw["models"]["m"]["cls18"]["acc"] == 50.0
    assert s_pool["models"]["m"]["cls18"]["acc"] == 100.0
