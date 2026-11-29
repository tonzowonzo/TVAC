import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

SCRIPT = pathlib.Path(__file__).parent.parent / "scripts" / "ensemble.py"


def _script():
    spec = importlib.util.spec_from_file_location("ensemble_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_average_probs_is_renormalised_geometric_mean():
    script = _script()
    a = np.array([[0.8, 0.2], [0.1, 0.9]], np.float32)
    b = np.array([[0.2, 0.8], [0.1, 0.9]], np.float32)
    got = script.average_probs([a, b])
    np.testing.assert_allclose(got[0], [0.5, 0.5], atol=1e-5)
    np.testing.assert_allclose(got[1], [0.1, 0.9], atol=1e-5)
    assert script.average_probs([a[:0], b[:0]]).shape == (0, 2)
    with pytest.raises(ValueError, match="shapes differ"):
        script.average_probs([a, b[:1]])


def test_ensemble_script_writes_run_directory_and_checks_rows(tmp_path):
    script = _script()
    r1, r2, out = tmp_path / "r1", tmp_path / "r2", tmp_path / "ens"
    for r, p_test in (
        (r1, np.array([[0.8, 0.2], [0.2, 0.8]], np.float32)),
        (r2, np.array([[0.2, 0.8], [0.2, 0.8]], np.float32)),
    ):
        r.mkdir()
        pd.DataFrame({"clip": [1, 2]}).to_parquet(r / "tracks.parquet")
        np.save(r / "crops.npy", np.zeros((2, 1, 1, 1), np.uint8))
        np.save(r / "matched.npy", np.ones(2, bool))
        np.save(r / "tube_rows.npy", np.array([0]))
        np.savez(
            r / "ft2_val_probs.npz",
            P=np.zeros((0, 2), np.float32),
            rows=np.zeros(0, int),
            val_rows=np.zeros(0, int),
            pool="foveated",
        )
        np.savez(
            r / "ft2_test_probs.npz",
            P=p_test,
            rows=np.array([0, 1]),
        )
    out.mkdir()
    (out / "crops.npy").symlink_to(tmp_path / "missing_crops.npy")
    script.main(
        ["--runs", str(r1), str(r2), "--checkpoint", "ft2", "--out", str(out)]
    )
    assert (out / "tracks.parquet").is_symlink()
    assert (out / "crops.npy").is_symlink() and (out / "crops.npy").exists()
    with np.load(out / "ft2_test_probs.npz") as z:
        np.testing.assert_allclose(z["P"][0], [0.5, 0.5], atol=1e-5)
        np.testing.assert_allclose(z["P"][1], [0.2, 0.8], atol=1e-5)
        assert len(z["ensemble_members"]) == 2
    with np.load(out / "ft2_val_probs.npz") as z:
        assert str(z["pool"]) == "foveated"

    np.savez(
        r2 / "ft2_test_probs.npz",
        P=np.array([[0.2, 0.8], [0.2, 0.8]], np.float32),
        rows=np.array([0, 2]),
    )
    with pytest.raises(ValueError, match="different track rows"):
        script.main(
            [
                "--runs",
                str(r1),
                str(r2),
                "--checkpoint",
                "ft2",
                "--out",
                str(tmp_path / "bad"),
            ]
        )

    np.savez(
        r2 / "ft2_test_probs.npz",
        P=np.array([[0.2, 0.8], [0.2, 0.8]], np.float32),
        rows=np.array([0, 1]),
    )
    np.savez(
        r2 / "ft2_val_probs.npz",
        P=np.zeros((0, 2), np.float32),
        rows=np.zeros(0, int),
        val_rows=np.zeros(0, int),
        pool="grid",
    )
    with pytest.raises(ValueError, match="different 'pool' metadata"):
        script.main(
            [
                "--runs",
                str(r1),
                str(r2),
                "--checkpoint",
                "ft2",
                "--out",
                str(tmp_path / "bad_meta"),
            ]
        )
