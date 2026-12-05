import importlib.util
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import pytest
import torch

from tvac.data import classes
from tvac.features import physics
from tvac.models import distill
from tvac.models import student


@pytest.mark.parametrize("size", ["nano", "small"])
def test_thermal_student_forward_with_and_without_physics(size):
    n_cls = len(classes.CLASSES)
    n_phys = len(physics.TOKEN_COLUMNS)
    m = student.ThermalStudent(
        n_cls, size=size, n_physics=n_phys, max_frames=16
    )
    train_ph = torch.randn(32, n_phys)
    train_ph[0, 3] = float("nan")
    train_ph[1, 5] = float("inf")
    m.set_physics_norm(train_ph)
    m.eval()

    x = torch.randint(0, 256, (2, 16, 3, 48, 48), dtype=torch.uint8)
    ph = torch.randn(2, n_phys)
    ph[0, :] = float("nan")  # All-missing physics track must stay finite.
    logits, emb = m.forward_features(x, ph)
    assert logits.shape == (2, n_cls)
    assert emb.shape[0] == 2
    assert torch.isfinite(logits).all()

    with pytest.raises(ValueError, match="physics features"):
        m(x, None)

    m_no_phys = student.ThermalStudent(
        n_cls, size=size, n_physics=0, max_frames=16
    ).eval()
    out = m_no_phys(x)
    assert out.shape == (2, n_cls)
    assert torch.isfinite(out).all()


def test_nano_student_param_budget_and_cpu_latency():
    m = student.ThermalStudent(
        len(classes.CLASSES),
        size="nano",
        n_physics=len(physics.TOKEN_COLUMNS),
        max_frames=16,
    ).eval()
    n_params = sum(p.numel() for p in m.parameters())
    assert 0.5e6 < n_params < 3.0e6

    x = torch.randint(0, 256, (1, 16, 3, 48, 48), dtype=torch.uint8)
    ph = torch.zeros(1, len(physics.TOKEN_COLUMNS))
    with torch.no_grad():
        _ = m(x, ph)
        t0 = time.perf_counter()
        _ = m(x, ph)
        ms = (time.perf_counter() - t0) * 1000.0
    assert ms > 0.0


def test_distill_loss_handles_labelled_unlabelled_and_mixed_batches():
    b, c = 6, len(classes.CLASSES)
    s_logits = torch.randn(b, c, requires_grad=True)
    t_logits = torch.randn(b, c)
    log_prior = torch.zeros(c)

    # Pure unlabelled batch (labels < 0): pure KL distillation.
    loss_u = distill.distill_loss(
        s_logits, t_logits, torch.full((b,), -1, dtype=torch.long), log_prior
    )
    assert torch.isfinite(loss_u) and loss_u.item() > 0

    # Zero KL when student == teacher on unlabelled batch.
    loss_zero = distill.distill_loss(
        t_logits.clone(),
        t_logits,
        torch.full((b,), -1, dtype=torch.long),
        log_prior,
    )
    assert loss_zero.item() == pytest.approx(0.0, abs=1e-5)

    # Mixed labelled + unlabelled batch propagates gradients cleanly.
    labels = torch.tensor([0, 3, -1, 5, -1, 1], dtype=torch.long)
    loss_m = distill.distill_loss(
        s_logits, t_logits, labels, log_prior, alpha=0.6, temperature=2.5
    )
    loss_m.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()

    # Feature-hint cosine loss is 0 for identical embeddings.
    emb = torch.randn(b, 32)
    assert distill.feature_hint_loss(emb, emb).item() == pytest.approx(
        0.0, abs=1e-5
    )
    assert np.isfinite(loss_m.item())


@pytest.mark.parametrize("arch", ["convnext-atto", "resnet18d"])
def test_pretrained_student_offline_forward_and_factory(arch):
    n_cls = len(classes.CLASSES)
    n_phys = len(physics.TOKEN_COLUMNS)
    m = student.build_student(
        arch, n_cls, n_physics=n_phys, max_frames=16, pretrained=False
    )
    assert isinstance(m, student.PretrainedThermalStudent)
    m.set_physics_norm(torch.randn(16, n_phys))
    m.eval()
    x = torch.randint(0, 256, (2, 16, 3, 48, 48), dtype=torch.uint8)
    ph = torch.randn(2, n_phys)
    ph[0, :] = float("nan")
    logits, emb = m.forward_features(x, ph)
    assert logits.shape == (2, n_cls)
    assert emb.shape[0] == 2
    assert torch.isfinite(logits).all()


def _load_distill_script():
    root = pathlib.Path(__file__).resolve().parents[1]
    path = root / "scripts" / "distill.py"
    spec = importlib.util.spec_from_file_location("tvac_distill_script", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_distill_dataset_and_cli_smoke(tmp_path, monkeypatch):
    distill_mod = _load_distill_script()
    n_cls = len(classes.CLASSES)
    n_phys = len(physics.TOKEN_COLUMNS)

    tubes = np.random.randint(0, 256, (4, 48, 3, 56, 56), dtype=np.uint8)
    lengths = np.full(4, 32, dtype=np.int64)
    labels = np.array([0, 1, -1, 2], dtype=np.int64)
    t_logits = np.random.randn(4, n_cls).astype(np.float16)
    phys_arr = np.random.randn(6, n_phys).astype(np.float32)

    ds = distill_mod._DistillDataset(
        tubes,
        lengths,
        np.arange(4),
        labels,
        t_logits,
        phys_arr[:4],
        n_frames=16,
        aug=True,
        seed=7,
    )
    view, ph, lbl, tl = ds[0]
    assert view.shape == (16, 3, 48, 48)
    assert view.dtype == torch.uint8
    assert ph.shape == (n_phys,)
    assert lbl == 0
    assert tl.shape == (n_cls,)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    tracks = pd.DataFrame(
        {
            "clip": [1, 2, 3, 4, 5, 6],
            "track": [0, 0, 0, 0, 0, 0],
            "label": ["bird", "possum", "bird", "cat", "bird", "cat"],
            "label_hdf5": ["bird", "possum", None, "cat", "bird", "cat"],
            "site": [1, 2, 3, 4, 5, 6],
            "test": [False, False, False, False, True, True],
            "official": ["train", "train", "train", "train", "test", "test"],
        }
    )
    tracks.to_parquet(run_dir / "tracks.parquet")
    pd.DataFrame(phys_arr, columns=list(physics.TOKEN_COLUMNS)).to_parquet(
        run_dir / "physics.parquet"
    )
    tube_rows = np.array([0, 1, 2, 3], dtype=np.int64)
    np.save(run_dir / "tubes.npy", tubes)
    np.save(run_dir / "tube_len.npy", lengths)
    np.save(run_dir / "tube_rows.npy", tube_rows)
    crops = np.random.randint(0, 256, (6, 32, 3, 48, 48), dtype=np.uint8)
    np.save(run_dir / "crops.npy", crops)
    np.save(run_dir / "matched.npy", np.ones(6, dtype=bool))
    (run_dir / "crop_rows.json").write_text('{"mode": "test"}')

    teacher_path = tmp_path / "teacher.npz"
    np.savez(teacher_path, logits=t_logits, rows=tube_rows)

    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "distill.py",
            "--run",
            str(run_dir),
            "--teacher",
            str(teacher_path),
            "--out",
            str(out_dir),
            "--arch",
            "nano",
            "--frames",
            "16",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--workers",
            "0",
            "--device",
            "cpu",
        ],
    )
    distill_mod.main()

    assert (out_dir / "student.pt").is_file()
    assert (out_dir / "student_val_probs.npz").is_file()
    test_npz = out_dir / "student_test_probs.npz"
    assert test_npz.is_file()
    with np.load(test_npz) as z:
        probs = z["P"]
        rows = z["rows"]
    assert probs.shape == (2, n_cls)
    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-4)
    assert rows.tolist() == [4, 5]
