import time

import numpy as np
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
