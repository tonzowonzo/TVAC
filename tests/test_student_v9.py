"""Unit tests for v9 student CosineClassifier and physics regularization."""

from __future__ import annotations

import torch

from tvac.models import student as student_lib


def test_cosine_classifier_bounds_logits_for_extreme_norms():
    head = student_lib.CosineClassifier(
        in_features=32, n_classes=20, init_scale=16.0, max_scale=64.0
    )
    x_small = torch.randn(4, 32)
    x_huge = x_small * 1e4
    lg_small = head(x_small)
    lg_huge = head(x_huge)
    assert lg_small.shape == (4, 20)
    assert torch.allclose(lg_small, lg_huge, atol=1e-4)
    assert float(lg_huge.abs().max()) <= 16.01


def test_build_student_cosine_head_and_physics_reg_train_eval():
    torch.manual_seed(0)
    mdl = student_lib.build_student(
        "convnext-atto",
        n_classes=20,
        n_physics=76,
        max_frames=16,
        pretrained=False,
        cosine_head=True,
        physics_noise=0.15,
        physics_feature_dropout=0.10,
    )
    x = torch.rand(2, 16, 3, 48, 48)
    p = torch.randn(2, 76)

    # Train mode: stochastic physics noise/dropout + backward pass work cleanly.
    mdl.train()
    out1 = mdl(x, p)
    out2 = mdl(x, p)
    assert out1.shape == (2, 20)
    assert not torch.allclose(out1, out2)
    out1.sum().backward()

    # Eval mode: strictly deterministic.
    mdl.eval()
    with torch.no_grad():
        e1, emb1 = mdl.forward_features(x, p)
        e2, emb2 = mdl.forward_features(x, p)
    assert torch.allclose(e1, e2, atol=1e-6)
    assert torch.allclose(emb1, emb2, atol=1e-6)


def test_cosine_classifier_bf16_autocast_and_min_scale():
    head = student_lib.CosineClassifier(
        in_features=32, n_classes=19, init_scale=16.0, min_scale=4.0
    )
    # Force log_scale well below log(min_scale) to verify lower clamp.
    with torch.no_grad():
        head.log_scale.fill_(-5.0)
    x = torch.randn(4, 32) * 1e-4
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = head(x)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    # Normalized cosine similarity with scale clamped to min_scale=4.0.
    assert float(logits.abs().max()) <= 4.01
    assert float(logits.abs().max()) > 0.1
