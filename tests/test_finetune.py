"""Unit tests for v9 Pillar 2 cross-region few-shot fine-tuning kit."""

from __future__ import annotations

import json

import numpy as np

from tvac import cli
from tvac.models import finetune


def test_finetune_fewshot_exports_safetensors_json_and_ood(tmp_path):
    rng = np.random.default_rng(0)
    n = 12
    ds = finetune.FewShotDataset(
        tubes=rng.random((n, 16, 3, 48, 48), dtype=np.float32),
        physics=rng.normal(0.0, 1.0, size=(n, 76)).astype(np.float32),
        labels=np.array([0, 1, 2] * 4, dtype=np.int64),
        class_names=("fox", "otter", "wombat"),
        clip_ids=np.arange(n, dtype=np.int64),
    )
    out = tmp_path / "regional_model"
    summary = finetune.finetune_fewshot(
        ds,
        base_checkpoint=None,
        arch="convnext-atto",
        out_dir=out,
        epochs=2,
        batch_size=4,
        export_onnx=False,
        device="cpu",
        seed=0,
    )
    assert summary["classes"] == ["fox", "otter", "wombat"]
    assert summary["n_tracks"] == n
    assert (out / "model.safetensors").is_file()
    assert (out / "model.json").is_file()
    assert (out / "ood_knn.npz").is_file()
    assert (out / "ood_physics.npz").is_file()
    meta = json.loads((out / "model.json").read_text())
    assert meta["labels"] == ["fox", "otter", "wombat"]
    assert meta["cosine_head"] is True


def test_cli_parses_finetune_subcommand(tmp_path):
    args = cli.build_parser().parse_args(
        [
            "finetune",
            "--data-dir",
            str(tmp_path),
            "--out",
            str(tmp_path / "out"),
            "--classes",
            "fox",
            "wombat",
            "--epochs",
            "5",
        ]
    )
    assert args.classes == ["fox", "wombat"]
    assert args.epochs == 5
