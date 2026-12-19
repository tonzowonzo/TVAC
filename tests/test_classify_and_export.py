import json
import pathlib
import types

import numpy as np
import pytest
import torch
from torch import nn

from tvac import cli
from tvac.data import classes
from tvac.data import hdf5
from tvac.features import physics
from tvac.models import augment
from tvac.models import classify
from tvac.models import export
from tvac.models import head as head_lib
from tvac.models import vjepa


class _TinyEncoder(nn.Module):
    """Minimal ViT-like encoder returning `(B, 16 * 14 * 14, 16)` tokens."""

    def __init__(self, embed_dim: int = 16) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.proj = nn.Linear(3, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, T, H, W)
        b = x.shape[0]
        grid = vjepa.INPUT_RES // vjepa.PATCH
        t = augment.N_FRAMES // vjepa.TUBELET
        mean_rgb = x.mean(dim=(2, 3, 4))  # (B, 3)
        tok = self.proj(mean_rgb).unsqueeze(1).expand(b, t * grid * grid, -1)
        return tok.contiguous()


def _synthetic_clip() -> hdf5.Clip:
    thermals = np.full((20, 120, 160), 29000, dtype=np.uint16)
    thermals[:, 50:70, 70:90] = 30000
    regions_a = np.array(
        [[70, 50, 90, 70, f, 400, 0] for f in range(10)], dtype=np.int64
    )
    regions_b = np.array(
        [[20, 20, 36, 36, f, 200, 0] for f in range(5, 15)], dtype=np.int64
    )
    tracks = (
        hdf5.HdfTrack(
            id=1, regions=regions_a, human_tags=("possum",), ai_tag=None
        ),
        hdf5.HdfTrack(id=2, regions=regions_b, human_tags=(), ai_tag=None),
    )
    return hdf5.Clip(
        id=42,
        thermals=thermals,
        ffc_frames=np.array([], dtype=np.int64),
        start_time="2024-06-01T21:30:00+12:00",
        model="lepton3.5",
        tracks=tracks,
    )


def test_published_safetensors_loads_like_the_pt_checkpoint(tmp_path):
    from safetensors.torch import save_file

    from tvac.models import train

    torch.manual_seed(0)
    enc, hd = nn.Linear(3, 4), nn.Linear(4, 2)
    ema = {"encoder.weight": torch.full((4, 3), 0.5)}
    torch.save(
        {"encoder": enc.state_dict(), "head": hd.state_dict(), "ema": ema},
        tmp_path / "ft1.pt",
    )
    flat = {f"encoder.{k}": v for k, v in enc.state_dict().items()}
    flat["encoder.weight"] = ema["encoder.weight"]
    flat.update({f"head.{k}": v for k, v in hd.state_dict().items()})
    save_file(flat, str(tmp_path / "model.safetensors"))

    nested = train.read_checkpoint(tmp_path / "model.safetensors")
    assert set(nested) == {"encoder", "head", "ema"} and nested["ema"] == {}
    assert set(nested["head"]) == {"weight", "bias"}
    loaded = {}
    for name in ("ft1.pt", "model.safetensors"):
        e, h = nn.Linear(3, 4), nn.Linear(4, 2)
        train.load_for_inference(str(tmp_path / name), e, h)
        loaded[name] = (e.weight.detach().clone(), h.weight.detach().clone())
    assert torch.equal(loaded["ft1.pt"][0], ema["encoder.weight"])
    assert torch.equal(loaded["ft1.pt"][0], loaded["model.safetensors"][0])
    assert torch.equal(loaded["ft1.pt"][1], loaded["model.safetensors"][1])

    save_file(
        {"stray.weight": torch.zeros(1)}, str(tmp_path / "bad.safetensors")
    )
    with pytest.raises(ValueError, match="unexpected tensor"):
        train.read_checkpoint(tmp_path / "bad.safetensors")


def test_classify_clip_returns_per_track_predictions(tmp_path):
    enc = _TinyEncoder(embed_dim=16).eval()
    n_tokens = vjepa.n_cells(augment.N_FRAMES, vjepa.INPUT_RES, "foveated")
    hd = head_lib.TokenHead(
        len(classes.CLASSES),
        n_tokens,
        d_in=16,
        d=16,
        n_physics=len(physics.TOKEN_COLUMNS),
    ).eval()
    model = classify.LoadedModel(
        encoder=enc, head=hd, pool="foveated", has_physics=True
    )
    clip = _synthetic_clip()

    rows = classify.classify_clip(clip, model, min_window=32, top_k=3)
    assert len(rows) == 2
    assert rows[0]["clip_id"] == 42
    assert rows[0]["track_id"] == 1
    assert rows[0]["label"] in classes.CLASSES
    assert len(rows[0]["top_k"]) == 3
    assert rows[0]["human_tags"] == ["possum"]

    scores_file = tmp_path / "ft2_scores.json"
    scores_file.write_text(json.dumps({"params": {"clip_beta": 1.0}}))
    pooled_rows = classify.classify_clip(
        clip, model, min_window=32, scores_path=scores_file, top_k=2
    )
    assert len(pooled_rows) == 2
    assert len(pooled_rows[0]["top_k"]) == 2


def test_resolve_checkpoint_handles_local_and_cached_r2(tmp_path, monkeypatch):
    ckpt = tmp_path / "ft2.pt"
    ckpt.write_bytes(b"ok")
    assert classify.resolve_checkpoint(ckpt) == ckpt

    with pytest.raises(FileNotFoundError):
        classify.resolve_checkpoint(tmp_path / "missing.pt")

    cached = tmp_path / "cache" / "runs" / "v7_s0" / "ft2.pt"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"cached")
    assert (
        classify.resolve_checkpoint(
            "r2:runs/v7_s0/ft2.pt", cache_dir=tmp_path / "cache"
        )
        == cached
    )

    monkeypatch.setenv("R2_ENV_FILE", str(tmp_path / "no.env"))
    for k in (
        "R2_BUCKET",
        "R2_ACCOUNT_ID",
        "R2_ENDPOINT",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
    ):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError, match="r2: checkpoint URIs require"):
        classify.resolve_checkpoint(
            "r2:runs/v7_s0/other.pt", cache_dir=tmp_path / "cache"
        )


def test_resolve_checkpoint_handles_hf_uri(tmp_path, monkeypatch):
    import sys

    calls: list[dict[str, object]] = []
    fake_file = tmp_path / "model.onnx"
    fake_file.write_bytes(b"onnx")

    def _fake_download(
        *,
        repo_id: str,
        filename: str,
        revision: str | None = None,
        cache_dir: str | None = None,
    ) -> str:
        calls.append(
            {
                "repo_id": repo_id,
                "filename": filename,
                "revision": revision,
                "cache_dir": cache_dir,
            }
        )
        return str(fake_file)

    fake_mod = types.SimpleNamespace(hf_hub_download=_fake_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    out = classify.resolve_checkpoint(
        "hf://tonzowonzo/TVAC@v0.8.1/student_atto_pi/model.onnx",
        cache_dir=tmp_path / "cache",
    )
    assert out == fake_file
    assert calls == [
        {
            "repo_id": "tonzowonzo/TVAC",
            "filename": "student_atto_pi/model.onnx",
            "revision": "v0.8.1",
            "cache_dir": str(tmp_path / "cache" / "hf"),
        }
    ]

    out_default = classify.resolve_checkpoint(
        "hf://tonzowonzo/TVAC/teacher_v8_L/model.safetensors",
        cache_dir=tmp_path / "cache",
    )
    assert out_default == fake_file
    assert calls[-1]["revision"] is None
    assert calls[-1]["filename"] == "teacher_v8_L/model.safetensors"

    with pytest.raises(ValueError, match="invalid hf:// URI"):
        classify.resolve_checkpoint("hf://tonzowonzo/TVAC")


def test_exportable_wrapper_and_benchmark_on_cpu():
    enc = _TinyEncoder(embed_dim=16).eval()
    n_tokens = vjepa.n_cells(augment.N_FRAMES, vjepa.INPUT_RES, "grid")
    hd = head_lib.TokenHead(
        len(classes.CLASSES),
        n_tokens,
        d_in=16,
        d=16,
        n_physics=len(physics.TOKEN_COLUMNS),
    ).eval()
    wrapper = export.ExportableTVAC(enc, hd, pool="grid").eval()
    x = torch.randint(
        0, 256, (2, augment.N_FRAMES, 3, 48, 48), dtype=torch.uint8
    )
    ph = torch.zeros((2, len(physics.TOKEN_COLUMNS)), dtype=torch.float32)
    logits = wrapper(x, ph)
    assert logits.shape == (2, len(classes.CLASSES))

    rows = export.benchmark_model(
        enc,
        hd,
        pool="grid",
        device="cpu",
        batch_sizes=(1,),
        warmup=1,
        iters=1,
        has_physics=True,
    )
    assert len(rows) == 1
    assert rows[0]["batch_size"] == 1
    assert rows[0]["tracks_per_s"] > 0
    assert rows[0]["peak_vram_mb"] is None


def test_cli_parser_parses_subcommands():
    parser = cli.build_parser()
    a = parser.parse_args(
        ["classify", "--checkpoint", "ft2.pt", "--json", "clip.hdf5"]
    )
    assert a.command == "classify"
    assert a.clips == [pathlib.Path("clip.hdf5")]

    b = parser.parse_args(
        ["benchmark", "--pool", "grid", "--batch-sizes", "1", "4"]
    )
    assert b.command == "benchmark"
    assert b.batch_sizes == [1, 4]

    c = parser.parse_args(["export-onnx", "--out", "model.onnx"])
    assert c.command == "export-onnx"
    assert c.out == pathlib.Path("model.onnx")
    assert isinstance(
        types.SimpleNamespace(a=a, b=b, c=c), types.SimpleNamespace
    )
