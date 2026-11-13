import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import pytest
import torch

from tvac import device as device_lib
from tvac.models import augment
from tvac.models import ema as ema_lib
from tvac.models import levjepa
from tvac.models import pretrain
from tvac.models import vjepa

SCRIPT = (
    pathlib.Path(__file__).parent.parent / "scripts" / "pretrain_levjepa.py"
)
needs_levjepa = pytest.mark.skipif(
    not (levjepa.ROOT / "model.py").is_file(),
    reason="third_party/levjepa submodule not checked out",
)
SMALL = pretrain.Views(num_local=2, global_size=32, local_size=16)


def _script():
    spec = importlib.util.spec_from_file_location("pretrain_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _normalised(value: float, channel: int) -> float:
    mean, std = vjepa.IMAGENET_MEAN[channel], vjepa.IMAGENET_STD[channel]
    return (value - mean) / std


def test_train_view_uses_train_frames():
    n = 40
    tube = np.zeros((48, 3, 56, 56), np.uint8)
    tube[:, 1] = np.arange(48, dtype=np.uint8)[:, None, None]
    view = augment.train_view(
        tube, n, np.random.default_rng(7), augment.V3, augment.BASE
    )
    pos = augment.train_frames(n, np.random.default_rng(7))
    np.testing.assert_array_equal(view[:, 1, 24, 24].numpy(), pos)


@pytest.mark.parametrize("n_valid", [1, 2, 5, 48])
def test_train_frames_stay_in_the_tube(n_valid):
    pos = augment.train_frames(n_valid, np.random.default_rng(0))
    assert pos.shape == (augment.N_FRAMES,)
    assert pos.min() >= 0 and pos.max() < n_valid
    assert (np.diff(pos) >= 0).all()


def test_official_test_tubes_are_refused():
    tracks = pd.DataFrame({"official": ["train", "test", "train"]})
    np.testing.assert_array_equal(
        pretrain.pretraining_rows(tracks, np.array([0, 2])), [0, 2]
    )
    with pytest.raises(ValueError, match="official-test"):
        pretrain.pretraining_rows(tracks, np.array([0, 1]))


def test_tube_clips_are_the_centre_window_of_one_tube():
    tubes = np.zeros((3, 10, 3, 56, 56), np.uint8)
    tubes[1, :, :, 4:52, 4:52] = 7
    clips = pretrain.TubeClips(tubes, np.array([10, 4, 10]), np.array([1]))
    clip = clips[0]
    assert clip.shape == (augment.N_FRAMES, 3, augment.CROP, augment.CROP)
    assert (clip == 7).all()
    with pytest.raises(ValueError, match="v3"):
        pretrain.TubeClips(tubes[:, :, 0], np.array([10] * 3), np.array([0]))
    with pytest.raises(ValueError, match="narrower"):
        pretrain.TubeClips(tubes[..., :40, :40], np.array([10] * 3), [0])
    with pytest.raises(ValueError, match="empty"):
        pretrain.TubeClips(tubes, np.array([10, 0, 10]), np.array([1]))


def test_tube_clip_frames_follow_the_torch_seed():
    tubes = np.zeros((1, 48, 3, 48, 48), np.uint8)
    tubes[0] = np.arange(48, dtype=np.uint8)[:, None, None, None]
    draws = []
    for _ in range(2):
        torch.manual_seed(3)
        clips = pretrain.TubeClips(tubes, np.array([48]), np.array([0]))
        draws.append(torch.stack([clips[0], clips[0]])[:, :, 0, 0, 0])
    torch.testing.assert_close(draws[0], draws[1])
    assert not torch.equal(draws[0][0], draws[0][1])


def test_views_share_crops_over_frames_and_jitter_only_delta_t():
    torch.manual_seed(0)
    values = (0.5, 0.3, 0.7)
    clips = torch.empty(4, 6, 3, 20, 20, dtype=torch.uint8)
    for c, v in enumerate(values):
        clips[:, :, c] = round(v * 255)
    g, loc = pretrain.ThermalViews(SMALL)(clips)
    assert g.shape == (4, 6, 3, 32, 32)
    assert loc.shape == (2, 4, 6, 3, 16, 16)
    for c, v in enumerate(values):
        want = _normalised(round(v * 255) / 255, c)
        assert torch.allclose(g[:, :, c], torch.tensor(want), atol=1e-5)
        if c:
            assert torch.allclose(
                loc[..., c, :, :], torch.tensor(want), atol=1e-5
            )
    jittered = loc[..., 0, 0, 0]
    assert not torch.allclose(jittered, jittered[0, 0, 0])
    assert torch.allclose(jittered, jittered[..., :1].expand_as(jittered))


def test_views_follow_the_frames():
    clips = torch.zeros(1, 2, 3, 20, 20, dtype=torch.uint8)
    clips[:, 1] = 255
    g, _ = pretrain.ThermalViews(SMALL)(clips)
    assert (g[0, 0] < g[0, 1]).all()


def test_keep_tokens():
    assert pretrain.keep_tokens(0.05, 224) == 10
    assert pretrain.keep_tokens(0.05, 96) == 2
    assert pretrain.keep_tokens(0.25, 224) == 49
    assert pretrain.keep_tokens(1.0, 96) == 36
    with pytest.raises(ValueError):
        pretrain.keep_tokens(0.0, 224)


def test_wsd_warms_up_holds_then_decays_to_zero():
    assert pretrain.wsd(0, 100, 10) == pytest.approx(0.25)
    assert pretrain.wsd(10, 100, 10) == 1.0
    assert pretrain.wsd(90, 100, 10) == 1.0
    assert pretrain.wsd(95, 100, 10) == pytest.approx(1 - 0.5**0.5)
    assert pretrain.wsd(100, 100, 10) == 0.0


@needs_levjepa
def test_build_rejects_unknown_size():
    with pytest.raises(ValueError, match="LeVJEPA size"):
        levjepa.build_encoder("huge")


@needs_levjepa
def test_loss_reaches_the_encoder():
    torch.manual_seed(0)
    encoder = levjepa.build_encoder("tiny")
    projector = levjepa.build_projector(encoder.embed_dim, 32, 16)
    clips = torch.randint(0, 256, (4, 4, 3, 20, 20), dtype=torch.uint8)
    g, loc = pretrain.ThermalViews(SMALL)(clips)
    parts = pretrain.loss(
        encoder, projector, levjepa.build_sigreg(), g, loc, 2, 1, 0.06
    )
    assert torch.isfinite(parts.total)
    assert parts.readout.shape == (4, encoder.embed_dim)
    parts.total.backward()
    assert encoder.patch_embed.proj.weight.grad.abs().sum() > 0


@needs_levjepa
def test_checkpointed_blocks_match_plain_ones():
    torch.manual_seed(0)
    plain = levjepa.build_encoder("tiny")
    ckpt = levjepa.build_encoder("tiny", checkpointing=True)
    ckpt.load_state_dict(plain.state_dict())
    x = torch.randn(2, 4, 3, 32, 32)
    out = []
    for enc in (plain, ckpt):
        _, patches, _ = enc(x)
        patches.square().mean().backward()
        out.append((patches, enc.blocks[0].attn.qkv.weight.grad))
    assert torch.allclose(out[0][0], out[1][0], atol=1e-6)
    assert torch.allclose(out[0][1], out[1][1], atol=1e-6)


def _run(tmp_path: pathlib.Path, n: int = 24) -> pathlib.Path:
    run = tmp_path / "run"
    run.mkdir()
    rng = np.random.default_rng(0)
    pd.DataFrame({"official": ["train"] * n}).to_parquet(run / "tracks.parquet")
    np.save(run / "tube_rows.npy", np.arange(n))
    np.save(run / "tube_len.npy", rng.integers(3, 8, n).astype(np.int16))
    np.save(
        run / "tubes.npy",
        rng.integers(0, 256, (n, 8, 3, 56, 56), dtype=np.uint8),
    )
    return run


def _flags(run, out, steps=3, *extra):
    return [
        "--run", str(run), "--out", str(out), "--size", "tiny",
        "--steps", str(steps), "--batch-size", "4", "--warmup", "1",
        "--holdout", "4", "--workers", "0", "--log-every", "1",
        "--eval-every", "3", "--save-every", "2", "--device", "cpu", *extra,
    ]  # fmt: skip


@needs_levjepa
def test_script_writes_snapshots_and_resumes(tmp_path):
    script = _script()
    run, out = _run(tmp_path), tmp_path / "out"
    script.main(_flags(run, out))
    assert {p.name for p in out.glob("step_*.pt")} == {"step_2.pt", "step_3.pt"}
    log = [json.loads(line) for line in (out / "pretrain.log").open()]
    assert [r["step"] for r in log] == [1, 2, 3]
    assert log[-1]["hold_readout_std"] > 0
    encoder = levjepa.build_encoder(levjepa.saved_size(out / "step_3.pt"))
    levjepa.load_pretrained(encoder, out / "step_3.pt")

    last = torch.load(out / "last.pt", weights_only=True)
    last["step"] = 2
    torch.save(last, out / "last.pt")
    script.main(_flags(run, out))
    assert torch.load(out / "last.pt", weights_only=True)["step"] == 3
    log = [json.loads(line) for line in (out / "pretrain.log").open()]
    assert [r["step"] for r in log] == [1, 2, 3, 3]
    script.main(_flags(run, out))
    assert len((out / "pretrain.log").read_text().splitlines()) == 4

    with pytest.raises(SystemExit, match="other settings"):
        script.main(_flags(run, out, 3, "--lam", "0.1"))


@needs_levjepa
def test_script_refuses_other_settings_before_the_first_save(tmp_path):
    script = _script()
    run, out = _run(tmp_path), tmp_path / "out"
    out.mkdir()
    (out / "config.json").write_text(json.dumps({"steps": 99}))
    with pytest.raises(SystemExit, match="other settings"):
        script.main(_flags(run, out))
    assert not (out / "pretrain.log").exists()


@needs_levjepa
def test_script_runs_without_held_out_tubes(tmp_path):
    script = _script()
    run, out = _run(tmp_path), tmp_path / "out"
    script.main(_flags(run, out, 2, "--holdout", "0"))
    log = [json.loads(line) for line in (out / "pretrain.log").open()]
    assert [r["step"] for r in log] == [1, 2]
    assert "hold_inv" not in log[-1]


def test_holdout_keeps_whole_batches(tmp_path):
    script = _script()
    tubes = np.zeros((10, 6, 3, 56, 56), np.uint8)
    lengths = np.full(10, 6)
    shape = (augment.N_FRAMES, 3, augment.CROP, augment.CROP)
    assert script.holdout_clips(tubes, lengths, np.arange(10), 4).shape == (
        8,
        *shape,
    )
    assert script.holdout_clips(tubes, lengths, np.arange(3), 4).shape == (
        3,
        *shape,
    )


def test_ema_without_warmup_uses_the_full_decay():
    p = torch.nn.Parameter(torch.zeros(1))
    ema = ema_lib.Ema([p], 0.9, warmup=False)
    with torch.no_grad():
        p.fill_(1.0)
    ema.update(0)
    torch.testing.assert_close(ema.shadow[0], torch.tensor([0.1]))


@needs_levjepa
@pytest.mark.skipif(
    device_lib.default() == "cpu", reason="needs a CUDA or MPS device"
)
def test_holdout_stats_leave_the_device_rng_alone():
    script = _script()
    dev = torch.device(device_lib.default())
    encoder = levjepa.build_encoder("tiny").to(dev)
    projector = levjepa.build_projector(encoder.embed_dim, 32, 16).to(dev)
    clips = torch.randint(0, 256, (2, 4, 3, 48, 48), dtype=torch.uint8)
    views = pretrain.ThermalViews(SMALL).to(dev)
    ema = ema_lib.Ema(encoder.parameters(), 0.9)
    torch.manual_seed(1)
    torch.rand(4, device=dev)
    want = torch.rand(4, device=dev)
    torch.manual_seed(1)
    torch.rand(4, device=dev)
    script.holdout_stats(
        encoder,
        ema,
        projector,
        levjepa.build_sigreg().to(dev),
        views,
        clips,
        (2, 1),
        0.06,
        2,
        seed=5,
    )
    torch.testing.assert_close(torch.rand(4, device=dev), want)
