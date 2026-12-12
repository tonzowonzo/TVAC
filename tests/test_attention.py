import numpy as np
import pytest
import torch
from torch import nn

from tvac.data import classes
from tvac.data import hdf5
from tvac.features import physics
from tvac.models import attention
from tvac.models import augment
from tvac.models import classify
from tvac.models import head as head_lib
from tvac.models import vjepa


class _TinyEncoder(nn.Module):
    def __init__(self, embed_dim: int = 16) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(
        self, x: torch.Tensor, masks: torch.Tensor | None = None
    ) -> torch.Tensor:
        b = x.shape[0]
        n = (
            masks.shape[1]
            if masks is not None
            else (x.shape[2] // vjepa.TUBELET)
            * (x.shape[3] // vjepa.PATCH) ** 2
        )
        return torch.zeros((b, n, self.embed_dim), device=x.device)


def test_unpack_attention_preserves_mass_for_grid_and_foveated():
    n_t, grid = 16, 14
    for pool in ("grid", "foveated"):
        n_tok = vjepa.n_cells(augment.N_FRAMES, vjepa.INPUT_RES, pool)
        w = np.full(n_tok, 1.0 / n_tok, dtype=np.float32)
        hm = attention.unpack_attention(w, n_t, grid, pool)
        assert hm.shape == (n_t, grid, grid)
        assert np.isclose(hm.sum(), 1.0, atol=1e-5)

    with pytest.raises(ValueError, match="unknown pool"):
        attention.unpack_attention(np.ones(10, np.float32), n_t, grid, "bogus")


def test_refine_regions_shifts_and_trims_dead_edges():
    regs = np.array(
        [[40, 40, 56, 56, f, 20, 0] for f in range(16)], dtype=np.int64
    )
    heat = np.zeros((16, 14, 14), dtype=np.float32)
    # Active only in tubelets 4..11, concentrated at (x=10, y=3)
    heat[4:12, 3, 10] = 1.0 / 8.0
    attn = attention.AttentionMap(
        probs=np.ones(17, np.float32) / 17.0,
        heatmap=heat,
        temporal=heat.sum(axis=(1, 2)),
        centroid_xy=(10.0, 3.0),
        offset_cells=float(np.hypot(10.0 - 6.5, 3.0 - 6.5)),
        border_mass=0.0,
        phys_weight=0.0,
    )
    refined, (dx, dy) = attention.refine_regions(
        regs, attn, (120, 160), min_window=32, active_thresh=0.2
    )
    assert dx > 0 and dy < 0
    assert len(refined) == 8
    assert refined[0, 4] == 4 and refined[-1, 4] == 11
    assert refined[0, 0] == 40 + dx and refined[0, 1] == 40 + dy


def test_refine_regions_zooms_out_when_border_mass_high():
    regs = np.array(
        [[40, 40, 60, 60, f, 20, 0] for f in range(8)], dtype=np.int64
    )
    heat = np.zeros((16, 14, 14), dtype=np.float32)
    heat[:, 0, 7] = 0.5 / 16.0
    heat[:, 13, 7] = 0.5 / 16.0
    attn = attention.AttentionMap(
        probs=np.ones(17, np.float32) / 17.0,
        heatmap=heat,
        temporal=heat.sum(axis=(1, 2)),
        centroid_xy=(6.5, 6.5),
        offset_cells=0.0,
        border_mass=1.0,
        phys_weight=0.0,
    )
    refined, (dx, dy) = attention.refine_regions(
        regs,
        attn,
        (120, 160),
        border_zoom_thresh=0.3,
        zoom_out_scale=1.5,
    )
    assert (dx, dy) == (0, 0)
    assert int(refined[0, 2] - refined[0, 0]) == 30
    assert int(refined[0, 3] - refined[0, 1]) == 30


def test_track_attention_runs_end_to_end_with_token_head():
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
    thermals = np.full((24, 120, 160), 29000, dtype=np.uint16)
    regs = np.array(
        [[50, 40, 66, 56, f, 20, 0] for f in range(20)], dtype=np.int64
    )
    clip = hdf5.Clip(
        id=1,
        start_time="2024-01-01T00:00:00Z",
        model="lepton3.5",
        thermals=thermals,
        ffc_frames=np.array([], dtype=np.int64),
        tracks=[],
    )
    res = attention.track_attention(model, clip, regs, min_window=32)
    assert res.probs.shape == (len(classes.CLASSES),)
    assert np.isclose(res.probs.sum(), 1.0, atol=1e-4)
    assert res.heatmap.shape == (16, 14, 14)
    assert res.temporal.shape == (16,)
    assert 0.0 <= res.phys_weight <= 1.0


def test_snap_to_thermal_blob_expands_fragment_to_full_animal():
    # Cold background (290.0 K) with a warm 30x24 animal blob (+5.0 K) present
    # in the first 4 of 12 frames so the clip median background stays at 290 K.
    thermals = np.full((12, 120, 160), 29000, dtype=np.uint16)
    thermals[:4, 40:64, 70:100] = 29500
    clip = hdf5.Clip(
        id=2,
        start_time="2024-01-01T00:00:00Z",
        model="lepton3.5",
        thermals=thermals,
        ffc_frames=np.array([], dtype=np.int64),
        tracks=[],
    )
    # Tiny box latched only onto the bottom-right corner of the animal
    regs = np.array(
        [[94, 58, 102, 66, f, 20, 0] for f in range(4)], dtype=np.int64
    )
    snapped = attention.snap_to_thermal_blob(clip, regs, pad_px=2)
    assert int(snapped[0, 0]) == 68
    assert int(snapped[0, 1]) == 38
    assert int(snapped[0, 2]) == 102
    assert int(snapped[0, 3]) == 66


def test_iterative_refine_returns_regions_and_attention_map():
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
    thermals = np.full((16, 120, 160), 29000, dtype=np.uint16)
    thermals[:, 40:60, 50:70] = 29400
    regs = np.array(
        [[50, 40, 66, 56, f, 20, 0] for f in range(12)], dtype=np.int64
    )
    clip = hdf5.Clip(
        id=3,
        start_time="2024-01-01T00:00:00Z",
        model="lepton3.5",
        thermals=thermals,
        ffc_frames=np.array([], dtype=np.int64),
        tracks=[],
    )
    refined, amap = attention.iterative_refine(
        model, clip, regs, max_steps=2, snap_blob=True
    )
    assert refined.shape == regs.shape
    assert amap.probs.shape == (len(classes.CLASSES),)
