"""Recomputes saved full-frame trajectories (needs CUDA, data and runs)."""

import json
import os
import pathlib

import numpy as np
import pytest
import torch

from tvac.data import hdf5
from tvac.data import thermal
from tvac.models import vjepa
from tvac.tracking import fullframe

RUNS = pathlib.Path(os.environ.get("TVAC_RUNS", "runs"))
SAVED = RUNS / "stage3a" / "clips"
CLIPS = (1000026, 1000040)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("clip_id", CLIPS)
def test_trajectories_match_saved(data_dir, clip_id):
    saved_path = SAVED / f"{clip_id}.npz"
    if not saved_path.exists():
        pytest.skip("saved trajectories not found; set TVAC_RUNS")
    enc = vjepa.build_encoder("base")
    vjepa.load_pretrained(enc, vjepa.checkpoint_path())
    enc = enc.cuda().eval()
    clip = hdf5.read_clip(data_dir / "hdf" / f"{clip_id}.hdf5")
    scale = thermal.kelvin_scale(clip.thermals[0])
    tokens = fullframe.clip_tokens(enc, clip.thermals, scale)
    saved = np.load(saved_path)
    for k in json.loads(str(saved["meta"])):
        steps, feats = fullframe.track_trajectory(
            tokens, clip.tracks[int(k)].regions, len(clip.thermals)
        )
        np.testing.assert_array_equal(steps, saved[f"t{k}_tub"])
        want = saved[f"t{k}_feat"].astype(np.float32)
        cos = (feats * want).sum(1) / (
            np.linalg.norm(feats.astype(np.float32), axis=1)
            * np.linalg.norm(want, axis=1)
        )
        assert cos.min() > 0.99
