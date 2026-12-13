import numpy as np
import pandas as pd
import torch

from tvac.fusion import cross_track


def test_cross_track_identity_init_and_single_track_passthrough(tmp_path):
    model = cross_track.ClipCrossTrackTransformer(
        n_classes=19, d_model=32, nhead=4, n_layers=2
    ).eval()
    rng = np.random.default_rng(0)
    raw = rng.dirichlet(np.ones(19), size=5)
    clips = np.array([10, 10, 10, 20, 30], dtype=np.int64)
    phys = pd.DataFrame(
        {
            "start_t": [0.0, 2.0, 4.0, 1.0, 0.5],
            "duration": [3.0, 2.0, 1.5, 4.0, 2.0],
            "x_mean": [0.5, 0.52, 0.48, 0.2, 0.8],
            "y_mean": [0.4, 0.41, 0.39, 0.6, 0.3],
            "x_range": [12.0, 10.0, 8.0, 15.0, 6.0],
            "y_range": [8.0, 9.0, 7.0, 10.0, 5.0],
            "n_points": [25, 18, 12, 30, 15],
        }
    )

    out = cross_track.apply_cross_track(raw, clips, model, physics_df=phys)
    assert out.shape == raw.shape
    assert np.allclose(out.sum(axis=-1), 1.0, atol=1e-6)
    # Single-track clips (indices 3, 4) pass through unchanged.
    assert np.allclose(out[3:], raw[3:], atol=1e-12)
    # Zero-initialized output head starts as identity on multi-track clips too.
    assert np.allclose(out[:3], raw[:3], atol=1e-5)

    # Save and reload .pt checkpoint.
    pt_path = tmp_path / "ct.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_classes": 19,
            "d_model": 32,
            "nhead": 4,
            "n_layers": 2,
        },
        pt_path,
    )
    loaded = cross_track.load_cross_track(pt_path, device="cpu")
    out2 = cross_track.apply_cross_track(raw, clips, loaded, physics_df=phys)
    assert np.allclose(out, out2, atol=1e-6)
