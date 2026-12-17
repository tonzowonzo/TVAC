import numpy as np
import torch

from tvac.data import hdf5
from tvac.detect import centernet
from tvac.detect import metrics
from tvac.detect import tracker


def _synthetic_moving_clip() -> hdf5.Clip:
    thermals = np.full((12, 120, 160), 29000, dtype=np.uint16)
    rows = []
    for f in range(12):
        cx = 40 + f * 3
        cy = 60
        thermals[f, cy - 8 : cy + 8, cx - 10 : cx + 10] = 29600
        rows.append([cx - 10, cy - 8, cx + 10, cy + 8, f, 320, 0])
    gt = hdf5.HdfTrack(
        id=1,
        regions=np.asarray(rows, dtype=np.int64),
        human_tags=("possum",),
        ai_tag=None,
    )
    return hdf5.Clip(
        id=99,
        thermals=thermals,
        ffc_frames=np.array([], dtype=np.int64),
        start_time="2025-07-01T22:00:00+12:00",
        model="lepton3.5",
        tracks=(gt,),
    )


def test_radiometric_tracker_and_metrics_on_synthetic_clip():
    clip = _synthetic_moving_clip()
    preds = tracker.detect_and_track(clip)
    assert len(preds) >= 1
    ev = metrics.evaluate_clip_tracks(preds, clip.tracks)
    assert ev.n_gt_animals == 1
    assert ev.matched_30 == 1
    assert ev.mean_best_iou >= 0.5


def test_thermal_centernet_forward_loss_and_load(tmp_path):
    model = centernet.ThermalCenterNet(base=16).eval()
    x = torch.zeros((2, 3, 120, 160), dtype=torch.float32)
    hm, wh, off = model(x)
    assert hm.shape == (2, 1, 30, 40)
    assert wh.shape == (2, 2, 30, 40)
    assert off.shape == (2, 2, 30, 40)

    t_hm, t_wh, t_off, t_msk = centernet.make_targets(
        [(30.0, 40.0, 54.0, 62.0)]
    )
    loss, parts = centernet.centernet_loss(
        hm[:1],
        wh[:1],
        off[:1],
        torch.from_numpy(t_hm)[None],
        torch.from_numpy(t_wh)[None],
        torch.from_numpy(t_off)[None],
        torch.from_numpy(t_msk)[None],
    )
    assert loss.item() > 0
    assert parts["hm"] > 0

    pt_path = tmp_path / "det.pt"
    torch.save({"model": model.state_dict(), "base": 16}, pt_path)
    loaded = centernet.load_detector(pt_path, device="cpu")
    dets = centernet.decode_peaks(hm, wh, off, score_thresh=0.05)
    assert len(dets) == 2
    assert isinstance(loaded, centernet.ThermalCenterNet)


def test_nms_detections_prefers_enclosing_box_over_hot_subpart():
    """A small higher-scoring head peak inside a whole-body box is dropped."""
    big = tracker.Detection(x1=100, y1=28, x2=123, y2=63, score=0.37, mass=805)
    small_head = tracker.Detection(
        x1=102, y1=30, x2=112, y2=40, score=0.70, mass=100
    )
    far = tracker.Detection(x1=10, y1=10, x2=25, y2=25, score=0.60, mass=225)
    kept = centernet.nms_detections([small_head, big, far])
    assert big in kept
    assert far in kept
    assert small_head not in kept


def test_associate_detections_damps_single_frame_size_flicker():
    """EMA (w, h) smoothing prevents a 1-frame sub-part box from collapsing."""
    per_frame = [
        [tracker.Detection(x1=40, y1=40, x2=70, y2=76, score=0.8, mass=1080)]
        for _ in range(6)
    ]
    # Frame 3 flickers to a tiny 10x10 head box at the same center
    per_frame[3] = [
        tracker.Detection(x1=50, y1=53, x2=60, y2=63, score=0.8, mass=100)
    ]
    tracks = tracker.associate_detections(
        per_frame, smooth_wh_alpha=0.45, min_hits=3
    )
    assert len(tracks) == 1
    widths = tracks[0].regions[:, 2] - tracks[0].regions[:, 0]
    heights = tracks[0].regions[:, 3] - tracks[0].regions[:, 1]
    assert int(widths[3]) >= 18
    assert int(heights[3]) >= 22
