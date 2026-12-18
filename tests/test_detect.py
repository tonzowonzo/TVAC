import numpy as np
import torch

from tvac.data import hdf5
from tvac.detect import centernet
from tvac.detect import metrics
from tvac.detect import tracker
from tvac.detect import vjepa_teacher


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


def test_bytetrack_low_score_recovery_and_stitch_tracks():
    """Low-score detections bridge pauses and stitch_tracks merges handoffs."""
    high = [
        [tracker.Detection(x1=40, y1=40, x2=60, y2=60, score=0.7, mass=400)]
        if f in (0, 1, 2, 6, 7, 8)
        else []
        for f in range(9)
    ]
    low = [
        [tracker.Detection(x1=41, y1=40, x2=61, y2=60, score=0.18, mass=400)]
        if f in (3, 4, 5)
        else []
        for f in range(9)
    ]
    tracks = tracker.associate_detections(
        high, low_per_frame=low, max_age=2, min_hits=3, stitch=False
    )
    assert len(tracks) == 1
    assert len(tracks[0].regions) == 9

    # Two sequential fragment tracks separated by a 4-frame gap stitch into 1.
    a = hdf5.HdfTrack(
        id=1,
        regions=np.array([[40, 40, 60, 60, f, 400, 0] for f in range(5)]),
        human_tags=(),
        ai_tag=None,
    )
    b = hdf5.HdfTrack(
        id=2,
        regions=np.array([[45, 42, 65, 62, f, 400, 0] for f in range(8, 13)]),
        human_tags=(),
        ai_tag=None,
    )
    stitched = tracker.stitch_tracks([a, b])
    assert len(stitched) == 1
    assert len(stitched[0].regions) == 10


def test_temporal_5frame_centernet_forward_and_load(tmp_path):
    """7-channel 5-frame temporal ThermalCenterNet runs and auto-loads."""
    clip = _synthetic_moving_clip()
    bg = np.median(clip.thermals, axis=0)
    bg_zero = bg - float(np.median(bg))
    x = centernet.build_temporal_frame_tensor(clip.thermals, 5, bg_zero, 100.0)
    assert x.shape == (7, 120, 160)
    model = centernet.ThermalCenterNet(base=16, in_channels=7).eval()
    hm, wh, off = model(torch.from_numpy(x)[None])
    assert hm.shape == (1, 1, 30, 40)
    pt = tmp_path / "det_t5.pt"
    torch.save({"model": model.state_dict(), "base": 16, "in_channels": 7}, pt)
    loaded = centernet.load_detector(pt, device="cpu")
    assert loaded.in_channels == 7


def test_vjepa_skip_decoder_forward_save_load(tmp_path):
    """VJEPASkipDecoder fuses 16x16 V-JEPA tokens with stride-4 thermal skip."""
    dec = vjepa_teacher.VJEPASkipDecoder(d_jepa=64, channels=16).eval()
    tok = torch.zeros((2, 64, 16, 16), dtype=torch.float32)
    raw = torch.zeros((2, 3, 120, 160), dtype=torch.float32)
    hm, wh, off = dec(tok, raw)
    assert hm.shape == (2, 1, 30, 40)
    assert wh.shape == (2, 2, 30, 40)
    assert off.shape == (2, 2, 30, 40)

    pt = tmp_path / "vjepa_dec.pt"
    torch.save(
        {"decoder": dec.state_dict(), "d_jepa": 64, "channels": 16},
        pt,
    )
    loaded = vjepa_teacher.load_vjepa_skip_decoder(pt, device="cpu")
    assert loaded.d_jepa == 64
    assert loaded.channels == 16
