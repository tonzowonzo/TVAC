"""Compact 160x120 radiometric 2.5D CenterNet detector for thermal wildlife.

Operates on 3-channel radiometric frames `(ΔT, warmth_above_bg, frame_diff)`
at native FLIR Lepton resolution (`120x160`), predicting a stride-4 (`30x40`)
animal center heatmap, box size `(w, h)`, and sub-pixel offset. Trained solely
on human-verified animal tracks (excluding `false-positive` tracks) so the
detector suppresses static warm rocks, glare, and swaying foliage while
naturally detecting multiple simultaneous animals.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tvac.data import crops
from tvac.data import hdf5
from tvac.data import thermal
from tvac.detect import tracker

STRIDE = 4
IN_H = 120
IN_W = 160
OUT_H = IN_H // STRIDE  # 30
OUT_W = IN_W // STRIDE  # 40


class _ConvBlock(nn.Module):
    """Depthwise-separable residual block for fast MPS and CPU inference."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.proj = (
            nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
            if (stride != 1 or c_in != c_out)
            else nn.Identity()
        )
        self.net = nn.Sequential(
            nn.Conv2d(
                c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False
            ),
            nn.BatchNorm2d(c_in),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, groups=c_out, bias=False),
            nn.BatchNorm2d(c_out),
            nn.Conv2d(c_out, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.proj(x))


class ThermalCenterNet(nn.Module):
    """Anchor-free stride-4 CenterNet for 160x120 radiometric thermal frames."""

    def __init__(self, base: int = 48, in_channels: int = 3) -> None:
        """Initializes encoder-decoder stages and CenterNet heads."""
        super().__init__()
        self.in_channels = in_channels
        c1, c2, c3, c4 = base, base * 2, base * 3, base * 4
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels, c1, 3, stride=2, padding=1, bias=False
            ),  # 60x80
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            _ConvBlock(c1, c1),
        )
        self.stage2 = nn.Sequential(
            _ConvBlock(c1, c2, stride=2),  # 30x40
            _ConvBlock(c2, c2),
        )
        self.stage3 = nn.Sequential(
            _ConvBlock(c2, c3, stride=2),  # 15x20
            _ConvBlock(c3, c3),
            _ConvBlock(c3, c4),
        )
        self.up = nn.Sequential(
            nn.Conv2d(c4, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            _ConvBlock(c2 * 2, c2),
            _ConvBlock(c2, c2),
        )
        self.hm_head = nn.Sequential(
            nn.Conv2d(c2, c1, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 1, 1),
        )
        self.wh_head = nn.Sequential(
            nn.Conv2d(c2, c1, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 2, 1),
        )
        self.off_head = nn.Sequential(
            nn.Conv2d(c2, c1, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 2, 1),
        )
        # Initialize heatmap bias to -2.19 (p ~= 0.1) for stable focal loss.
        nn.init.constant_(self.hm_head[-1].bias, -2.19)  # type: ignore[arg-type]

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(heatmap_logits, wh_grid, offset_grid)` at stride 4."""
        s1 = self.stem(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        u2 = F.interpolate(
            self.up(s3),
            size=s2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        feat = self.fuse(torch.cat([s2, u2], dim=1))
        hm = self.hm_head(feat)
        wh = F.softplus(self.wh_head(feat))
        off = torch.sigmoid(self.off_head(feat))
        return hm, wh, off


def build_frame_tensor(
    thermals: np.ndarray,
    frame_idx: int,
    bg_zero: np.ndarray,
    scale: float,
    diff_lag: int = 2,
) -> np.ndarray:
    """Builds a `(3, H, W)` float32 radiometric input for one frame."""
    f = thermals[frame_idx].astype(np.float32)
    centred = f - float(np.median(f))
    ch0 = np.clip((centred / scale) / 14.0, -0.5, 1.5)
    ch1 = np.clip(((centred - bg_zero) / scale) / 14.0, -0.5, 1.5)
    prev_idx = max(0, frame_idx - diff_lag)
    fp = thermals[prev_idx].astype(np.float32)
    fp_centred = fp - float(np.median(fp))
    ch2 = np.clip(((centred - fp_centred) / scale) / 6.0, -1.0, 1.0)
    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)


def draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, radius: int) -> None:
    """Draws a 2D Gaussian peak in-place on `heatmap` (H, W)."""
    h, w = heatmap.shape
    sigma = max(radius / 3.0, 0.75)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    if y1 <= y0 or x1 <= x0:
        return
    ys = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
    xs = np.arange(x0, x1, dtype=np.float32)[None, :] - cx
    g = np.exp(-(xs * xs + ys * ys) / (2.0 * sigma * sigma))
    np.maximum(heatmap[y0:y1, x0:x1], g, out=heatmap[y0:y1, x0:x1])


def build_temporal_frame_tensor(
    thermals: np.ndarray,
    frame_idx: int,
    bg_zero: np.ndarray,
    scale: float,
    offsets: tuple[int, ...] = (-4, -2, 0, 2, 4),
) -> np.ndarray:
    """Builds a 7-channel 5-frame temporal `(7, H, W)` float32 tensor.

    Channels:
        0..4: Background-subtracted warmth at `frame_idx + offsets` (clipped to
            `[-0.5, 1.5]`), giving the detector a ~0.9 s spatiotemporal window
            to see feathered animals as one coherent moving silhouette.
        5: Frame-relative ΔT at `frame_idx` (`(T - med(T)) / 6 K`).
        6: Two-sided motion envelope
            `max(|T_t - T_{t-2}|, |T_{t+2} - T_t|) / 3 K`.
    """
    n_f = len(thermals)
    inv_s = 1.0 / max(scale, 1.0)
    bg_med = float(np.median(thermals[frame_idx]))
    chans: list[np.ndarray] = []
    for off in offsets:
        j = min(max(frame_idx + off, 0), n_f - 1)
        f_j = thermals[j].astype(np.float32)
        f_j_zero = f_j - float(np.median(f_j))
        warmth = np.clip((f_j_zero - bg_zero) * inv_s / 6.0, -0.5, 1.5)
        chans.append(warmth)
    f_cur = thermals[frame_idx].astype(np.float32)
    rel_t = np.clip((f_cur - bg_med) * inv_s / 6.0, -1.0, 2.0)
    prev_f = thermals[max(frame_idx - 2, 0)].astype(np.float32)
    next_f = thermals[min(frame_idx + 2, n_f - 1)].astype(np.float32)
    motion = np.clip(
        np.maximum(np.abs(f_cur - prev_f), np.abs(next_f - f_cur))
        * inv_s
        / 3.0,
        0.0,
        2.0,
    )
    chans.extend([rel_t, motion])
    return np.stack(chans, axis=0).astype(np.float32)


def make_targets(
    boxes: list[tuple[float, float, float, float]],
    height: int = IN_H,
    width: int = IN_W,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds `(hm, wh, off, mask)` targets at stride 4 for one frame."""
    oh, ow = height // STRIDE, width // STRIDE
    hm = np.zeros((1, oh, ow), dtype=np.float32)
    wh = np.zeros((2, oh, ow), dtype=np.float32)
    off = np.zeros((2, oh, ow), dtype=np.float32)
    mask = np.zeros((1, oh, ow), dtype=np.float32)
    for x1, y1, x2, y2 in boxes:
        bw = max(x2 - x1, 2.0) / STRIDE
        bh = max(y2 - y1, 2.0) / STRIDE
        cx_f = 0.5 * (x1 + x2) / STRIDE
        cy_f = 0.5 * (y1 + y2) / STRIDE
        cx = int(np.clip(math.floor(cx_f), 0, ow - 1))
        cy = int(np.clip(math.floor(cy_f), 0, oh - 1))
        rad = max(1, int(round(0.35 * max(bw, bh))))
        draw_gaussian(hm[0], cx, cy, rad)
        wh[0, cy, cx] = bw
        wh[1, cy, cx] = bh
        off[0, cy, cx] = cx_f - cx
        off[1, cy, cx] = cy_f - cy
        mask[0, cy, cx] = 1.0
    return hm, wh, off, mask


def centernet_loss(
    hm_logits: torch.Tensor,
    wh_pred: torch.Tensor,
    off_pred: torch.Tensor,
    hm_gt: torch.Tensor,
    wh_gt: torch.Tensor,
    off_gt: torch.Tensor,
    pos_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Modified focal loss for heatmap + L1 loss for box size and offset."""
    hm_logits = hm_logits.float()
    wh_pred = wh_pred.float()
    off_pred = off_pred.float()
    hm_gt = hm_gt.float()
    wh_gt = wh_gt.float()
    off_gt = off_gt.float()
    pos_mask = pos_mask.float()
    p = torch.sigmoid(hm_logits).clamp(1e-4, 1.0 - 1e-4)
    pos = (hm_gt >= 0.999).float()
    neg = (hm_gt < 0.999).float()
    neg_weights = torch.pow(1.0 - hm_gt, 4.0)
    pos_loss = -torch.log(p) * torch.pow(1.0 - p, 2.0) * pos
    neg_loss = -torch.log(1.0 - p) * torch.pow(p, 2.0) * neg_weights * neg
    n_pos = pos.sum().clamp(min=1.0)
    hm_loss = (pos_loss.sum() + neg_loss.sum()) / n_pos

    m_sum = pos_mask.sum().clamp(min=1.0)
    wh_loss = (F.l1_loss(wh_pred, wh_gt, reduction="none") * pos_mask).sum() / (
        2.0 * m_sum
    )
    off_loss = (
        F.l1_loss(off_pred, off_gt, reduction="none") * pos_mask
    ).sum() / (2.0 * m_sum)

    total = hm_loss + 0.5 * wh_loss + 1.0 * off_loss
    return total, {
        "loss": float(total.item()),
        "hm": float(hm_loss.item()),
        "wh": float(wh_loss.item()),
        "off": float(off_loss.item()),
    }


def nms_detections(
    dets: list[tracker.Detection],
    *,
    nms_iou: float = 0.35,
    contain_thresh: float = 0.50,
) -> list[tracker.Detection]:
    """Suppresses overlapping duplicates and nested sub-part boxes.

    Thermal animals with hot extremities (e.g. a feathered bird's bare head
    or legs) often trigger a small high-scoring heatmap peak *inside* the
    enclosing whole-body detection. This filter first drops any smaller box
    that is mostly contained inside a larger valid box (`contain_thresh`),
    then applies standard score-ordered greedy IoU NMS (`nms_iou`).

    Args:
        dets: Candidate detections for one frame (any order).
        nms_iou: Greedy IoU suppression threshold (`<= 0` disables).
        contain_thresh: Drop smaller box if this fraction of its area lies
            inside a larger valid box (`<= 0` disables).

    Returns:
        Filtered detections sorted by score descending.
    """
    if len(dets) <= 1:
        return list(dets)

    def _area(d: tracker.Detection) -> int:
        return max(1, (d.x2 - d.x1) * (d.y2 - d.y1))

    def _inter(a: tracker.Detection, b: tracker.Detection) -> int:
        iw = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
        ih = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
        return iw * ih

    # Pass 1: drop sub-part boxes nested inside a larger valid detection.
    candidates = list(dets)
    if contain_thresh > 0.0:
        kept_outer: list[tracker.Detection] = []
        for i, d in enumerate(candidates):
            area_d = _area(d)
            nested = False
            for j, other in enumerate(candidates):
                if i == j:
                    continue
                if _area(other) <= area_d:
                    continue
                if _inter(d, other) / area_d >= contain_thresh:
                    nested = True
                    break
            if not nested:
                kept_outer.append(d)
        candidates = kept_outer

    # Pass 2: standard score-sorted greedy IoU NMS.
    candidates.sort(key=lambda d: -d.score)
    if nms_iou <= 0.0:
        return candidates
    kept: list[tracker.Detection] = []
    for d in candidates:
        area_d = _area(d)
        overlap = False
        for k in kept:
            inter = _inter(d, k)
            if inter == 0:
                continue
            iou = inter / (area_d + _area(k) - inter)
            if iou >= nms_iou:
                overlap = True
                break
        if not overlap:
            kept.append(d)
    return kept


@torch.no_grad()
def decode_peaks(
    hm_logits: torch.Tensor,
    wh_pred: torch.Tensor,
    off_pred: torch.Tensor,
    *,
    score_thresh: float = 0.30,
    max_dets: int = 8,
    height: int = IN_H,
    width: int = IN_W,
    nms_iou: float = 0.35,
    contain_thresh: float = 0.50,
) -> list[list[tracker.Detection]]:
    """Extracts detections via 3x3 heatmap max-pool + box/containment NMS."""
    probs = torch.sigmoid(hm_logits)
    pooled = F.max_pool2d(probs, kernel_size=3, stride=1, padding=1)
    peaks = (probs == pooled) & (probs >= score_thresh)
    probs_np = probs[:, 0].cpu().numpy()
    peaks_np = peaks[:, 0].cpu().numpy()
    wh_np = wh_pred.cpu().numpy()
    off_np = off_pred.cpu().numpy()

    batch_out: list[list[tracker.Detection]] = []
    for b in range(probs_np.shape[0]):
        ys, xs = np.where(peaks_np[b])
        if not len(ys):
            batch_out.append([])
            continue
        scores = probs_np[b, ys, xs]
        order = np.argsort(-scores)[:max_dets]
        dets: list[tracker.Detection] = []
        for idx in order:
            y, x = int(ys[idx]), int(xs[idx])
            cx = (x + float(off_np[b, 0, y, x])) * STRIDE
            cy = (y + float(off_np[b, 1, y, x])) * STRIDE
            bw = max(float(wh_np[b, 0, y, x]) * STRIDE, 4.0)
            bh = max(float(wh_np[b, 1, y, x]) * STRIDE, 4.0)
            x1 = max(0, int(round(cx - 0.5 * bw)))
            y1 = max(0, int(round(cy - 0.5 * bh)))
            x2 = min(width, int(round(cx + 0.5 * bw)))
            y2 = min(height, int(round(cy + 0.5 * bh)))
            if x2 > x1 and y2 > y1:
                dets.append(
                    tracker.Detection(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        score=float(scores[idx]),
                        mass=(x2 - x1) * (y2 - y1),
                    )
                )
        batch_out.append(
            nms_detections(dets, nms_iou=nms_iou, contain_thresh=contain_thresh)
        )
    return batch_out


@torch.no_grad()
def load_detector(
    path: str | pathlib.Path,
    device: str = "cpu",
) -> ThermalCenterNet:
    """Loads a `ThermalCenterNet` checkpoint (`.pt` or `.safetensors`).

    Args:
        path: Local checkpoint path.
        device: Target torch device.

    Returns:
        Eval-mode `ThermalCenterNet`.
    """
    p = pathlib.Path(path)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(p), device="cpu")
        base = int(state["stem.0.weight"].shape[0])
        in_ch = int(state["stem.0.weight"].shape[1])
        model = ThermalCenterNet(base=base, in_channels=in_ch)
        model.load_state_dict(state)
    else:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt)
        base = int(ckpt.get("base", state["stem.0.weight"].shape[0]))
        in_ch = int(ckpt.get("in_channels", state["stem.0.weight"].shape[1]))
        model = ThermalCenterNet(base=base, in_channels=in_ch)
        model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def detect_and_track_clip(
    clip: hdf5.Clip,
    model: ThermalCenterNet,
    device: str,
    *,
    score_thresh: float = 0.30,
    low_score_thresh: float = 0.12,
    batch_size: int = 64,
    stitch: bool = True,
) -> tuple[hdf5.HdfTrack, ...]:
    """Runs `ThermalCenterNet` + ByteTrack Hungarian tracker on a `Clip`."""
    n_frames = len(clip.thermals)
    if n_frames == 0:
        return ()
    scale = thermal.kelvin_scale(clip.thermals[0])
    bg = crops.clip_background(clip.thermals, clip.ffc_frames)
    bg_zero = bg - float(np.median(bg))
    ffc_set = set(int(i) for i in clip.ffc_frames)

    valid_idx = [t for t in range(n_frames) if t not in ffc_set]
    high_per_frame: list[list[tracker.Detection]] = [
        [] for _ in range(n_frames)
    ]
    low_per_frame: list[list[tracker.Detection]] = [[] for _ in range(n_frames)]
    if not valid_idx:
        return ()

    use_temporal = getattr(model, "in_channels", 3) == 7
    low_t = min(low_score_thresh, score_thresh)
    h, w = clip.thermals.shape[1:]
    for start in range(0, len(valid_idx), batch_size):
        chunk = valid_idx[start : start + batch_size]
        arr = np.stack(
            [
                build_temporal_frame_tensor(clip.thermals, t, bg_zero, scale)
                if use_temporal
                else build_frame_tensor(clip.thermals, t, bg_zero, scale)
                for t in chunk
            ],
            axis=0,
        )
        xb = torch.from_numpy(arr).to(device)
        hm, wh, off = model(xb)
        dets = decode_peaks(hm, wh, off, score_thresh=low_t, height=h, width=w)
        for t, d_list in zip(chunk, dets, strict=True):
            high_per_frame[t] = [d for d in d_list if d.score >= score_thresh]
            low_per_frame[t] = [d for d in d_list if d.score < score_thresh]

    return tracker.associate_detections(
        high_per_frame,
        low_per_frame=low_per_frame,
        max_age=8,
        min_hits=3,
        stitch=stitch,
    )
