"""V-JEPA 2.1 Teacher Tracker (`VJEPASkipDecoder`) and ONNX detector export.

Fuses dense 16x16 spatiotemporal tokens from a thermal-finetuned V-JEPA 2.1
ViT-L encoder (`v8_L`) with a native stride-4 (`30x40`) raw-thermal CNN skip
connection. Used offline as a Teacher Tracker to replace noisy `.txt` blob
boxes with clean, whole-animal pseudo-GT boxes before distilling into the
fast 2 ms/frame 5-frame Temporal `ThermalCenterNet` edge student.
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tvac.data import crops
from tvac.data import hdf5
from tvac.data import thermal
from tvac.detect import centernet
from tvac.detect import tracker

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_clip_3ch(
    clip: hdf5.Clip,
    n_frames: int,
    bg_zero: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Builds `(n_frames, 3, H, W)` float32 radiometric frames in `[0, 1]`.

    Args:
        clip: Loaded CPTV or HDF5 clip.
        n_frames: Number of leading frames to convert.
        bg_zero: Zero-centered median background `(H, W)`.
        scale: Raw counts per kelvin (`100.0` for Lepton 3.5, `49.5` Lepton 3).

    Returns:
        float32 array of shape `(n_frames, 3, H, W)`.
    """
    h, w = clip.thermals.shape[1:]
    sc = max(float(scale), 1.0)
    out = np.empty((n_frames, 3, h, w), dtype=np.float32)
    for fi in range(n_frames):
        f_cur = clip.thermals[fi].astype(np.float32)
        f_cur = f_cur - float(np.median(f_cur))
        f_prv = clip.thermals[max(fi - 1, 0)].astype(np.float32)
        f_prv = f_prv - float(np.median(f_prv))
        out[fi, 0] = np.clip((f_cur - bg_zero) / (4.0 * sc), -2.0, 6.0)
        out[fi, 1] = np.clip((f_cur - f_prv) / (2.0 * sc), -4.0, 4.0)
        out[fi, 2] = np.clip(f_cur / (6.0 * sc), -3.0, 5.0)
    return out


class VJEPASkipDecoder(nn.Module):
    """Lightweight stride-4 CenterNet decoder over V-JEPA tokens + thermal skip.

    Combines coarse 16x16 V-JEPA 2.1 semantic motion tokens (which suppress
    warm rocks and preserve whole feathered-bird silhouettes across 32 frames)
    with a native stride-4 (`30x40`) thermal CNN skip connection for pixel-
    tight boundaries on small distant predators.
    """

    def __init__(self, d_jepa: int = 1024, channels: int = 64) -> None:
        """Initializes token projection, stride-4 skip, and CenterNet heads."""
        super().__init__()
        self.d_jepa = d_jepa
        self.channels = channels
        self.jepa_proj = nn.Sequential(
            nn.Conv2d(d_jepa, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(3, channels // 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                channels // 2, channels, 3, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.hm = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 2, 1, 1),
        )
        self.wh = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 2, 2, 1),
        )
        self.off = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 2, 2, 1),
        )
        nn.init.constant_(self.hm[-1].bias, -2.19)  # type: ignore[arg-type]

    def forward(
        self, jepa_tok: torch.Tensor, raw_3ch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns stride-4 `(hm_logits, wh_grid, off_grid)` at `(30, 40)`."""
        j = self.jepa_proj(jepa_tok)
        j_up = F.interpolate(
            j,
            size=(centernet.OUT_H, centernet.OUT_W),
            mode="bilinear",
            align_corners=False,
        )
        s = self.skip(raw_3ch)
        feat = self.fuse(torch.cat([j_up, s], dim=1))
        return (
            self.hm(feat),
            F.softplus(self.wh(feat)),
            torch.sigmoid(self.off(feat)),
        )


def load_vjepa_skip_decoder(
    path: str | os.PathLike[str],
    device: str = "cpu",
) -> VJEPASkipDecoder:
    """Loads a saved `VJEPASkipDecoder` checkpoint (`.pt`)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt.get("decoder", ckpt.get("model", ckpt))
    d_jepa = int(ckpt.get("d_jepa", state["jepa_proj.0.weight"].shape[1]))
    ch = int(ckpt.get("channels", state["jepa_proj.0.weight"].shape[0]))
    dec = VJEPASkipDecoder(d_jepa=d_jepa, channels=ch)
    dec.load_state_dict(state, strict=True)
    return dec.to(device).eval()


@torch.no_grad()
def detect_clip_with_vjepa_teacher(
    clip: hdf5.Clip,
    encoder: nn.Module,
    decoder: VJEPASkipDecoder,
    device: str,
    *,
    res: int = 256,
    score_thresh: float = 0.30,
    low_score_thresh: float = 0.12,
    use_bf16: bool = False,
) -> tuple[hdf5.HdfTrack, ...]:
    """Runs V-JEPA 2.1 + `VJEPASkipDecoder` + ByteTrack on a raw `Clip`."""
    n_f = len(clip.thermals)
    if n_f == 0:
        return ()
    h, w = clip.thermals.shape[1:]
    scale = thermal.kelvin_scale(clip.thermals[0])
    bg = crops.clip_background(clip.thermals, clip.ffc_frames)
    bg_z = bg - float(np.median(bg))
    ffc = {int(i) for i in clip.ffc_frames}
    f3 = build_clip_3ch(clip, n_f, bg_z, scale)
    grid = res // 16
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)

    high_pf: list[list[tracker.Detection]] = [[] for _ in range(n_f)]
    low_pf: list[list[tracker.Detection]] = [[] for _ in range(n_f)]
    low_t = min(low_score_thresh, score_thresh)

    for start in range(0, n_f, 32):
        end = min(start + 32, n_f)
        chunk = f3[start:end]
        if len(chunk) < 32:
            pad = np.repeat(chunk[-1:], 32 - len(chunk), axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        t_in = torch.from_numpy(chunk).to(device)
        t_in = F.interpolate(
            t_in, size=(res, res), mode="bilinear", align_corners=False
        )
        t_in = (t_in.permute(1, 0, 2, 3).unsqueeze(0) - mean) / std
        with torch.autocast(
            device_type="cuda" if use_bf16 else "cpu",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            tok = (
                encoder(t_in)
                .view(16, grid, grid, -1)
                .permute(0, 3, 1, 2)
                .repeat_interleave(2, dim=0)[: end - start]
            )
            phm, pwh, poff = decoder(
                tok.float(), torch.from_numpy(f3[start:end]).to(device)
            )
        dets = centernet.decode_peaks(
            phm.float(),
            pwh.float(),
            poff.float(),
            score_thresh=low_t,
            height=h,
            width=w,
        )
        for df_i, dl in enumerate(dets):
            fi = start + df_i
            if fi in ffc:
                continue
            high_pf[fi] = [d for d in dl if d.score >= score_thresh]
            low_pf[fi] = [d for d in dl if d.score < score_thresh]

    return tracker.associate_detections(
        high_pf, low_per_frame=low_pf, max_age=8, min_hits=3, stitch=True
    )


def export_centernet_onnx(
    model: centernet.ThermalCenterNet,
    out_path: str | os.PathLike[str],
    *,
    opset: int = 17,
) -> pathlib.Path:
    """Exports a 3-ch or 7-ch `ThermalCenterNet` to dynamic-batch ONNX.

    Args:
        model: Eval-mode `ThermalCenterNet`.
        out_path: Destination `.onnx` path.
        opset: ONNX opset version.

    Returns:
        Path to the exported `.onnx` file.
    """
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mdl_cpu = model.to("cpu").eval()
    dummy = torch.zeros(
        (1, mdl_cpu.in_channels, centernet.IN_H, centernet.IN_W),
        dtype=torch.float32,
    )
    torch.onnx.export(
        mdl_cpu,
        (dummy,),
        str(out),
        input_names=["frames"],
        output_names=["hm_logits", "wh", "offset"],
        dynamic_axes={
            "frames": {0: "batch"},
            "hm_logits": {0: "batch"},
            "wh": {0: "batch"},
            "offset": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )
    return out
