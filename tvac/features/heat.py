"""Temperature, size and recording-context features from the raw HDF5."""

import numpy as np
import pandas as pd

from tvac.data import crops
from tvac.data import thermal

MAX_FRAMES = 64
KELVIN_TO_CELSIUS = 273.15


def clip_context(
    start_time: str, model: str, first_frame: np.ndarray
) -> dict[str, float]:
    """Recording-context features shared by every track in a clip.

    Args:
        start_time: ISO 8601 start time with the camera's UTC offset.
        model: Camera model attribute.
        first_frame: The clip's first raw frame.

    Returns:
        Whether the clip is radiometric, whether the camera is a Lepton 3.5,
        local time of day as sine/cosine, and month.
    """
    start = pd.Timestamp(start_time)
    hour = (start.hour + start.minute / 60) % 24
    return dict(
        hdf_radiometric=float(
            thermal.kelvin_scale(first_frame) == thermal.CENTI_K_PER_K
        ),
        hdf_model_35=float("3.5" in model),
        hdf_hour_sin=np.sin(2 * np.pi * hour / 24),
        hdf_hour_cos=np.cos(2 * np.pi * hour / 24),
        hdf_month=start.month,
    )


def track_heat_features(
    thermals: np.ndarray,
    regions: np.ndarray,
    ffc_frames: np.ndarray,
    scale: float,
) -> dict[str, float]:
    """Heat, mass and box-size statistics over up to `MAX_FRAMES` frames.

    Args:
        thermals: Raw uint16 frames.
        regions: Usable track boxes (see `tvac.data.crops.usable_regions`).
        ffc_frames: Flat-field-correction frames.
        scale: Raw units per kelvin. Absolute temperatures in °C are only
            reported for radiometric clips (centi-kelvin).

    Returns:
        Feature name → value; heat features are NaN if no box has pixels.
    """
    radiometric = scale == thermal.CENTI_K_PER_K
    n = min(MAX_FRAMES, len(regions))
    sub = regions[np.linspace(0, len(regions) - 1, n).round().astype(int)]
    dt_max, dt_mean, t_max, ambient, dt_frames = [], [], [], [], []
    for x1, y1, x2, y2, frame in sub[:, :5]:
        f = thermals[frame].astype(np.float32)
        median = np.median(f)
        box = crops.box_pixels(f, x1, y1, x2, y2)
        if box.size == 0:
            continue
        hot = box[box >= np.percentile(box, 50)]
        dt_max.append((box.max() - median) / scale)
        dt_mean.append((hot.mean() - median) / scale)
        t_max.append(box.max())
        ambient.append(median)
        dt_frames.append(float(frame))
    w = sub[:, 2] - sub[:, 0]
    h = sub[:, 3] - sub[:, 1]
    mass = sub[:, 5].astype(float)

    # Pre-track heat inside the starting box (~5 frames before track start).
    start_frame = int(regions[0, 4])
    dt_pre_track = np.nan
    if start_frame >= 3:
        pre_f = max(0, start_frame - 5)
        f_pre = thermals[pre_f].astype(np.float32)
        med_pre = float(np.median(f_pre))
        bx1, by1, bx2, by2 = regions[0, :4]
        pre_box = crops.box_pixels(f_pre, bx1, by1, bx2, by2)
        if pre_box.size > 0:
            dt_pre_track = float((pre_box.max() - med_pre) / scale)

    # Linear slope of peak ΔT over the track (K per 9-fps second).
    dt_trend = np.nan
    if len(dt_max) >= 3:
        t_sec = (np.asarray(dt_frames) - dt_frames[0]) / 9.0
        if np.ptp(t_sec) > 0:
            dt_trend = float(np.polyfit(t_sec, np.asarray(dt_max), 1)[0])

    # High-frequency (>2 Hz) spectral share of box area (wing-flap / flicker).
    area_hf_power = np.nan
    areas = (regions[:, 2] - regions[:, 0]) * (regions[:, 3] - regions[:, 1])
    if len(areas) >= 12:
        a_sig = areas.astype(np.float64) - float(areas.mean())
        span_s = max(float(regions[-1, 4] - regions[0, 4] + 1) / 9.0, 1e-3)
        eff_fps = len(areas) / span_s
        power = np.abs(np.fft.rfft(a_sig * np.hanning(len(a_sig)))) ** 2
        freqs = np.fft.rfftfreq(len(a_sig), 1.0 / eff_fps)
        total_p = float(power[1:].sum())
        if total_p > 1e-9:
            area_hf_power = float(power[freqs >= 2.0].sum() / total_p)

    def celsius(values: list[float]) -> float:
        if not (radiometric and values):
            return np.nan
        return np.median(values) / scale - KELVIN_TO_CELSIUS

    return dict(
        hdf_dt_max_med=np.median(dt_max) if dt_max else np.nan,
        hdf_dt_max_p90=np.percentile(dt_max, 90) if dt_max else np.nan,
        hdf_dt_mean_med=np.median(dt_mean) if dt_mean else np.nan,
        hdf_t_abs_max_c=celsius(t_max),
        hdf_ambient_c=celsius(ambient),
        hdf_mass_med=np.median(mass),
        hdf_mass_p90=np.percentile(mass, 90),
        hdf_mass_cv=mass.std() / (mass.mean() + 1e-3),
        hdf_box_w_med=np.median(w),
        hdf_box_h_med=np.median(h),
        hdf_box_aspect_med=np.median(w / np.maximum(h, 1)),
        hdf_ffc_frac=float(np.isin(regions[:, 4], ffc_frames).mean()),
        hdf_dt_pre_track=dt_pre_track,
        hdf_dt_trend=dt_trend,
        hdf_area_hf_power=area_hf_power,
    )
