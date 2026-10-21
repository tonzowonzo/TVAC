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
    dt_max, dt_mean, t_max, ambient = [], [], [], []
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
    w = sub[:, 2] - sub[:, 0]
    h = sub[:, 3] - sub[:, 1]
    mass = sub[:, 5].astype(float)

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
    )
