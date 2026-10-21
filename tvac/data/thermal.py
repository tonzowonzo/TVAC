"""Raw thermal frames to temperature contrast (ΔT) images."""

import numpy as np

CENTI_K_PER_K = 100.0
COUNTS_PER_K = 49.5
RADIOMETRIC_MIN = 20000
DT_LO_K = -2.0
DT_HI_K = 14.0


def kelvin_scale(frame: np.ndarray) -> float:
    """Returns the raw units per kelvin for a clip's frames.

    Lepton 3.5 cameras are radiometric and record centi-kelvin (~29000 at
    ambient). Lepton 3 cameras record raw counts (~3000 at ambient), at about
    49.5 counts per kelvin.

    Args:
        frame: One raw uint16 frame of the clip.

    Returns:
        `CENTI_K_PER_K` or `COUNTS_PER_K`.
    """
    if np.median(frame) > RADIOMETRIC_MIN:
        return CENTI_K_PER_K
    return COUNTS_PER_K


def delta_t(
    patch: np.ndarray, frame_median: float | np.ndarray, scale: float
) -> np.ndarray:
    """Maps raw values to ΔT above the frame median on a fixed [0, 1] scale.

    Args:
        patch: Raw values, any shape.
        frame_median: Median raw value of the whole frame (or per-frame
            medians broadcastable against `patch`).
        scale: Raw units per kelvin, from `kelvin_scale`.

    Returns:
        float32 array of the same shape: 0 at `DT_LO_K`, 1 at `DT_HI_K`,
        clipped.
    """
    dt = (patch.astype(np.float32) - np.float32(frame_median)) / scale
    return np.clip((dt - DT_LO_K) / (DT_HI_K - DT_LO_K), 0.0, 1.0)
