"""Camera units to resample when scoring: sites, and location 0 in batches.

Location 0 is LILA's no-location bucket: 77% of the official test tracks,
from many cameras. Clip ids run in time order per camera, so cutting the
bucket where consecutive clip ids jump gives batches that stand in for its
cameras (76 on the official test split; docs/results.md, "Intervals on the
Cacophony split").
"""

import numpy as np

NO_LOCATION = 0
BATCH_GAP = 3000


def camera_units(
    sites: np.ndarray, clips: np.ndarray, gap: int = BATCH_GAP
) -> np.ndarray:
    """One camera unit per track.

    Batches depend on which clips are given, so pass every track of the
    test split, not a half of it.

    Args:
        sites: Site per track; `NO_LOCATION` for location-less tracks.
        clips: Clip id per track.
        gap: Largest jump between consecutive clip ids inside a batch.

    Returns:
        int64 per track: the site at a named site, and −1 − batch for a
        location-less track, batches numbered from 0 by clip id.
    """
    sites = np.asarray(sites)
    clips = np.asarray(clips)
    units = sites.astype(np.int64)
    bucket = sites == NO_LOCATION
    if bucket.any():
        ids = np.unique(clips[bucket])
        batch = np.concatenate([[0], np.cumsum(np.diff(ids) > gap)])
        units[bucket] = -1 - batch[np.searchsorted(ids, clips[bucket])]
    return units
