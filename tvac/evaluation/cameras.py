"""Camera units to resample when scoring: sites, and location 0 in batches.

Location 0 is LILA's no-location bucket: 77% of the official test tracks,
from many cameras. Clip ids run in time order per camera, so cutting the
bucket where consecutive clip ids jump gives batches that stand in for its
cameras (76 on the official test split; docs/results.md, "Intervals on the
Cacophony split"). They are not its cameras: where the true sites are
known, intervals over such batches are up to 15% narrower than over the
sites.
"""

import numpy as np

from tvac.data import splits

NO_LOCATION = 0
BATCH_GAP = 3000


def site_units(sites: np.ndarray) -> np.ndarray:
    """The sites as int64 units, location 0 left whole.

    Raises:
        ValueError: If `sites` are not non-negative integers (a negative
            site would be taken for a clip-id batch).
    """
    sites = np.asarray(sites)
    if not np.issubdtype(sites.dtype, np.integer):
        raise ValueError(f"sites must be integers, not {sites.dtype}")
    if (sites < 0).any():
        raise ValueError("negative sites would be taken for clip-id batches")
    return sites.astype(np.int64)


def camera_units(
    sites: np.ndarray, clips: np.ndarray, gap: int = BATCH_GAP
) -> np.ndarray:
    """One camera unit per track, cutting location 0 among the given clips.

    Batches depend on which clips are given, so pass every track of a test
    split, not a part of it. For the official test split use
    `official_test_units`, whose batches are frozen.

    Args:
        sites: Site per track; `NO_LOCATION` for location-less tracks.
        clips: Clip id per track.
        gap: Largest jump between consecutive clip ids inside a batch.

    Returns:
        int64 per track: the site at a named site, and −1 − batch for a
        location-less track, batches numbered from 0 by clip id.

    Raises:
        ValueError: If `sites` are not non-negative integers.
    """
    units = site_units(sites)
    clips = np.asarray(clips)
    bucket = units == NO_LOCATION
    if bucket.any():
        ids = np.unique(clips[bucket])
        batch = np.concatenate([[0], np.cumsum(np.diff(ids) > gap)])
        units[bucket] = -1 - batch[np.searchsorted(ids, clips[bucket])]
    return units


def official_test_units(sites: np.ndarray, clips: np.ndarray) -> np.ndarray:
    """Camera units of official-test tracks, from the frozen batches.

    The batches are `camera_units`'s over the whole official test split
    (`splits.official_test_camera_batches`), so a track table holding only
    some of its clips gets the same units.

    Args:
        sites: Site per track.
        clips: Clip id per track.

    Returns:
        As `camera_units`.

    Raises:
        ValueError: If `sites` are not non-negative integers, or a
            location-less clip is not in the frozen batches.
    """
    units = site_units(sites)
    clips = np.asarray(clips)
    bucket = units == NO_LOCATION
    if bucket.any():
        frozen = splits.official_test_camera_batches()
        batch = np.array([frozen.get(int(c), -1) for c in clips[bucket]])
        if (batch < 0).any():
            raise ValueError(
                f"{int((batch < 0).sum())} location-less tracks are of clips "
                "outside the official test split's frozen camera batches"
            )
        units[bucket] = -1 - batch
    return units
