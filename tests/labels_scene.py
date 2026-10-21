import numpy as np

BACKGROUND = 29000


def scene(n_frames, tracks):
    """Synthetic radiometric frames with warm boxes.

    Args:
        n_frames: Clip length.
        tracks: Lists of (frame, x, y, heat_K) box centres; boxes are 6 px.

    Returns:
        (uint16 thermals, list of int64 region arrays).
    """
    th = np.full((n_frames, 120, 160), BACKGROUND, np.uint16)
    regions = []
    for track in tracks:
        rows = []
        for f, x, y, heat in track:
            x1, y1 = int(x) - 3, int(y) - 3
            th[f, y1 : y1 + 6, x1 : x1 + 6] = BACKGROUND + int(heat * 100)
            rows.append([x1, y1, x1 + 6, y1 + 6, f, 36, 0])
        regions.append(np.array(rows, np.int64))
    return th, regions
