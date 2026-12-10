"""Track motion features from the metadata's per-frame centre points."""

from collections.abc import Sequence

import numpy as np

MOVING_PX = 0.5


def point_features(
    points: Sequence[Sequence[float]], fps: float, width: int, height: int
) -> dict[str, float]:
    """Summarises how a track moves through the frame.

    Args:
        points: `(x, y, frame)` centre points, in frame order.
        fps: Clip frame rate.
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        Speed (px/s), acceleration, turning, straightness, extent, position
        and edge-distance statistics, keyed by feature name.

    Raises:
        ValueError: If there are fewer than 2 points.
    """
    if len(points) < 2:
        raise ValueError("need at least 2 points")
    p = np.asarray(points, dtype=float)
    xy, frames = p[:, :2], p[:, 2]
    dt = np.maximum(np.diff(frames), 1) / fps
    d = np.diff(xy, axis=0)
    step = np.hypot(d[:, 0], d[:, 1])
    v = step / dt
    dv = np.abs(np.diff(v)) / dt[1:] if len(v) > 1 else np.zeros(1)
    heading = np.arctan2(d[:, 1], d[:, 0])
    moving = step > MOVING_PX
    if moving.sum() > 2:
        turn = np.abs(np.angle(np.exp(1j * np.diff(heading[moving]))))
    else:
        turn = np.zeros(1)
    path = step.sum()

    def edge(q: np.ndarray) -> float:
        return min(q[0], width - 1 - q[0], q[1], height - 1 - q[1])

    dy = d[:, 1]
    nz_dy = dy[np.abs(dy) >= 0.25]
    vy_sign_flips = (
        float(np.mean(np.sign(nz_dy[1:]) != np.sign(nz_dy[:-1])))
        if len(nz_dy) >= 2
        else 0.0
    )

    return dict(
        n_points=len(p),
        duration=(frames[-1] - frames[0]) / fps,
        gap_frac=1 - len(p) / max(frames[-1] - frames[0] + 1, 1),
        v_mean=v.mean(),
        v_med=np.median(v),
        v_p10=np.percentile(v, 10),
        v_p90=np.percentile(v, 90),
        v_max=v.max(),
        v_std=v.std(),
        acc_med=np.median(dv),
        acc_p90=np.percentile(dv, 90),
        turn_mean=turn.mean(),
        turn_med=np.median(turn),
        straightness=np.hypot(*(xy[-1] - xy[0])) / max(path, 1e-3),
        path_len=path,
        still_frac=1 - moving.mean(),
        x_range=np.ptp(xy[:, 0]),
        y_range=np.ptp(xy[:, 1]),
        y_mean=xy[:, 1].mean() / height,
        x_mean=xy[:, 0].mean() / width,
        vert_ratio=np.abs(d[:, 1]).sum() / max(np.abs(d[:, 0]).sum(), 1e-3),
        start_edge=edge(xy[0]),
        end_edge=edge(xy[-1]),
        start_t=frames[0] / fps,
        vy_sign_flips=vy_sign_flips,
    )
