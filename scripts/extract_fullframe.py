"""Full-frame V-JEPA trajectories for every Cacophony track of some clips.

Writes `<out>/<clip>.npz` (see `tvac.tracking.fullframe.save_trajectories`)
and skips clips already written, so it can be stopped and restarted.

Usage:
  python scripts/extract_fullframe.py --data data --out runs/fullframe \
      --clips clip_ids.txt
"""

import argparse
import pathlib
import time

from tvac import device as device_lib
from tvac.data import hdf5
from tvac.data import thermal
from tvac.labels import transfer
from tvac.models import vjepa
from tvac.tracking import fullframe


def main() -> None:
    """Extracts trajectories for the listed clips."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument(
        "--clips", type=pathlib.Path, required=True, help="one clip id per line"
    )
    ap.add_argument(
        "--device",
        default=device_lib.default(),
        help="torch device (default: cuda, else mps, else cpu)",
    )
    ap.add_argument(
        "--max-error-frac",
        type=float,
        default=0.01,
        help="exit non-zero if more clips than this fraction fail",
    )
    args = ap.parse_args()

    device = args.device
    encoder = vjepa.build_encoder("base")
    vjepa.load_pretrained(encoder, vjepa.checkpoint_path())
    encoder = encoder.to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    clip_ids = [int(line) for line in args.clips.read_text().split()]
    start, failed = time.time(), []
    for i, clip_id in enumerate(clip_ids):
        out = args.out / f"{clip_id}.npz"
        if out.exists():
            continue
        try:
            clip = hdf5.read_clip(args.data / "hdf" / f"{clip_id}.hdf5")
            scale = thermal.kelvin_scale(clip.thermals[0])
            tokens = fullframe.clip_tokens(encoder, clip.thermals, scale)
            tracks = transfer.labelled_tracks(clip)
            trajectories, labels, ids = {}, {}, {}
            for k, track in enumerate(tracks):
                steps, feats = fullframe.track_trajectory(
                    tokens, track.regions, len(clip.thermals)
                )
                if len(steps):
                    trajectories[k] = (steps, feats)
                    labels[k], ids[k] = track.label, track.id
            partial = out.with_suffix(".partial.npz")
            fullframe.save_trajectories(
                str(partial),
                trajectories,
                labels,
                ids,
                tokens.mean((1, 2)).numpy().astype("float16"),
            )
            partial.replace(out)
        except Exception as e:  # noqa: BLE001 - listed at the end
            failed.append(clip_id)
            print(f"failed {clip_id}: {e!r}"[:200], flush=True)
        if i % 250 == 0:
            print(
                f"{i}/{len(clip_ids)} clips {time.time() - start:.0f}s",
                flush=True,
            )
    print(f"DONE; failed {len(failed)}: {failed[:20]}")
    if clip_ids and len(failed) / len(clip_ids) > args.max_error_frac:
        raise SystemExit(
            f"{len(failed)}/{len(clip_ids)} clips failed "
            f"(exceeds --max-error-frac={args.max_error_frac})"
        )


if __name__ == "__main__":
    main()
