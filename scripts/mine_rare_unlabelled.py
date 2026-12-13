"""Mine high-confidence rare species from unlabelled tracks using v8.2."""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd

from tvac.data import classes
from tvac.fusion import cross_track

DEFAULT_RARE_CLASSES: tuple[str, ...] = (
    "deer",
    "weka",
    "sheep",
    "wallaby",
    "dog",
    "penguin",
    "chicken",
    "kiwi",
    "hedgehog",
    "cat",
    "mustelid",
)


def main() -> None:
    """Selects high-confidence rare unlabelled tracks without dilution."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-logits", type=pathlib.Path, required=True)
    ap.add_argument("--tracks", type=pathlib.Path, required=True)
    ap.add_argument("--physics", type=pathlib.Path, required=True)
    ap.add_argument("--cross-track", type=pathlib.Path, required=True)
    ap.add_argument("--min-conf", type=float, default=0.85)
    ap.add_argument("--max-per-class", type=int, default=4000)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    classes19 = list(classes.V8_CLASSES)
    rare_set = set(DEFAULT_RARE_CLASSES)

    tr_df = pd.read_parquet(args.tracks)
    ph_df = pd.read_parquet(args.physics)
    tl = np.load(args.teacher_logits)
    rows = tl["rows"]
    logits = tl["logits"].astype(np.float32)
    logits -= logits.max(axis=-1, keepdims=True)
    p19 = np.exp(logits)
    p19 /= np.maximum(p19.sum(axis=-1, keepdims=True), 1e-12)

    sub_td = tr_df.iloc[rows].reset_index(drop=True)
    sub_ph = ph_df.iloc[rows].reset_index(drop=True)
    ct_model = cross_track.load_cross_track(args.cross_track, device="cpu")
    p_ref = cross_track.apply_cross_track(
        p19,
        sub_td["clip"].to_numpy(dtype=np.int64),
        ct_model,
        physics_df=sub_ph,
    )

    is_unlabelled = sub_td["label"].isna().to_numpy()
    top_idx = np.argmax(p_ref, axis=1)
    top_conf = np.max(p_ref, axis=1)

    picked: list[dict[str, object]] = []
    counts: dict[str, int] = {c: 0 for c in DEFAULT_RARE_CLASSES}
    order = np.argsort(-top_conf)
    for pos in order:
        if not is_unlabelled[pos]:
            continue
        conf = float(top_conf[pos])
        if conf < args.min_conf:
            break
        cls = classes19[int(top_idx[pos])]
        if cls not in rare_set or counts[cls] >= args.max_per_class:
            continue
        counts[cls] += 1
        picked.append(
            {
                "row": int(rows[pos]),
                "clip": int(sub_td.at[pos, "clip"]),
                "track_id": int(sub_td.at[pos, "track_id"]),
                "pseudo_label": cls,
                "confidence": round(conf, 4),
            }
        )

    out_df = pd.DataFrame(picked)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)
    print(f"Mined {len(out_df)} high-confidence rare tracks -> {args.out}")
    for cls in DEFAULT_RARE_CLASSES:
        print(f"  {cls:12s}: {counts[cls]:5d}")


if __name__ == "__main__":
    main()
