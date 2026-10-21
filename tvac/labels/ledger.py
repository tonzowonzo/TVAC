"""The label ledger: every repaired piece with its provenance and reason.

One row per repaired piece records the original track(s) and tags, what
repair did, the transferred label, the deciding rule and evidence, and a
plain-English reason.
"""

import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from tvac.data import classes
from tvac.data import hdf5
from tvac.data import thermal
from tvac.labels import repair
from tvac.labels import transfer

SPLIT_FRACTION = 0.98

_BASE_REASON = {
    "animal": "overlaps a human-labelled '{new}' track on most of its frames",
    "clip-animal": (
        "overlaps only false-positive tracks, but is hot ({hot}) and the "
        "clip's human label names only '{new}'"
    ),
    "new-fp": (
        "matches no labelled track, the clip has no labelled animal, and it "
        "is cold"
    ),
    "conflict": "overlaps human-labelled tracks of different species",
    "fp-but-hot": (
        "overlaps only false-positive tracks but is hot ({hot}) and the clip "
        "names several species, so ambiguous"
    ),
    "other": (
        "overlaps a track tagged unidentified / poor tracking / a class we "
        "don't model"
    ),
    "unmatched": (
        "matches no labelled track while the clip has a labelled animal"
    ),
}


def reason(
    orig: str,
    new: str,
    rule: str,
    heat: float,
    n_src: int,
    *,
    was_split: bool,
) -> str:
    """A one-sentence explanation of a piece's label.

    Args:
        orig: Original label.
        new: Transferred label.
        rule: The deciding transfer rule.
        heat: Piece heat (K) as stored in the ledger.
        n_src: Number of original tracks merged into the piece.
        was_split: The piece was cut out of a longer track.

    Returns:
        "<verdict>: <evidence>.[ <repair operations>]".
    """
    hot = f"{heat:.1f} K above background"
    if rule == "fp":
        base = (
            f"overlaps only false-positive tracks and is cold ({hot})"
            if heat < transfer.HOT_K
            else "overlaps only false-positive tracks; clip has no labelled "
            "animal"
        )
    else:
        base = _BASE_REASON[rule].format(new=new, hot=hot)
    ops = ""
    if was_split:
        ops += " Piece was split off its original track at a heat change-point."
    if n_src > 1:
        ops += f" Piece merges {n_src} original tracks (fragments)."
    verdict = "unchanged" if new == orig else f"{orig} -> {new}"
    return f"{verdict}: {base}.{ops}"


def _first_points(meta: Mapping[str, Any]) -> dict[tuple, int]:
    first = {}
    for i, t in enumerate(meta["tracks"]):
        if t.get("points"):
            x, y, f = t["points"][0]
            first[(round(x, 1), round(y, 1), int(f))] = i
    return first


def _meta_index(first: dict[tuple, int], regions: np.ndarray) -> int | None:
    if not len(regions):
        return None
    r0 = regions[0]
    key = (
        round((r0[0] + r0[2]) / 2, 1),
        round((r0[1] + r0[3]) / 2, 1),
        int(r0[4]),
    )
    return first.get(key)


def clip_rows(
    meta: Mapping[str, Any],
    hdf_path: str | os.PathLike,
    official_split: str,
    our_split: str,
    params: repair.RepairParams = repair.DEFAULT_PARAMS,
) -> list[dict[str, Any]]:
    """Ledger rows for one clip.

    Args:
        meta: The clip's LILA metadata (`labels`, `location`, `tracks`).
        hdf_path: The clip's raw HDF5 file.
        official_split: "train", "test" or "none".
        our_split: "train" or "test".
        params: Repair thresholds.

    Returns:
        One row per repaired piece.
    """
    clip = hdf5.read_clip(hdf_path)
    if not len(clip.thermals):
        raise ValueError(f"clip {clip.id} has no frames")
    scale = thermal.kelvin_scale(clip.thermals[0])
    old = transfer.labelled_tracks(clip)
    first_points = _first_points(meta)
    meta_idx = [_meta_index(first_points, o.regions) for o in old]
    pieces = repair.repair_clip(
        [o.regions for o in old], clip.thermals, scale, params
    )
    labels = meta.get("labels") or []
    animals = {classes.map_tag(t) for t in labels} & classes.ANIMALS
    results = transfer.transfer(
        [p.regions for p in pieces], old, animals, clip.thermals, scale
    )
    rows = []
    for i, (p, t) in enumerate(zip(pieces, results, strict=True)):
        first = old[p.src[0]]
        modelled = (
            first.label in classes.ANIMALS or first.label == "false-positive"
        )
        orig = first.label if modelled else "excluded"
        new = "excluded" if t.label == transfer.EXCLUDED else t.label
        was_split = (
            len(p.regions) < len(first.regions) * SPLIT_FRACTION
            and len(p.src) == 1
        )
        src_tracks = [clip.tracks[k] for k in p.src]
        rows.append(
            dict(
                clip=clip.id,
                site=meta.get("location"),
                official_split=official_split,
                our_split=our_split,
                clip_human_labels="|".join(labels),
                piece=i,
                orig_hdf5_track_ids="|".join(str(old[k].id) for k in p.src),
                orig_meta_track_idx="|".join(str(meta_idx[k]) for k in p.src),
                orig_raw_tags="|".join(
                    "|".join(s.human_tags) for s in src_tracks
                ),
                orig_tag_conf=src_tracks[0].human_confidence,
                orig_cacophony_ai_tag=src_tracks[0].ai_tag or "",
                orig_label_cacophony=first.label,
                orig_label=orig,
                orig_labels_all="|".join(sorted({old[k].label for k in p.src})),
                start_frame=int(p.regions[0, 4]),
                end_frame=int(p.regions[-1, 4]),
                n_frames=len(p.regions),
                orig_n_frames=int(sum(len(old[k].regions) for k in p.src)),
                op=(
                    "merged"
                    if len(p.src) > 1
                    else ("split" if was_split else "unchanged")
                ),
                heat_K=round(p.heat, 3),
                flag_cold=p.cold,
                flag_footprint=p.footprint,
                flag_duplicate=p.duplicate,
                new_label=new,
                rule=t.rule,
                cover=round(float(t.cover), 3),
                changed=new != orig,
                reason=reason(
                    orig, new, t.rule, p.heat, len(p.src), was_split=was_split
                ),
            )
        )
    return rows
