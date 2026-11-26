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
from tvac.tracking import animalness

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
    "animal-cold": (
        "was cut off a human-labelled animal track and is cold ({hot}), so "
        "the animal is not in this piece"
    ),
    "fp-species-tracked": (
        "overlaps only false-positive tracks; it is hot ({hot}) but the "
        "clip's '{species}' is already tracked by another piece at the same "
        "time"
    ),
    "fp-no-heat-evidence": (
        "overlaps only false-positive tracks; the clip names only "
        "'{species}', which heat cannot confirm"
    ),
    "clip-animal-rejected": (
        "overlaps only false-positive tracks and is hot ({hot}) in a "
        "'{species}' clip, but full-frame animal-ness is {animalness:.2f}"
    ),
    "clip-animal-unverified": (
        "overlaps only false-positive tracks and is hot ({hot}) in a "
        "'{species}' clip, but no full-frame animal-ness is available"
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
    species: str = "",
    animalness: float = float("nan"),
) -> str:
    """A one-sentence explanation of a piece's label.

    Args:
        orig: Original label.
        new: Transferred label.
        rule: The deciding transfer rule.
        heat: Piece heat (K) as stored in the ledger.
        n_src: Number of original tracks merged into the piece.
        was_split: The piece was cut out of a longer track.
        species: The single animal the clip's human label names, if any.
        animalness: Full-frame animal-ness of the piece, if known.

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
        base = _BASE_REASON[rule].format(
            new=new, hot=hot, species=species, animalness=animalness
        )
        if rule == "clip-animal" and np.isfinite(animalness):
            base += f" and full-frame animal-ness is {animalness:.2f}"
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
    rules: transfer.Rules = transfer.RULES_V1,
    trajectories: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[dict[str, Any]]:
    """Ledger rows for one clip.

    Args:
        meta: The clip's LILA metadata (`labels`, `location`, `tracks`).
        hdf_path: The clip's raw HDF5 file.
        official_split: "train", "test" or "none".
        our_split: "train" or "test".
        params: Repair thresholds.
        rules: Transfer rule version. From v2 the reason quotes the heat the
            rules used, a merged piece's original label is that of its
            longest source track, and "split" ignores boxes past the clip.
        trajectories: Per original-track index, (tubelet indices, animal
            probabilities) from the full-frame probe; needed by v2.

    Returns:
        One row per repaired piece.
    """
    v1 = rules.version == "v1"
    trajectories = trajectories or {}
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
    n_frames = len(clip.thermals)
    in_clip = [
        o.regions[(o.regions[:, 4] >= 0) & (o.regions[:, 4] < n_frames)]
        for o in old
    ]
    piece_animalness = [
        animalness.piece_animalness(
            int(p.regions[0, 4]),
            int(p.regions[-1, 4]),
            [trajectories[k] for k in p.src if k in trajectories],
        )
        for p in pieces
    ]
    cut_off = [
        len(p.src) == 1
        and len(p.regions) < len(in_clip[p.src[0]]) * SPLIT_FRACTION
        for p in pieces
    ]
    results = transfer.transfer(
        [p.regions for p in pieces],
        old,
        animals,
        clip.thermals,
        scale,
        rules=rules,
        animalness=piece_animalness,
        cut_off=cut_off,
    )
    species = next(iter(animals)) if len(animals) == 1 else ""
    rows = []
    for i, (p, t) in enumerate(zip(pieces, results, strict=True)):
        main = p.src[0] if v1 else max(p.src, key=lambda k: len(in_clip[k]))
        first = old[main]
        modelled = (
            first.label in classes.ANIMALS or first.label == "false-positive"
        )
        orig = first.label if modelled else "excluded"
        new = "excluded" if t.label == transfer.EXCLUDED else t.label
        source_len = len(first.regions) if v1 else len(in_clip[main])
        was_split = (
            len(p.regions) < source_len * SPLIT_FRACTION and len(p.src) == 1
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
                orig_tag_conf=clip.tracks[main].human_confidence,
                orig_cacophony_ai_tag=clip.tracks[main].ai_tag or "",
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
                    orig,
                    new,
                    t.rule,
                    p.heat if v1 else t.hot_k,
                    len(p.src),
                    was_split=was_split,
                    species=species,
                    animalness=np.nan if v1 else piece_animalness[i],
                ),
                **(
                    {}
                    if v1
                    else dict(
                        rules_version=rules.version,
                        hot_K=round(t.hot_k, 3),
                        animalness=round(piece_animalness[i], 3),
                    )
                ),
            )
        )
    return rows
