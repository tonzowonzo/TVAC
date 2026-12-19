"""Leak-free compressed shard packing and streaming dataset for v9 SSL.

Packs unlabeled 32-frame 3-channel 48x48 radiometric thermal track tubes from
`.cptv` + `.txt` archives into compact `.npz` shards (`uint8`), while enforcing
strict split hygiene:

- Excludes any clip whose ID appears in `excluded_clip_ids` (e.g. LILA
  `official-test`, `cacophony-dev`, `cacophony-heldout`).
- Excludes any clip whose background fingerprint (`tvac.data.devsplit`)
  correlates at or above `devsplit.LINK_CORR` (0.93) with an excluded camera
  fingerprint bank, preventing re-exported evaluation cameras from leaking.
"""

from __future__ import annotations

import collections
import dataclasses
import gzip
import json
import os
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from tvac.data import cptv
from tvac.data import crops
from tvac.data import devsplit
from tvac.data import thermal


@dataclasses.dataclass(frozen=True)
class ShardRecord:
    """Metadata for a single packed `.npz` shard."""

    filename: str
    n_tracks: int


def load_excluded_clip_ids(
    paths: Sequence[str | os.PathLike[str]],
) -> set[int]:
    """Loads clip IDs to exclude from JSON, CSV/CSV.GZ, or text split files.

    Args:
        paths: Paths to split files. Supports LILA official split JSON
            (`{"test": [{"id": ...}]}`), CSV/CSV.GZ with a `clip` or `id`
            column, or newline-delimited integer clip IDs.

    Returns:
        Set of integer clip IDs to exclude from SSL pretraining.
    """
    excluded: set[int] = set()
    for raw_path in paths:
        path = pathlib.Path(raw_path)
        name = path.name.lower()
        if name.endswith(".json"):
            data = json.loads(path.read_text())
            if isinstance(data, dict) and "test" in data:
                for entry in data["test"]:
                    if isinstance(entry, dict) and "id" in entry:
                        excluded.add(int(entry["id"]))
                    else:
                        excluded.add(int(entry))
            elif isinstance(data, list):
                for entry in data:
                    if isinstance(entry, dict) and "id" in entry:
                        excluded.add(int(entry["id"]))
                    else:
                        excluded.add(int(entry))
        elif name.endswith(".csv") or name.endswith(".csv.gz"):
            df = pd.read_csv(path)
            col = "clip" if "clip" in df.columns else "id"
            excluded.update(int(x) for x in df[col].dropna().tolist())
        else:
            opener = gzip.open if name.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if s and s.lstrip("-").isdigit():
                        excluded.add(int(s))
    return excluded


def is_fingerprint_excluded(
    fp: np.ndarray | None,
    excluded_fps: np.ndarray | None,
    corr_threshold: float = devsplit.LINK_CORR,
) -> bool:
    """Returns True if `fp` correlates with any excluded background fingerprint.

    Args:
        fp: Unit-normalized 1D float32 clip fingerprint, or `None`.
        excluded_fps: Unit-normalized 2D float32 array `(M, D)` of excluded
            fingerprints, or `None`.
        corr_threshold: Minimum dot-product correlation considered a match.

    Returns:
        True when `fp` matches any row of `excluded_fps` at or above
        `corr_threshold`.
    """
    if fp is None or excluded_fps is None or len(excluded_fps) == 0:
        return False
    dots = excluded_fps @ fp.astype(np.float32, copy=False)
    return bool(float(np.max(dots)) >= corr_threshold)


def _resample_tube_u8(tube: np.ndarray, n_frames: int) -> np.ndarray:
    """Uniformly resamples a `(T, 3, H, W)` uint8 tube to `n_frames` frames."""
    if len(tube) == n_frames:
        return np.ascontiguousarray(tube, dtype=np.uint8)
    pick = np.linspace(0, len(tube) - 1, n_frames).round().astype(int)
    return np.ascontiguousarray(tube[pick], dtype=np.uint8)


def _clip_id_from_path(cptv_path: pathlib.Path, meta: dict[str, Any]) -> int:
    """Extracts an integer clip ID from `.txt` metadata or filename stem."""
    raw_id = meta.get("id")
    if raw_id is not None:
        try:
            return int(raw_id)
        except (TypeError, ValueError):
            pass
    stem = cptv_path.stem
    if stem.isdigit():
        return int(stem)
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else abs(hash(str(cptv_path))) % (2**31)


def _flush_shard(
    out_dir: pathlib.Path,
    shard_idx: int,
    tubes: list[np.ndarray],
    lengths: list[int],
    clip_ids: list[int],
    tags: list[str],
    *,
    compressed: bool = True,
) -> ShardRecord:
    """Writes buffered tracks to `shard_<idx:05d>.npz`."""
    filename = f"shard_{shard_idx:05d}.npz"
    path = out_dir / filename
    saver = np.savez_compressed if compressed else np.savez
    saver(
        path,
        tubes=np.stack(tubes, axis=0).astype(np.uint8, copy=False),
        lengths=np.asarray(lengths, dtype=np.uint16),
        clip_ids=np.asarray(clip_ids, dtype=np.int64),
        tags=np.asarray(tags, dtype=str),
    )
    return ShardRecord(filename=filename, n_tracks=len(tubes))


def pack_cptv_dir_to_shards(
    data_dir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    n_frames: int = 32,
    shard_size: int = 2048,
    max_tracks: int | None = None,
    excluded_clip_ids: set[int] | None = None,
    excluded_fingerprints: np.ndarray | None = None,
    corr_threshold: float = devsplit.LINK_CORR,
    drop_false_positives: bool = False,
    min_track_frames: int = crops.MIN_CLEAN_FRAMES,
    compressed: bool = True,
) -> dict[str, Any]:
    """Packs `.cptv` + `.txt` tracks into leak-free compressed `.npz` shards.

    Args:
        data_dir: Root directory scanned recursively for `.cptv` + `.txt` pairs.
        out_dir: Output directory for `shard_*.npz` and `manifest.json`.
        n_frames: Fixed temporal length per stored tube (default `32`).
        shard_size: Maximum number of tracks stored per `.npz` shard.
        max_tracks: Optional cap on total tracks packed (useful for smoke/pilot
            runs).
        excluded_clip_ids: Clip IDs refused from packing (e.g. official test).
        excluded_fingerprints: Optional `(M, D)` unit-normalized fingerprints
            of excluded evaluation clips.
        corr_threshold: Background fingerprint correlation threshold.
        drop_false_positives: If True, skips tracks explicitly tagged
            `false-positive`.
        min_track_frames: Minimum usable frames required to pack a track.
        compressed: If True, uses `np.savez_compressed` (3–5x smaller on disk).

    Returns:
        Manifest dictionary summarizing packed shards and exclusion counts.
    """
    src = pathlib.Path(data_dir)
    dst = pathlib.Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    excl_ids = excluded_clip_ids or set()

    cptv_files = sorted(src.rglob("*.cptv"))
    buf_tubes: list[np.ndarray] = []
    buf_lengths: list[int] = []
    buf_clip_ids: list[int] = []
    buf_tags: list[str] = []
    shards: list[ShardRecord] = []

    clips_scanned = 0
    excluded_by_id = 0
    excluded_by_fp = 0
    clips_failed = 0
    total_tracks = 0

    for cptv_path in cptv_files:
        txt_path = cptv_path.with_suffix(".txt")
        if not txt_path.exists():
            continue
        clips_scanned += 1
        try:
            meta = json.loads(txt_path.read_text())
        except Exception:
            clips_failed += 1
            continue

        clip_id = _clip_id_from_path(cptv_path, meta)
        if clip_id in excl_ids:
            excluded_by_id += 1
            continue

        try:
            clip = cptv.read_clip(cptv_path)
        except Exception:
            clips_failed += 1
            continue

        if len(clip.thermals) < 2:
            continue

        if excluded_fingerprints is not None and len(excluded_fingerprints) > 0:
            fp = devsplit.fingerprint(clip.thermals[0], clip.thermals[-1])
            if is_fingerprint_excluded(
                fp, excluded_fingerprints, corr_threshold=corr_threshold
            ):
                excluded_by_fp += 1
                continue

        scale = thermal.kelvin_scale(clip.thermals[0])
        bg = crops.clip_background(clip.thermals, clip.ffc_frames)

        for track in clip.tracks:
            human_tags = [
                str(t).strip().lower()
                for t in track.human_tags
                if str(t).strip()
            ]
            tag = human_tags[0] if human_tags else ""
            if drop_false_positives and tag == "false-positive":
                continue
            usable = crops.usable_regions(
                track.regions, len(clip.thermals), clip.ffc_frames
            )
            if len(usable) < min_track_frames:
                continue

            tube_raw = crops.track_tube_v3(
                clip.thermals,
                usable,
                scale,
                background=bg,
                n_out=n_frames,
                side=48,
                min_window=32,
            )
            if len(tube_raw) == 0:
                continue

            buf_tubes.append(_resample_tube_u8(tube_raw, n_frames))
            buf_lengths.append(min(len(usable), 65535))
            buf_clip_ids.append(clip_id)
            buf_tags.append(tag)
            total_tracks += 1

            if len(buf_tubes) >= shard_size:
                shards.append(
                    _flush_shard(
                        dst,
                        len(shards),
                        buf_tubes,
                        buf_lengths,
                        buf_clip_ids,
                        buf_tags,
                        compressed=compressed,
                    )
                )
                buf_tubes.clear()
                buf_lengths.clear()
                buf_clip_ids.clear()
                buf_tags.clear()

            if max_tracks is not None and total_tracks >= max_tracks:
                break

        if max_tracks is not None and total_tracks >= max_tracks:
            break

    if buf_tubes:
        shards.append(
            _flush_shard(
                dst,
                len(shards),
                buf_tubes,
                buf_lengths,
                buf_clip_ids,
                buf_tags,
                compressed=compressed,
            )
        )

    manifest: dict[str, Any] = {
        "version": 1,
        "n_frames": n_frames,
        "side": 48,
        "channels": 3,
        "total_tracks": total_tracks,
        "clips_scanned": clips_scanned,
        "excluded_by_id": excluded_by_id,
        "excluded_by_fingerprint": excluded_by_fp,
        "clips_failed": clips_failed,
        "shards": [dataclasses.asdict(s) for s in shards],
    }
    tmp = dst / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(dst / "manifest.json")
    return manifest


class ShardTubeDataset(torch.utils.data.Dataset[torch.Tensor]):
    """Low-RAM streaming dataset over packed `.npz` thermal tube shards.

    Keeps at most `max_cached_shards` decompressed shards in an LRU cache per
    worker process so training over 500k–5M tracks stays well under 1 GB RAM.
    """

    def __init__(
        self,
        shard_dir: str | os.PathLike[str],
        *,
        max_cached_shards: int = 2,
    ) -> None:
        """Initializes the dataset from `shard_dir/manifest.json`.

        Args:
            shard_dir: Directory containing `manifest.json` and `shard_*.npz`.
            max_cached_shards: Maximum decompressed shards retained in memory.

        Raises:
            FileNotFoundError: If `manifest.json` does not exist.
            ValueError: If the manifest contains zero tracks.
        """
        self.shard_dir = pathlib.Path(shard_dir)
        manifest_path = self.shard_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())
        self.shards: list[ShardRecord] = [
            ShardRecord(
                filename=str(s["filename"]), n_tracks=int(s["n_tracks"])
            )
            for s in self.manifest.get("shards", [])
            if int(s["n_tracks"]) > 0
        ]
        self.offsets = np.cumsum([0, *[s.n_tracks for s in self.shards]])
        self.total_tracks = int(self.offsets[-1])
        if self.total_tracks == 0:
            raise ValueError(f"No tracks in SSL shard manifest: {shard_dir}")
        self.max_cached_shards = max(1, max_cached_shards)
        self._cache: collections.OrderedDict[int, np.ndarray] = (
            collections.OrderedDict()
        )

    def __len__(self) -> int:
        """Returns total number of tracks across all shards."""
        return self.total_tracks

    def _load_shard(self, shard_idx: int) -> np.ndarray:
        if shard_idx in self._cache:
            self._cache.move_to_end(shard_idx)
            return self._cache[shard_idx]
        path = self.shard_dir / self.shards[shard_idx].filename
        with np.load(path) as data:
            tubes = np.asarray(data["tubes"], dtype=np.uint8)
        self._cache[shard_idx] = tubes
        while len(self._cache) > self.max_cached_shards:
            self._cache.popitem(last=False)
        return tubes

    def __getitem__(self, index: int) -> torch.Tensor:
        """Returns a single `uint8` tensor of shape `(T, 3, 48, 48)`."""
        if index < 0:
            index += self.total_tracks
        shard_idx = int(np.searchsorted(self.offsets, index, side="right")) - 1
        local_idx = index - int(self.offsets[shard_idx])
        tubes = self._load_shard(shard_idx)
        return torch.from_numpy(np.ascontiguousarray(tubes[local_idx]))
