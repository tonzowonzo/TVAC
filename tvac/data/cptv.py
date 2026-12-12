"""Reading Cacophony's raw `.cptv` thermal clips and `.txt` track metadata.

Each `.cptv` clip is paired with a JSON `.txt` (or `.json`) metadata file
holding camera metadata and human/automatic track tags. `read_clip` returns
the same `hdf5.Clip` / `hdf5.HdfTrack` dataclasses used throughout TVAC so
downstream cropping, physics extraction, auditing, and inference work
identically on `.hdf5` and `.cptv` inputs.
"""

import contextlib
import json
import os
import pathlib
import re
import struct
from typing import Any

import numpy as np
from cptv import CPTVReader as _BaseCPTVReader

from tvac.data import hdf5

FFC_PERIOD_S = 10.0
_LEADING_INT = re.compile(r"^(\d+)")


class CPTVReader(_BaseCPTVReader):
    """`CPTVReader` with automatic endianness detection for 16-bit frames.

    Some Cacophony TC2 camera firmware releases (late 2024 through late 2025,
    plus un-updated devices) packed `bit_width == 16` delta-delta streams as
    little-endian `<i2`, whereas upstream `python-cptv` always decodes them as
    big-endian `>i2`, causing ~327 K horizontal striping across the frame. For
    `bit_width == 16`, comparing the cumulative-sum dynamic range separates the
    correct endianness (~200-5,000 counts) from the byte-swapped stream
    (~2,000,000 counts) by three orders of magnitude.
    """

    def _decompress_frame(
        self,
        current_frame: np.ndarray,
        source: np.ndarray,
        packed_bit_width: int,
    ) -> np.ndarray:
        if packed_bit_width != 16:
            result: np.ndarray = super()._decompress_frame(
                current_frame, source, packed_bit_width
            )
            return result
        n_pix = int(self.x_resolution * self.y_resolution)
        expected = 4 + 2 * (n_pix - 1)
        if len(source) < expected:
            result = super()._decompress_frame(
                current_frame, source, packed_bit_width
            )
            return result
        s0 = struct.unpack("<i", bytes(source[:4]))[0]
        raw_deltas = memoryview(source[4:expected])
        be = np.empty(n_pix, dtype=np.int32)
        be[0] = s0
        be[1:] = np.frombuffer(raw_deltas, dtype=">i2")
        be_cs = np.cumsum(be)

        le = np.empty(n_pix, dtype=np.int32)
        le[0] = s0
        le[1:] = np.frombuffer(raw_deltas, dtype="<i2")
        le_cs = np.cumsum(le)

        be_span = int(be_cs.max() - be_cs.min())
        le_span = int(le_cs.max() - le_cs.min())
        chosen = le_cs if le_span < be_span else be_cs
        current_frame += chosen.astype(current_frame.dtype)
        pix_signed: np.ndarray = current_frame[self._get_snake()]
        return pix_signed.astype(np.uint16)


def _decode_bytes(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace").strip()
    return str(value).strip()


def _find_metadata(
    cptv_path: pathlib.Path,
    metadata_path: str | os.PathLike[str] | None = None,
) -> pathlib.Path | None:
    if metadata_path is not None:
        p = pathlib.Path(metadata_path)
        return p if p.is_file() else None
    for suffix in (".txt", ".json"):
        cand = cptv_path.with_suffix(suffix)
        if cand.is_file():
            return cand
    return None


def _parse_clip_id(meta: dict[str, Any], path: pathlib.Path) -> int:
    raw = meta.get("id")
    if raw is not None:
        try:
            return int(raw)
        except (TypeError, ValueError):
            pass
    m = _LEADING_INT.match(path.stem)
    return int(m.group(1)) if m else -1


def _parse_positions(raw_positions: list[Any]) -> np.ndarray:
    rows: list[tuple[int, int, int, int, int, int, int]] = []
    for pos in raw_positions:
        if not isinstance(pos, dict):
            continue
        if pos.get("blank", False):
            continue
        frame = pos.get("order")
        if frame is None:
            frame = pos.get("frame_number")
        if frame is None:
            continue
        x = pos.get("x")
        y = pos.get("y")
        w = pos.get("width")
        h = pos.get("height")
        if x is None or y is None or w is None or h is None:
            continue
        xi, yi, wi, hi = int(x), int(y), int(w), int(h)
        if wi <= 0 or hi <= 0:
            continue
        mass = int(pos.get("mass") or 0)
        rows.append((xi, yi, xi + wi, yi + hi, int(frame), mass, 0))
    if not rows:
        return np.empty((0, 7), dtype=np.int64)
    rows.sort(key=lambda r: r[4])
    return np.asarray(rows, dtype=np.int64)


def _parse_human_tags(
    raw_tags: list[Any],
) -> tuple[tuple[str, ...], float]:
    seen: list[str] = []
    confs: list[float] = []
    for tag in raw_tags:
        if not isinstance(tag, dict):
            continue
        if tag.get("automatic", True):
            continue
        what = str(tag.get("what") or "").strip().lower()
        if not what:
            continue
        if what not in seen:
            seen.append(what)
        conf = tag.get("confidence")
        if conf is not None:
            with contextlib.suppress(TypeError, ValueError):
                confs.append(float(conf))
    max_conf = max(confs) if confs else float("nan")
    return tuple(seen), max_conf


def _parse_tracks(meta: dict[str, Any]) -> tuple[hdf5.HdfTrack, ...]:
    raw_tracks = meta.get("Tracks")
    if raw_tracks is None:
        raw_tracks = meta.get("tracks") or []
    tracks: list[hdf5.HdfTrack] = []
    for raw in raw_tracks:
        if not isinstance(raw, dict):
            continue
        regions = _parse_positions(raw.get("positions") or [])
        human_tags, human_conf = _parse_human_tags(raw.get("tags") or [])
        ai_tag_raw = raw.get("ai_tag")
        ai_tag = str(ai_tag_raw) if ai_tag_raw is not None else None
        tracks.append(
            hdf5.HdfTrack(
                id=int(raw.get("id", -1)),
                regions=regions,
                human_tags=human_tags,
                ai_tag=ai_tag,
                human_confidence=human_conf,
            )
        )
    return tuple(tracks)


def read_clip(
    path: str | os.PathLike[str],
    frames: bool = True,
    metadata_path: str | os.PathLike[str] | None = None,
) -> hdf5.Clip:
    """Reads a `.cptv` clip and its companion `.txt`/`.json` metadata.

    Skips synthetic `background_frame=True` frames prepended in CPTV v2 so
    frame indices align 0-based with track `order` / `frame_number` values.

    Args:
        path: Path to `<clip>.cptv`.
        frames: If False, skips decoding thermal pixels and returns an empty
            `(0, 0, 0)` array.
        metadata_path: Optional explicit path to the companion JSON metadata.

    Returns:
        An `hdf5.Clip` with identical structure to `hdf5.read_clip`.
    """
    cptv_path = pathlib.Path(path)
    meta_file = _find_metadata(cptv_path, metadata_path)
    meta: dict[str, Any] = (
        json.loads(meta_file.read_text(encoding="utf-8"))
        if meta_file is not None
        else {}
    )

    pix_list: list[np.ndarray] = []
    ffc_list: list[int] = []
    hdr_model = ""
    hdr_start = ""
    with cptv_path.open("rb") as f:
        reader = CPTVReader(f)
        hdr_model = _decode_bytes(getattr(reader, "model", None))
        ts = getattr(reader, "timestamp", None)
        if ts is not None:
            hdr_start = ts.isoformat()
        if frames:
            idx = 0
            for fr in reader:
                if getattr(fr, "background_frame", False):
                    continue
                pix_list.append(np.asarray(fr.pix, dtype=np.uint16))
                t_on = getattr(fr, "time_on", None)
                t_ffc = getattr(fr, "last_ffc_time", None)
                if (
                    t_on is not None
                    and t_ffc is not None
                    and (t_on - t_ffc).total_seconds() < FFC_PERIOD_S
                ):
                    ffc_list.append(idx)
                idx += 1

    thermals = (
        np.stack(pix_list, axis=0)
        if pix_list
        else np.empty((0, 0, 0), dtype=np.uint16)
    )
    model = str(meta.get("model") or hdr_model)
    start_time = str(meta.get("recordingDateTime") or hdr_start)
    return hdf5.Clip(
        id=_parse_clip_id(meta, cptv_path),
        thermals=thermals,
        ffc_frames=np.asarray(ffc_list, dtype=np.int64),
        start_time=start_time,
        model=model,
        tracks=_parse_tracks(meta),
    )


def read_clip_any(
    path: str | os.PathLike[str],
    frames: bool = True,
) -> hdf5.Clip:
    """Reads either a `.cptv` or `.hdf5` clip into an `hdf5.Clip`."""
    p = pathlib.Path(path)
    if p.suffix.lower() == ".cptv":
        return read_clip(p, frames=frames)
    return hdf5.read_clip(p, frames=frames)
