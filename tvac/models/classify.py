"""Single-clip HDF5 inference with a trained TVAC checkpoint."""

import dataclasses
import json
import os
import pathlib
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import torch

from tvac import device as device_lib
from tvac.data import classes
from tvac.data import crops
from tvac.data import hdf5
from tvac.data import thermal
from tvac.detect import centernet
from tvac.features import heat
from tvac.features import motion
from tvac.features import physics
from tvac.fusion import cross_track
from tvac.fusion import fuse
from tvac.fusion import pooling
from tvac.fusion import visit_cross_track
from tvac.models import augment
from tvac.models import backbone
from tvac.models import head as head_lib
from tvac.models import infer
from tvac.models import train
from tvac.models import vjepa

DEFAULT_FPS = 9.0
DEFAULT_MIN_WINDOW = 32
DEFAULT_CACHE_DIR = pathlib.Path.home() / ".cache" / "tvac" / "checkpoints"


@dataclasses.dataclass
class LoadedModel:
    """Encoder, head, and layout metadata loaded from one checkpoint."""

    encoder: torch.nn.Module
    head: head_lib.TokenHead
    pool: str
    has_physics: bool
    res: int = vjepa.INPUT_RES
    multilayer: bool = False
    class_names: tuple[str, ...] = classes.CLASSES
    physics_columns: tuple[str, ...] = ()


def _parse_hf_uri(uri: str) -> tuple[str, str, str | None]:
    """Parses `hf://<owner>/<repo>[@<revision>]/<filename>`.

    Args:
        uri: Hugging Face Hub URI starting with `hf://`.

    Returns:
        Tuple of `(repo_id, filename, revision)`.
    """
    body = uri[5:].lstrip("/")
    parts = body.split("/", 2)
    if len(parts) < 3 or not parts[0] or not parts[1] or not parts[2]:
        raise ValueError(
            f"invalid hf:// URI {uri!r}; expected "
            "hf://<owner>/<repo>[@<revision>]/<path/to/file>"
        )
    owner, repo_rev, filename = parts
    if "@" in repo_rev:
        repo, revision = repo_rev.split("@", 1)
        if not repo or not revision:
            raise ValueError(f"invalid hf:// URI {uri!r}")
    else:
        repo, revision = repo_rev, None
    return f"{owner}/{repo}", filename, revision


def resolve_checkpoint(
    spec: str | os.PathLike[str],
    cache_dir: pathlib.Path = DEFAULT_CACHE_DIR,
) -> pathlib.Path:
    """Resolves a local path, `hf://` Hub URI, or private `r2:` URI.

    Supports:
    - Local filesystem paths.
    - `hf://<owner>/<repo>[@<revision>]/<path/to/file>` downloaded and cached
      via `huggingface_hub.hf_hub_download`.
    - `r2:<bucket_key>` downloaded from private Cloudflare R2 via `rclone`.

    Args:
        spec: Local file path, `hf://...` URI, or `r2:<bucket_key>` URI.
        cache_dir: Local cache directory for downloaded checkpoints.

    Returns:
        Path to the local checkpoint file.
    """
    text = str(spec)
    if text.startswith("hf://"):
        repo_id, filename, revision = _parse_hf_uri(text)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "hf:// checkpoint URIs require `huggingface_hub`"
            ) from exc
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=str(cache_dir / "hf"),
        )
        return pathlib.Path(downloaded)

    if not text.startswith("r2:"):
        path = pathlib.Path(text)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        return path

    key = text[3:].lstrip("/")
    local = cache_dir / key
    if local.is_file():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env_file = pathlib.Path(env.get("R2_ENV_FILE", ".env.cloud"))
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env.setdefault(k.strip(), v.strip())
    bucket = env.get("R2_BUCKET", "")
    acct = env.get("R2_ACCOUNT_ID", "")
    endpoint = env.get(
        "R2_ENDPOINT",
        f"https://{acct}.r2.cloudflarestorage.com" if acct else "",
    )
    if not (
        bucket
        and endpoint
        and env.get("R2_ACCESS_KEY_ID")
        and env.get("R2_SECRET_ACCESS_KEY")
    ):
        raise RuntimeError(
            "r2: checkpoint URIs require R2_BUCKET, R2_ACCESS_KEY_ID, "
            "R2_SECRET_ACCESS_KEY, and R2_ACCOUNT_ID (or .env.cloud)"
        )
    env.update(
        RCLONE_CONFIG_R2_TYPE="s3",
        RCLONE_CONFIG_R2_PROVIDER="Cloudflare",
        RCLONE_CONFIG_R2_ACCESS_KEY_ID=env["R2_ACCESS_KEY_ID"],
        RCLONE_CONFIG_R2_SECRET_ACCESS_KEY=env["R2_SECRET_ACCESS_KEY"],
        RCLONE_CONFIG_R2_ENDPOINT=endpoint,
        RCLONE_CONFIG_R2_ACL="private",
        RCLONE_CONFIG_R2_NO_CHECK_BUCKET="true",
    )
    subprocess.run(
        [
            "rclone",
            "copyto",
            "--config",
            "/dev/null",
            f"r2:{bucket}/{key}",
            str(local),
        ],
        env=env,
        check=True,
    )
    return local


def load_model(
    checkpoint: str | os.PathLike[str],
    device: str | None = None,
    res: int = vjepa.INPUT_RES,
) -> LoadedModel:
    """Loads EMA encoder and head weights from a TVAC checkpoint.

    Args:
        checkpoint: Path to `<phase>.pt`, `hf://...`, or `r2:<key>` URI.
        device: Torch device (default: CUDA, else MPS, else CPU).
        res: Encoder spatial resolution.

    Returns:
        LoadedModel ready for inference.
    """
    path = resolve_checkpoint(checkpoint)
    dev = device or device_lib.default()
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    ckpt_head = ckpt["head"]
    encoder = backbone.from_checkpoint(ckpt)
    n_tokens = int(ckpt_head["pos"].shape[1])
    pools = [
        p
        for p in vjepa.POOLING
        if vjepa.n_cells(augment.N_FRAMES, res, p) == n_tokens
    ]
    if not pools:
        raise ValueError(
            f"{path.name} has {n_tokens} tokens; no pooling layout fits"
        )
    pool = pools[0]
    n_physics = (
        int(ckpt_head["phys_center"].shape[0])
        if "phys_center" in ckpt_head
        else 0
    )
    n_layers = (
        int(ckpt_head["layer_logits"].shape[0])
        if "layer_logits" in ckpt_head
        else 1
    )
    n_classes = int(ckpt_head["head.2.weight"].shape[0])
    class_names = classes.by_count(n_classes)
    embed_dim = int(encoder.embed_dim)  # type: ignore[arg-type]
    head = head_lib.TokenHead(
        n_classes,
        n_tokens,
        embed_dim,
        n_physics=n_physics,
        n_layers=n_layers,
    )
    train.load_for_inference(str(path), encoder, head)
    encoder = encoder.to(dev).eval()
    head = head.to(dev).eval()
    return LoadedModel(
        encoder=encoder,
        head=head,
        pool=pool,
        has_physics=n_physics > 0,
        res=res,
        multilayer=n_layers > 1,
        class_names=class_names,
        physics_columns=physics.token_columns_by_count(n_physics),
    )


def track_physics_vector(
    clip: hdf5.Clip,
    regions: np.ndarray,
    scale: float,
    fps: float = DEFAULT_FPS,
    columns: tuple[str, ...] = physics.TOKEN_COLUMNS,
) -> np.ndarray:
    """Computes physics token features from raw frames and track boxes.

    MP4-only blob features are left as NaN, which `TokenHead` masks with its
    learned missing-feature representation.

    Args:
        clip: Loaded HDF5 or CPTV clip.
        regions: Usable track boxes `(n, 7)` from `crops.usable_regions`.
        scale: Raw units per kelvin.
        fps: Frame rate in frames per second.
        columns: Feature column ordering (default `physics.TOKEN_COLUMNS`;
            use `physics.V8_TOKEN_COLUMNS` for v8).

    Returns:
        float32 vector of shape `(len(columns),)`.
    """
    height, width = clip.thermals.shape[1:]
    feats: dict[str, float] = {}
    feats.update(
        heat.clip_context(clip.start_time, clip.model, clip.thermals[0])
    )
    feats.update(
        heat.track_heat_features(clip.thermals, regions, clip.ffc_frames, scale)
    )
    if len(regions) >= 2:
        pts = np.column_stack(
            [
                (regions[:, 0] + regions[:, 2]) / 2.0,
                (regions[:, 1] + regions[:, 3]) / 2.0,
                regions[:, 4].astype(float),
            ]
        )
        feats.update(motion.point_features(pts.tolist(), fps, width, height))
        feats["start_t"] = float(regions[0, 4]) / fps
    physics.add_v8_derived(feats)
    return np.array(
        [feats.get(col, np.nan) for col in columns],
        dtype=np.float32,
    )


def classify_clip(
    clip: hdf5.Clip,
    model: LoadedModel,
    *,
    min_window: int = DEFAULT_MIN_WINDOW,
    scores_path: str | os.PathLike[str] | None = None,
    cross_track_checkpoint: str | os.PathLike[str] | None = None,
    visit_buffer: visit_cross_track.VisitRingBuffer | None = None,
    clip_timestamp: int = 0,
    detector_checkpoint: str | os.PathLike[str] | None = None,
    top_k: int = 3,
    fps: float = DEFAULT_FPS,
) -> list[dict[str, Any]]:
    """Classifies every usable track in one HDF5 or CPTV clip.

    Args:
        clip: Loaded HDF5 or CPTV clip.
        model: Loaded TVAC encoder + head.
        min_window: Minimum v3 crop window in frame pixels (32 for v7, 48 v6).
        scores_path: Optional `<phase>_scores.json` to apply clip pooling.
        cross_track_checkpoint: Optional `ClipCrossTrackTransformer` checkpoint
            (`.pt`, `.safetensors`, or `hf://` URI) for single-clip attention.
        visit_buffer: Optional rolling `VisitRingBuffer` for causal 5-min
            same-camera visit context (default pipeline mode for 19-class v8+).
        clip_timestamp: Clip UNIX timestamp in seconds for `visit_buffer`.
        detector_checkpoint: Optional `ThermalCenterNet` checkpoint (`.pt`,
            `.safetensors`, or `hf://` URI) to auto-track raw frames without
            upstream `.txt` boxes.
        top_k: Number of top classes to include per track.
        fps: Clip frame rate for motion features.

    Returns:
        One result dict per usable track in `clip.tracks`.
    """
    if not len(clip.thermals):
        return []
    tracks = clip.tracks
    if detector_checkpoint is not None:
        det_path = resolve_checkpoint(detector_checkpoint)
        dev = str(next(model.encoder.parameters()).device)
        det_model = centernet.load_detector(det_path, device=dev)
        tracks = centernet.detect_and_track_clip(clip, det_model, dev)
    if not tracks:
        return []
    scale = thermal.kelvin_scale(clip.thermals[0])
    bg = crops.clip_background(clip.thermals, clip.ffc_frames)
    kept: list[tuple[hdf5.HdfTrack, np.ndarray]] = []
    crop_list: list[np.ndarray] = []
    phys_list: list[np.ndarray] = []
    for tr in tracks:
        regions = crops.usable_regions(
            tr.regions, len(clip.thermals), clip.ffc_frames
        )
        if not len(regions):
            continue
        kept.append((tr, regions))
        crop_list.append(
            crops.track_tube_v3(
                clip.thermals,
                regions,
                scale,
                bg,
                n_out=augment.N_FRAMES,
                side=crops.V3_VIEW,
                min_window=min_window,
            )
        )
        if model.has_physics:
            cols = model.physics_columns or physics.TOKEN_COLUMNS
            phys_list.append(
                track_physics_vector(clip, regions, scale, fps, columns=cols)
            )
    if not kept:
        return []

    crop_arr = np.stack(crop_list)
    phys_arr = np.stack(phys_list) if model.has_physics else None
    probs = infer.predict_proba(
        model.encoder,
        model.head,
        crop_arr,
        res=model.res,
        physics=phys_arr,
        pool=model.pool,
        multilayer=model.multilayer,
    )
    phys_df = (
        pd.DataFrame(phys_arr, columns=list(model.physics_columns))
        if phys_arr is not None and model.physics_columns
        else None
    )
    if visit_buffer is not None and len(probs) > 0:
        probs = visit_buffer.step(
            probs,
            clip_timestamp,
            physics_df=phys_df,
        ).astype(np.float32)
    elif cross_track_checkpoint is not None and len(probs) > 1:
        ct_path = resolve_checkpoint(cross_track_checkpoint)
        ct_model = cross_track.load_cross_track(ct_path, device="cpu")
        probs = cross_track.apply_cross_track(
            probs,
            np.full(len(probs), clip.id, dtype=np.int64),
            ct_model,
            physics_df=phys_df,
        ).astype(np.float32)
    elif scores_path is not None:
        scores = json.loads(pathlib.Path(scores_path).read_text())
        clip_beta = float(scores.get("params", {}).get("clip_beta", 0.0))
        if clip_beta > 0 and len(probs) > 1:
            logp = np.log(probs.astype(np.float64) + fuse.EPS)
            meta = pd.DataFrame({"clip": [clip.id] * len(probs)})
            fp_idx = model.class_names.index("false-positive")
            pooled = pooling.clip_pool(logp, meta, clip_beta, fp_idx)
            probs = np.exp(pooled).astype(np.float32)

    k = max(1, min(top_k, len(model.class_names)))
    results: list[dict[str, Any]] = []
    for (tr, regions), p in zip(kept, probs, strict=True):
        order = np.argsort(p)[::-1][:k]
        top_items = [
            {"label": model.class_names[int(i)], "prob": round(float(p[i]), 4)}
            for i in order
        ]
        results.append(
            {
                "clip_id": clip.id,
                "track_id": tr.id,
                "label": top_items[0]["label"],
                "confidence": top_items[0]["prob"],
                "top_k": top_items,
                "n_frames": int(len(regions)),
                "start_frame": int(regions[0, 4]),
                "end_frame": int(regions[-1, 4]),
                "human_tags": list(tr.human_tags),
            }
        )
    return results
