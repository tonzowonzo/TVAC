"""Cross-region few-shot fine-tuning kit (`tvac finetune`, v9 Pillar 2).

Adapts a pretrained TVAC `PretrainedThermalStudent` (`convnext-tiny`, `nano`,
or `atto`) to a new region's `.cptv` + `.txt` clips in minutes on a single GPU
or Apple Silicon MPS:

- Transfers the 2D backbone, temporal Transformer, and physics encoder.
- Replaces the final head with a fresh L2-normalized `CosineClassifier` for the
  new regional species vocabulary.
- Uses class-balanced sampling, Pillar 5 physics regularization, and optional
  box jitter (`jitter_regions`).
- Exports `model.safetensors`, `model.json`, `ood_knn.npz`, `ood_physics.npz`,
  and optional dynamic-batch `model.onnx` for drop-in use in
  `classifier-pipeline` and `tvac-edge`.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import os
import pathlib
import time

import numpy as np
import torch
from safetensors.torch import load_file
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
from torch.utils.data import WeightedRandomSampler

from tvac.data import cptv
from tvac.data import crops
from tvac.data import thermal
from tvac.features import physics as phys_lib
from tvac.models import classify as classify_lib
from tvac.models import student as student_lib
from tvac.ood import CosineKNNOOD
from tvac.ood import PhysicsScaleOOD

_IGNORED_TAGS = frozenset(
    {
        "",
        "unidentified",
        "unknown",
        "not identifiable",
        "part",
        "poor tracking",
        "animal",
        "mammal",
        "other",
        "pest",
    }
)


@dataclasses.dataclass(frozen=True)
class FewShotDataset:
    """Extracted in-memory few-shot tubes, physics, and labels."""

    tubes: np.ndarray
    physics: np.ndarray
    labels: np.ndarray
    class_names: tuple[str, ...]
    clip_ids: np.ndarray


def extract_regional_dataset(
    data_dir: str | os.PathLike[str],
    *,
    n_frames: int = 32,
    n_physics: int = 76,
    target_classes: tuple[str, ...] | list[str] | None = None,
    min_tracks: int = 5,
    max_tracks_per_class: int | None = None,
    jitter_scale: float = 0.0,
    jitter_center_px: float = 0.0,
    seed: int = 42,
) -> FewShotDataset:
    """Extracts labelled 48x48 v3 tubes and physics from `.cptv` + `.txt` clips.

    Args:
        data_dir: Directory scanned recursively for `.cptv` + `.txt` pairs.
        n_frames: Number of sampled frames per tube (`16` atto, `32` nano/tiny).
        n_physics: Physics feature count (`71` or `76`).
        target_classes: Optional explicit species list; if `None`,
            auto-discovers all human-tagged species with `>= min_tracks`.
        min_tracks: Minimum tracks required per class when auto-discovering.
        max_tracks_per_class: Optional per-class cap for balanced few-shot runs.
        jitter_scale: Optional Pillar 5 box scale jitter fraction.
        jitter_center_px: Optional Pillar 5 box centroid jitter in pixels.
        seed: Random seed for clip shuffling and jitter.

    Returns:
        `FewShotDataset` holding float32 tubes `(N, T, 3, 48, 48)`, raw physics
        `(N, P)`, int64 labels `(N,)`, sorted `class_names`, and `clip_ids`.

    Raises:
        ValueError: If fewer than 2 classes meet `min_tracks`.
    """
    root = pathlib.Path(data_dir)
    cptv_paths = sorted(
        p for p in root.rglob("*.cptv") if p.with_suffix(".txt").is_file()
    )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cptv_paths))
    cptv_paths = [cptv_paths[int(i)] for i in order]

    want = (
        {str(c).strip().lower() for c in target_classes}
        if target_classes is not None
        else None
    )
    p_cols = phys_lib.token_columns_by_count(n_physics)

    raw_items: list[tuple[str, np.ndarray, np.ndarray, int]] = []
    per_cls_count: collections.Counter[str] = collections.Counter()

    for path in cptv_paths:
        if (
            want is not None
            and max_tracks_per_class is not None
            and all(per_cls_count[c] >= max_tracks_per_class for c in want)
        ):
            break
        try:
            meta = json.loads(path.with_suffix(".txt").read_text("utf-8"))
        except Exception:
            continue
        # Fast JSON pre-filter when target_classes is specified.
        if want is not None:
            hit = False
            for tr_m in meta.get("Tracks") or meta.get("tracks") or []:
                for tg in tr_m.get("tags") or []:
                    if isinstance(tg, dict) and tg.get("automatic", False):
                        continue
                    nm = (
                        str(
                            (
                                tg.get("what") or tg.get("animal")
                                if isinstance(tg, dict)
                                else tg
                            )
                            or ""
                        )
                        .strip()
                        .lower()
                    )
                    if nm in want and (
                        max_tracks_per_class is None
                        or per_cls_count[nm] < max_tracks_per_class
                    ):
                        hit = True
                        break
                if hit:
                    break
            if not hit:
                continue

        try:
            clip = cptv.read_clip(path)
        except Exception:
            continue
        if len(clip.thermals) < 5:
            continue
        bg = crops.clip_background(clip.thermals, clip.ffc_frames)
        sc = thermal.kelvin_scale(clip.thermals[0])
        cid_s = path.stem.split("-")[0]
        cid = int(cid_s) if cid_s.isdigit() else 0

        for tr in clip.tracks:
            tags = [
                str(t).strip().lower()
                for t in tr.human_tags
                if str(t).strip().lower() not in _IGNORED_TAGS
            ]
            if not tags:
                continue
            if want is not None:
                matched = [t for t in tags if t in want]
                if not matched:
                    continue
                sp = matched[0]
            else:
                sp = tags[0]
            if (
                max_tracks_per_class is not None
                and per_cls_count[sp] >= max_tracks_per_class
            ):
                continue
            regs = crops.usable_regions(
                tr.regions, len(clip.thermals), clip.ffc_frames
            )
            if len(regs) == 0:
                continue
            if jitter_scale > 0.0 or jitter_center_px > 0.0:
                regs = crops.jitter_regions(
                    regs,
                    scale_jitter=jitter_scale,
                    center_jitter_px=jitter_center_px,
                    rng=rng,
                )
            tube = (
                crops.track_tube_v3(
                    clip.thermals,
                    regs,
                    sc,
                    bg,
                    n_out=n_frames,
                    side=48,
                    min_window=32,
                ).astype(np.float32)
                / 255.0
            )
            pvec = classify_lib.track_physics_vector(
                clip, regs, sc, columns=p_cols
            )
            pvec = np.nan_to_num(pvec, nan=0.0, posinf=0.0, neginf=0.0)
            raw_items.append((sp, tube, pvec, cid))
            per_cls_count[sp] += 1

    kept_classes = tuple(
        sorted(c for c, n in per_cls_count.items() if n >= min_tracks)
    )
    if len(kept_classes) < 2:
        raise ValueError(
            f"need at least 2 classes with >= {min_tracks} tracks; "
            f"found {dict(per_cls_count)}"
        )
    c_to_i = {c: i for i, c in enumerate(kept_classes)}
    tubes_l, phys_l, ys_l, cids_l = [], [], [], []
    for sp, tube, pvec, cid in raw_items:
        if sp in c_to_i:
            tubes_l.append(tube)
            phys_l.append(pvec)
            ys_l.append(c_to_i[sp])
            cids_l.append(cid)

    return FewShotDataset(
        tubes=np.stack(tubes_l, axis=0).astype(np.float32),
        physics=np.stack(phys_l, axis=0).astype(np.float32),
        labels=np.asarray(ys_l, dtype=np.int64),
        class_names=kept_classes,
        clip_ids=np.asarray(cids_l, dtype=np.int64),
    )


def _load_base_weights(
    model: student_lib.PretrainedThermalStudent,
    checkpoint: str | os.PathLike[str],
) -> None:
    """Loads pretrained TVAC student weights, skipping mismatched head."""
    path = classify_lib.resolve_checkpoint(str(checkpoint))
    if path.suffix == ".safetensors":
        sd = load_file(str(path), device="cpu")
    else:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        sd = raw.get("ema") or raw.get("student") or raw
    cur = model.state_dict()
    filtered = {
        k: v
        for k, v in sd.items()
        if k in cur
        and not k.startswith("classifier.")
        and cur[k].shape == v.shape
    }
    model.load_state_dict(filtered, strict=False)


def finetune_fewshot(
    dataset: FewShotDataset,
    *,
    base_checkpoint: str | os.PathLike[str] | None,
    arch: str = "convnext-tiny",
    out_dir: str | os.PathLike[str],
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    unfreeze_backbone: bool = False,
    backbone_lr_scale: float = 0.05,
    physics_noise: float = 0.15,
    physics_feature_dropout: float = 0.10,
    export_onnx: bool = True,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, object]:
    """Fine-tunes a TVAC student with a CosineClassifier head and exports."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    n_classes = len(dataset.class_names)
    n_frames = int(dataset.tubes.shape[1])
    n_physics = int(dataset.physics.shape[1])

    model = student_lib.PretrainedThermalStudent(
        n_classes=n_classes,
        arch=arch,
        n_physics=n_physics,
        max_frames=n_frames,
        pretrained=base_checkpoint is None,
        cosine_head=True,
        physics_noise=physics_noise,
        physics_feature_dropout=physics_feature_dropout,
    )
    if base_checkpoint is not None:
        _load_base_weights(model, base_checkpoint)
    model.set_physics_norm(torch.from_numpy(dataset.physics))
    model = model.to(dev)

    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    if not unfreeze_backbone:
        for p in bb_params:
            p.requires_grad_(False)
        param_groups = [{"params": head_params, "lr": lr}]
    else:
        param_groups = [
            {"params": bb_params, "lr": lr * backbone_lr_scale},
            {"params": head_params, "lr": lr},
        ]

    counts = np.bincount(dataset.labels, minlength=n_classes).astype(np.float64)
    cls_w = 1.0 / np.maximum(counts, 1.0)
    sample_w = torch.from_numpy(cls_w[dataset.labels]).double()
    sampler = WeightedRandomSampler(
        sample_w.tolist(), num_samples=len(dataset.labels), replacement=True
    )
    ds = TensorDataset(
        torch.from_numpy(dataset.tubes),
        torch.from_numpy(dataset.physics),
        torch.from_numpy(dataset.labels),
    )
    bs = min(batch_size, max(2, len(ds)))
    loader = DataLoader(ds, batch_size=bs, sampler=sampler, drop_last=False)

    opt = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(epochs, 1)
    )

    final_loss = 0.0
    for _ in range(epochs):
        model.train()
        ep_loss = 0.0
        n_b = 0
        for bx, bp, by in loader:
            bx = bx.to(dev)
            bp = bp.to(dev)
            by = by.to(dev)
            if torch.rand(1).item() < 0.5:
                bx = torch.flip(bx, dims=[-1])
            opt.zero_grad(set_to_none=True)
            logits = model(bx, bp)
            loss = F.cross_entropy(logits, by, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        final_loss = ep_loss / max(n_b, 1)

    model.eval()
    # Fit OOD statistics on training embeddings + raw physics.
    embs_l = []
    with torch.no_grad():
        for lo in range(0, len(dataset.tubes), 64):
            bx = torch.from_numpy(dataset.tubes[lo : lo + 64]).to(dev)
            bp = torch.from_numpy(dataset.physics[lo : lo + 64]).to(dev)
            _, emb = model.forward_features(bx, bp)
            embs_l.append(emb.cpu().numpy())
    embs = np.concatenate(embs_l, axis=0)

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    st_path = out / "model.safetensors"
    save_file(state_cpu, str(st_path))

    prior = (counts / np.maximum(counts.sum(), 1.0)).tolist()
    meta_out = {
        "arch": arch,
        "frames": n_frames,
        "n_physics": n_physics,
        "cosine_head": True,
        "labels": list(dataset.class_names),
        "pi_train": prior,
        "tau": 1.0,
        "n_train_tracks": int(len(dataset.labels)),
        "final_loss": round(final_loss, 4),
    }
    (out / "model.json").write_text(json.dumps(meta_out, indent=2) + "\n")

    if len(embs) >= 4:
        k_eff = min(10, len(embs) - 1)
        CosineKNNOOD.fit(embs, k=k_eff).save(out / "ood_knn.npz")
        PhysicsScaleOOD.fit(
            dataset.physics, dataset.labels, dataset.class_names
        ).save(out / "ood_physics.npz")

    if export_onnx:
        model_cpu = model.to("cpu").eval()
        dummy_x = torch.zeros(1, n_frames, 3, 48, 48, dtype=torch.float32)
        dummy_p = torch.zeros(1, n_physics, dtype=torch.float32)
        torch.onnx.export(
            model_cpu,
            (dummy_x, dummy_p),
            str(out / "model.onnx"),
            input_names=["crops", "physics"],
            output_names=["logits"],
            dynamic_axes={
                "crops": {0: "batch"},
                "physics": {0: "batch"},
                "logits": {0: "batch"},
            },
            opset_version=17,
        )

    elapsed = time.perf_counter() - t0
    return {
        "out_dir": str(out),
        "classes": list(dataset.class_names),
        "n_tracks": int(len(dataset.labels)),
        "final_loss": round(final_loss, 4),
        "elapsed_sec": round(elapsed, 1),
    }
