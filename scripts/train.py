"""Runs one training phase (one epoch) and scores it on validation.

Phases: `lp1` trains the head on frozen tokens (flat learning rate); `ft1`
starts from lp1's head and also fine-tunes the top encoder blocks; `ftN`
resumes ft(N-1) mid-way through the cosine schedule. Continue to the next
ft phase only while the validation score still rises by at least 0.005.

Runs are seeded but not bit-reproducible: augmentation draws per data
loader worker and GPU kernels are non-deterministic.

`--val none` trains on the whole pool and reports no score. Either run
exactly the phases a validated run kept and score with `evaluate.py
--params-from` that run's settings, or choose the phase on the official
test's dev half (`evaluate.py --tune-on dev --score-dev`).

Usage:
  python scripts/train.py --run runs/b --val frozen-b --phase lp1
  python scripts/train.py --run runs/b --val frozen-b --phase ft1
  python scripts/train.py --run runs/b_v2 --val frozen-b-clips --phase lp1
  python scripts/train.py --run runs/b_full --val none --phase lp1
"""

import argparse
import json
import pathlib
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch

from tvac import device as device_lib
from tvac.data import classes
from tvac.data import metadata
from tvac.data import splits
from tvac.evaluation import metrics
from tvac.features import physics
from tvac.models import augment
from tvac.models import backbone
from tvac.models import head as head_lib
from tvac.models import infer
from tvac.models import levjepa
from tvac.models import train
from tvac.models import vjepa

# Classes with fewer validation tracks are left out of the per-phase score
# (the published runs' value).
MIN_VAL_TRACKS = 30
# Settings earlier code could change, with the only value this code trains with.
FIXED_SETTINGS = (
    ("physics_dropout", head_lib.PHYSICS_DROPOUT),
    ("physics_group_dropout", 0.0),
    ("balance_era", False),
    ("augment", "base"),
)

# Settings every phase of a run shares, with the value for records without them.
RECORDED_SETTINGS = (
    ("labels", "metadata"),
    ("inputs", "grey"),
    ("loss", "weighted"),
    ("trainable_blocks", train.TrainConfig.trainable_blocks),
    ("layer_decay", train.TrainConfig.layer_decay),
    ("train_stem", False),
    ("planned_epochs", train.TrainConfig.planned_epochs),
    ("physics_token", False),
    ("size", "base"),
    ("backbone", "vjepa2.1"),
    ("backbone_checkpoint", ""),
    ("source", "hdf5"),
    ("tracks_per_step", 32),
    ("weighted_batch", 16),
    ("pool", "grid"),
    ("no_decay_1d", False),
    ("multilayer", False),
)
# How a recorded setting is named when a phase is refused over it.
FLAG_NAMES = {
    "source": "prepare.py --source",
    "tracks_per_step": "--batch-size times --accumulate",
    "weighted_batch": "--batch-size (the weighted loss is averaged per "
    "forward pass)",
}


def changed_flags(
    record: np.lib.npyio.NpzFile, args: argparse.Namespace, previous: str
) -> list[str]:
    """Flags of `args` that differ from `record`, phase `previous`'s."""
    flags = []
    for key, default in RECORDED_SETTINGS:
        if key == "planned_epochs" and previous == "lp1":
            continue  # the linear probe has no schedule
        used = record[key].item() if key in record else default
        if str(used) != str(getattr(args, key)):
            flags.append(FLAG_NAMES.get(key, "--" + key.replace("_", "-")))
    return flags


def changed_fixed_settings(record: np.lib.npyio.NpzFile) -> list[str]:
    """The `FIXED_SETTINGS` a `*_val_probs.npz` records with another value."""
    return [
        f"{key}={record[key].item()}"
        for key, value in FIXED_SETTINGS
        if key in record and str(record[key].item()) != str(value)
    ]


def run_lineage(
    args: argparse.Namespace, inputs: list[pathlib.Path]
) -> dict[str, Any]:
    """What a mid-phase checkpoint must have been written under to resume.

    The recorded settings, seed and validation split fix the model and the
    sampler draw; `inputs` (the previous phase's checkpoint, or lp1's tubes
    and tracks) are identified by size and modification time.
    """
    return {
        "settings": {k: str(getattr(args, k)) for k, _ in RECORDED_SETTINGS},
        "seed": args.seed,
        "val": args.val,
        "keep_tokens": args.keep_tokens,
        "inputs": [
            [p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in inputs
        ],
    }


def lineage_differences(
    saved: dict[str, Any], lineage: dict[str, Any]
) -> list[str]:
    """What two `run_lineage`s differ in: settings, then other entries.

    A setting a lineage lacks (it predates the setting) counts as the
    setting's `RECORDED_SETTINGS` default, and a missing `keep_tokens` as 1.
    """
    defaults = {k: str(d) for k, d in RECORDED_SETTINGS}
    old = {**defaults, **saved.get("settings", {})}
    new = {**defaults, **lineage.get("settings", {})}
    names = {"inputs": "predecessor", "val": "validation split"}
    differs = [
        k for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)
    ]
    kept = saved.get("keep_tokens", 1.0)
    if kept != lineage.get("keep_tokens", 1.0):
        differs.append(f"--keep-tokens ({kept:g} there)")
    return differs + [
        names.get(k, k)
        for k in ("seed", "val", "inputs")
        if saved.get(k) != lineage.get(k)
    ]


def kept_by_phase(record: Any | None, epoch: int, keep: float) -> list[float]:
    """Token fractions of fine-tuning phases 1 to `epoch`.

    Args:
        record: The previous phase's `*_val_probs.npz`, if any.
        epoch: This phase's fine-tuning epoch.
        keep: This phase's `--keep-tokens`.

    Returns:
        The fractions the record lists for the earlier phases, 1 for any it
        does not list (it predates the setting), then `keep`.
    """
    earlier = (
        [float(k) for k in record["keep_tokens_phases"]]
        if record is not None and "keep_tokens_phases" in record
        else []
    )[: epoch - 1]
    return [1.0] * (epoch - 1 - len(earlier)) + earlier + [keep]


def resume_phase(
    partial: pathlib.Path,
    encoder: torch.nn.Module,
    head: torch.nn.Module,
    state: train.TrainState,
    steps: int,
    lineage: dict[str, Any],
) -> int:
    """Loads the phase's mid-phase checkpoint, if `--save-every` left one.

    Args:
        partial: `<phase>.partial.pt`.
        encoder: Encoder as built for the phase, previous phase loaded.
        head: Head, likewise.
        state: Optimiser state for the phase; its step counts the phases
            before this one.
        steps: Steps the phase runs in all.
        lineage: `run_lineage` of this run; the checkpoint's must match.

    Returns:
        Steps of this phase already done; 0 without a checkpoint.

    Raises:
        ValueError: If the checkpoint comes from another run of the phase
            (other settings, seed, split or predecessor) or holds more
            steps than the phase has.
    """
    if not partial.exists():
        return 0
    saved = train.saved_extra(str(partial)).get("lineage") or {}
    differs = lineage_differences(saved, lineage)
    if differs:
        raise ValueError(
            f"{partial} was written by another run (other "
            f"{', '.join(differs)}); delete it to start the phase afresh"
        )
    start = state.step
    train.load(str(partial), encoder, head, state)
    done = state.step - start
    if not 0 < done <= steps:
        raise ValueError(
            f"{partial} holds {done} steps of a phase of {steps}; delete it "
            "to start the phase afresh"
        )
    return done


def main() -> None:
    """Trains one phase."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--phase", required=True, help="lp1, ft1, ft2, ...")
    ap.add_argument(
        "--val",
        choices=[
            "frozen-v2",
            "frozen-b",
            "frozen-v2-clips",
            "frozen-b-clips",
            "balanced",
            "none",
        ],
        required=True,
        help="validation set; 'none' trains on the whole pool and reports "
        "no score",
    )
    ap.add_argument(
        "--labels",
        choices=sorted(metadata.LABEL_SOURCES),
        default="metadata",
        help="label column: LILA's metadata labels or Cacophony's HDF5 tags; "
        "pool tracks without a label are not trained or validated on. Every "
        "phase of a run must use the same labels; --val balanced stratifies "
        "on the metadata labels either way",
    )
    ap.add_argument(
        "--inputs",
        choices=sorted(augment.GEOMETRIES),
        default="grey",
        help="grey: the published single-channel ΔT tubes; v3: three-channel "
        "scale-adaptive tubes from prepare.py --inputs v3",
    )
    ap.add_argument(
        "--loss",
        choices=["weighted", "logit-adjusted"],
        default="weighted",
        help="weighted: the published class-weighted loss; logit-adjusted: "
        "logit adjustment by the sampled class prior, uniform smoothing",
    )
    ap.add_argument(
        "--trainable-blocks",
        type=int,
        default=train.TrainConfig.trainable_blocks,
        help="encoder blocks fine-tuned, from the top (all: 12 for ViT-B, 24 "
        "for ViT-L)",
    )
    ap.add_argument(
        "--layer-decay",
        type=float,
        default=train.TrainConfig.layer_decay,
        help="learning-rate factor per block going down the encoder",
    )
    ap.add_argument(
        "--planned-epochs",
        type=int,
        default=train.TrainConfig.planned_epochs,
        help="fine-tuning epochs the cosine schedule spans (fixed from ft1 on; "
        "lp1 has no schedule)",
    )
    ap.add_argument(
        "--train-stem",
        action="store_true",
        help="also fine-tune the patch embedding (for new input channels)",
    )
    ap.add_argument(
        "--physics-token",
        action="store_true",
        help="feed the track's physics features (physics.TOKEN_COLUMNS of "
        "physics.parquet) to the head as one more token",
    )
    ap.add_argument(
        "--pool",
        choices=vjepa.POOLING,
        default="grid",
        help="grid: uniform 2×2 spatial pooling (784 tokens); foveated: "
        "centre 6×6 patches unpooled, outer border pooled 2×2 (1,216 tokens)",
    )
    ap.add_argument(
        "--no-decay-1d",
        action="store_true",
        help="exclude 1D parameters (biases, norms) and learned head tokens "
        "from weight decay",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--size",
        choices=sorted(vjepa.CHECKPOINTS),
        default="base",
        help="V-JEPA 2.1 encoder: base (ViT-B) or large (ViT-L)",
    )
    ap.add_argument(
        "--backbone",
        choices=backbone.BACKBONES,
        default="vjepa2.1",
        help="vjepa2.1: Meta's checkpoint (--size); levjepa: an encoder from "
        "pretrain_levjepa.py (--backbone-checkpoint, which sets the size)",
    )
    ap.add_argument(
        "--backbone-checkpoint",
        type=pathlib.Path,
        help="snapshot from pretrain_vjepa.py (with --backbone vjepa2.1) or "
        "pretrain_levjepa.py (with --backbone levjepa)",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=train.TrainConfig.batch_size,
        help="tracks per forward pass; lower it where memory is short and "
        "raise --accumulate to match. With --loss weighted the class "
        "weights are averaged per forward pass, so another batch size is "
        "another recipe and every phase must keep it",
    )
    ap.add_argument(
        "--accumulate",
        type=int,
        default=train.TrainConfig.accumulate,
        help="forward passes per optimiser step. Learning rates are not "
        "rescaled, and every phase of a run must keep the same --batch-size "
        "times --accumulate (32 in the published runs)",
    )
    ap.add_argument(
        "--keep-tokens",
        type=float,
        default=train.TrainConfig.keep_tokens,
        help="fine-tuning phases, V-JEPA 2.1 only: fraction of each track's "
        "pooled cells the encoder sees in a training step, drawn at random "
        "per track and step (1: all, as published). Fewer is faster; "
        "validation and predict.py always use all. Phases of a run may "
        "differ in it",
    )
    ap.add_argument("--max-steps", type=int, help="cap steps (smoke)")
    ap.add_argument(
        "--save-every",
        type=int,
        default=500,
        help="save a resumable <phase>.partial.pt every N steps (0: never); "
        "re-running the phase continues from it",
    )
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument(
        "--device",
        default=device_lib.default(),
        help="torch device (default: cuda, else mps, else cpu)",
    )
    ap.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile the encoder and head for faster GPU steps",
    )
    ap.add_argument(
        "--multilayer",
        action="store_true",
        help="V-JEPA 2.1 only: mix 3 mid-to-late encoder blocks (6, 9, 12 for "
        "ViT-B) with learned softmax weights in TokenHead",
    )
    args = ap.parse_args()
    if args.save_every < 0:
        ap.error("--save-every must be 0 or more")
    if args.batch_size < 1 or args.accumulate < 1:
        ap.error("--batch-size and --accumulate must be 1 or more")
    if not 0 < args.keep_tokens <= 1:
        ap.error("--keep-tokens must be above 0 and at most 1")
    if args.keep_tokens < 1 and args.phase == "lp1":
        ap.error(
            "--keep-tokens is for fine-tuning phases; lp1 does not train the "
            "encoder"
        )
    if args.keep_tokens < 1 and args.backbone != "vjepa2.1":
        ap.error("--keep-tokens is for --backbone vjepa2.1")
    if args.multilayer and args.backbone != "vjepa2.1":
        ap.error("--multilayer is for --backbone vjepa2.1")
    args.tracks_per_step = args.batch_size * args.accumulate
    args.weighted_batch = (
        args.batch_size
        if args.loss == "weighted"
        else dict(RECORDED_SETTINGS)["weighted_batch"]
    )
    if args.tracks_per_step != dict(RECORDED_SETTINGS)["tracks_per_step"]:
        print(
            f"note: {args.tracks_per_step} tracks per optimiser step, not "
            "the published 32; learning rates are not rescaled",
            file=sys.stderr,
        )
    if args.backbone == "levjepa":
        if args.backbone_checkpoint is None:
            ap.error("--backbone levjepa needs --backbone-checkpoint")
        if args.size != "base":
            ap.error("a LeVJEPA encoder's size comes from its checkpoint")
        if args.inputs != "v3":
            ap.error(
                "LeVJEPA encoders are pretrained on v3 tubes; pass --inputs v3"
            )
        try:
            args.size = levjepa.saved_size(args.backbone_checkpoint)
        except (OSError, KeyError, RuntimeError, pickle.UnpicklingError) as e:
            ap.error(
                f"{args.backbone_checkpoint} is not a pretrain_levjepa.py "
                f"snapshot: {e!r}"
            )
        args.backbone_checkpoint = str(args.backbone_checkpoint.resolve())
    elif args.backbone_checkpoint is not None:
        if not args.backbone_checkpoint.is_file():
            ap.error(
                f"backbone checkpoint not found: {args.backbone_checkpoint}"
            )
        args.backbone_checkpoint = str(args.backbone_checkpoint.resolve())
    else:
        args.backbone_checkpoint = ""
    crop_info = args.run / "crop_rows.json"
    args.source = (
        json.loads(crop_info.read_text()).get("source", "hdf5")
        if crop_info.exists()
        else "hdf5"
    )

    cfg = train.TrainConfig(
        loss=args.loss,
        trainable_blocks=args.trainable_blocks,
        layer_decay=args.layer_decay,
        train_stem=args.train_stem,
        planned_epochs=args.planned_epochs,
        batch_size=args.batch_size,
        accumulate=args.accumulate,
        pool=args.pool,
        decay_1d=not args.no_decay_1d,
        keep_tokens=args.keep_tokens,
        keep_seed=train.phase_seed(args.seed, args.phase),
        multilayer=args.multilayer,
    )
    geometry = augment.GEOMETRIES[args.inputs]
    try:
        fine_tune, epoch = train.parse_phase(args.phase, cfg)
    except ValueError as e:
        ap.error(str(e))
    torch.manual_seed(args.seed)
    device = args.device
    tracks = pd.read_parquet(args.run / "tracks.parquet")
    rows = np.load(args.run / "tube_rows.npy")
    lengths = np.load(args.run / "tube_len.npy")
    tubes = np.load(args.run / "tubes.npy", mmap_mode="r")
    if tubes.ndim != (5 if args.inputs == "v3" else 4):
        ap.error(f"tubes.npy has shape {tubes.shape}, not {args.inputs} tubes")
    run_classes = classes.for_run(args.run)
    try:
        labels = metadata.label_indices(
            tracks, args.labels, class_set=run_classes
        )[rows]
    except KeyError as e:
        ap.error(e.args[0])
    sites = tracks["site"].to_numpy()[rows]
    is_val = splits.val_mask(tracks, rows, args.val)
    previous = "lp1" if args.phase == "ft1" else f"ft{epoch - 1}"
    kept: list[float] = []
    if fine_tune:
        previous_val = args.run / f"{previous}_val_probs.npz"
        if not previous_val.exists():
            ap.error(f"{previous_val} not found; re-run {previous}")
        with np.load(previous_val) as z:
            if "val_rows" not in z:
                ap.error(f"{previous_val} predates val_rows; re-run {previous}")
            if not np.array_equal(z["val_rows"], rows[is_val]):
                ap.error(f"--val differs from the one {previous} used")
            flags = changed_flags(z, args, previous)
            if flags:
                ap.error(f"{flags[0]} differs from the one {previous} used")
            if args.physics_token and (
                physics.recorded_token_columns(z)
                != physics.token_columns_for_frame(
                    pd.read_parquet(args.run / "physics.parquet").columns
                )
            ):
                ap.error(
                    f"{previous} used another physics token feature set; "
                    "re-run from lp1"
                )
            changed = changed_fixed_settings(z)
            if changed:
                ap.error(
                    f"{previous} used {', '.join(changed)}, which this code "
                    "no longer trains with; re-run from lp1"
                )
            kept = kept_by_phase(z, epoch, args.keep_tokens)
        if len(kept) > 1 and kept[-2] != kept[-1]:
            print(
                f"note: {previous} kept {kept[-2]:g} of each track's tokens; "
                f"this phase keeps {kept[-1]:g}",
                file=sys.stderr,
            )
    labelled = labels >= 0
    if not labelled.all():
        print(
            f"{int((~labelled).sum())} pool tracks have no {args.labels} label"
        )
    tr = np.where(~is_val & (lengths > 0) & labelled)[0]
    va = np.where(is_val & (lengths > 0) & labelled)[0]
    if args.backbone == "levjepa":
        encoder = levjepa.build_encoder(args.size, checkpointing=fine_tune)
        levjepa.load_pretrained(encoder, args.backbone_checkpoint)
    else:
        encoder = vjepa.build_encoder(args.size, trainable=fine_tune)
        ckpt = args.backbone_checkpoint or vjepa.checkpoint_path(args.size)
        vjepa.load_pretrained(encoder, ckpt)
    n_tokens = vjepa.n_cells(augment.N_FRAMES, cfg.res, cfg.pool)
    phys = None
    phys_cols: tuple[str, ...] = ()
    if args.physics_token:
        feats = pd.read_parquet(args.run / "physics.parquet")
        phys_cols = physics.token_columns_for_frame(feats.columns)
        missing = [c for c in phys_cols if c not in feats]
        if missing or feats[list(phys_cols)].isna().all().all():
            ap.error("physics.parquet has no physics features")
        phys = feats[list(phys_cols)].to_numpy(np.float32)[rows]
    head = head_lib.TokenHead(
        len(run_classes),
        n_tokens,
        encoder.embed_dim,
        n_physics=0 if phys is None else phys.shape[1],
        n_layers=vjepa.MULTILAYER_COUNT if args.multilayer else 1,
    )
    if phys is not None:
        head.set_physics_norm(torch.from_numpy(phys[tr]))
    encoder, head = encoder.to(device), head.to(device)
    if args.phase == "ft1":
        train.load_for_inference(str(args.run / "lp1.pt"), encoder, head)
    state = train.make_state(encoder, head, cfg, fine_tune)
    if fine_tune and epoch >= 2:
        train.load(str(args.run / f"ft{epoch - 1}.pt"), encoder, head, state)
    steps_epoch = len(tr) // cfg.batch_size // cfg.accumulate
    steps = min(steps_epoch, args.max_steps or steps_epoch)
    partial = args.run / f"{args.phase}.partial.pt"
    lineage = run_lineage(
        args,
        [args.run / f"{previous}.pt"]
        if fine_tune
        else [args.run / "tubes.npy", args.run / "tracks.parquet"]
        + (
            [pathlib.Path(args.backbone_checkpoint)]
            if args.backbone_checkpoint
            else []
        ),
    )
    try:
        done = resume_phase(partial, encoder, head, state, steps, lineage)
    except ValueError as e:
        ap.error(str(e))
    first = state.step - done

    ds = train.TubeDataset(tubes, lengths, labels, tr, True, geometry, phys)
    weights = train.sampling_weights(labels[tr], sites[tr])
    sampler = torch.utils.data.WeightedRandomSampler(
        weights,
        len(tr),
        replacement=True,
        generator=torch.Generator().manual_seed(
            train.phase_seed(args.seed, args.phase)
        ),
    )
    if done:
        sampler = train.SkippedSampler(
            sampler, done * cfg.batch_size * cfg.accumulate
        )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=device.startswith("cuda"),
        drop_last=True,
    )
    total = (
        None
        if args.phase.startswith("lp")
        else steps_epoch * cfg.planned_epochs
    )
    loss_fn = train.make_loss(cfg, labels[tr], len(run_classes), weights).to(
        device
    )
    run_encoder = torch.compile(encoder) if args.compile else encoder
    run_head = torch.compile(head) if args.compile else head
    with open(args.run / f"{args.phase}.log", "a") as log:
        if done:
            print(
                f"[{args.phase}] resumed at step {state.step}",
                file=log,
                flush=True,
            )

        def report(step: int, loss: float) -> None:
            if step % 50 == 0 or args.max_steps:
                print(
                    f"[{args.phase}] step {step} loss {loss:.3f}",
                    file=log,
                    flush=True,
                )
            at = step - first
            if args.save_every and at < steps and at % args.save_every == 0:
                train.save(
                    str(partial), encoder, head, state, {"lineage": lineage}
                )

        train.train_steps(
            run_encoder,
            run_head,
            loader,
            state,
            cfg,
            loss_fn,
            n_steps=steps - done,
            total_steps=total,
            on_step=report,
        )
        train.save(str(args.run / f"{args.phase}.pt"), encoder, head, state)

        parts = []
        with state.ema.swapped():
            for chunk in np.array_split(va, max(1, len(va) // 2048)):
                if not len(chunk):
                    continue
                views = np.stack(
                    [
                        augment.eval_view(
                            tubes[i], int(lengths[i]), geometry
                        ).numpy()
                        for i in chunk
                    ]
                )
                parts.append(
                    infer.predict_proba(
                        run_encoder,
                        run_head,
                        views,
                        res=cfg.res,
                        physics=None if phys is None else phys[chunk],
                        pool=cfg.pool,
                        multilayer=cfg.multilayer,
                    )
                )
        p = (
            np.concatenate(parts)
            if parts
            else np.zeros((0, len(run_classes)), np.float32)
        )
        y = labels[va]
        score = (
            metrics.mean_recall(y, p.argmax(1), min_n=MIN_VAL_TRACKS)
            if len(va)
            else None
        )
        np.savez(
            args.run / f"{args.phase}_val_probs.npz",
            P=p,
            rows=rows[va],
            val_rows=rows[is_val],
            labels=args.labels,
            inputs=args.inputs,
            loss=args.loss,
            trainable_blocks=args.trainable_blocks,
            layer_decay=args.layer_decay,
            train_stem=args.train_stem,
            planned_epochs=args.planned_epochs,
            physics_token=args.physics_token,
            physics_columns=np.array(phys_cols, dtype=str),
            physics_dropout=head.physics_dropout,
            size=args.size,
            backbone=args.backbone,
            backbone_checkpoint=args.backbone_checkpoint,
            source=args.source,
            tracks_per_step=args.tracks_per_step,
            weighted_batch=args.weighted_batch,
            pool=args.pool,
            no_decay_1d=args.no_decay_1d,
            multilayer=args.multilayer,
            keep_tokens_phases=np.array(kept, dtype=float),
        )
        partial.unlink(missing_ok=True)
        result = {
            "phase": args.phase,
            "steps": steps,
            "val": args.val,
            "labels": args.labels,
            "inputs": args.inputs,
            "loss": args.loss,
            "keep_tokens": args.keep_tokens,
            "val_mean_recall": score,
        }
        print(json.dumps(result), file=log, flush=True)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
