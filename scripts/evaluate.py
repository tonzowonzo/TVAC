"""Fuses V-JEPA and physics, tunes post-processing, scores test.

Clip pooling and visit smoothing see only the test tracks of the split being
scored, so `<checkpoint>_preds.parquet` has one row per (split, track); a
track in both splits can get two different calls. `--score-dev` and
`--score-heldout` also score the official test split's two
halves ("cacophony-dev" for choosing settings, "cacophony-heldout" for
reporting once they are fixed).

Each mean recall comes with a 95% interval from resampling camera units
(`tvac.evaluation.cameras`: sites, with location 0 cut into clip-id batches)
300 times; `scripts/compare.py` gives the paired interval between two runs.
The batches stand in for location 0's cameras and make the interval up to
15% too narrow, and a resample that misses a rare class averages over fewer
classes (docs/results.md, "Intervals on the Cacophony split").

Each split is also scored on what a camera user is told: the set of classes
other than false-positive and insect called per clip and, when every clip
has a start time, per visit, on the split's labelled tracks
(`tvac.evaluation.clips`; docs/results.md, "Clip and visit level"). Visits
chain every clip the split has calls for, labelled or not.

Usage:
  python scripts/evaluate.py --run runs/b --checkpoint ft2
  python scripts/evaluate.py --run runs/v2 --checkpoint ft3 --our-split
"""

import argparse
import dataclasses
import json
import pathlib

import numpy as np
import pandas as pd

from tvac.data import classes
from tvac.data import metadata
from tvac.data import splits
from tvac.evaluation import cameras
from tvac.evaluation import clips
from tvac.evaluation import metrics
from tvac.evaluation import protocol
from tvac.features import physics
from tvac.fusion import fuse


def main() -> None:
    """Prints and writes the scores and per-track predictions."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument(
        "--our-split",
        action="store_true",
        help="also score our site-disjoint split (only valid if the model "
        "never trained on our test sites)",
    )
    ap.add_argument(
        "--no-physics",
        action="store_true",
        help="V-JEPA alone (no physics model; fusion weight fixed at 1)",
    )
    ap.add_argument(
        "--physics-model",
        choices=["published", "tuned"],
        default="published",
        help="published: the LightGBM settings and 81 features of the "
        "published tables; tuned: smaller trees, more of them, on "
        "physics.SIDE_COLUMNS (no recording month or human-tag count)",
    )
    ap.add_argument(
        "--tune-on",
        choices=["validation", "dev"],
        default="validation",
        help="tune fusion and post-processing on the validation tracks or on "
        "the official test's dev half; with dev, the whole Cacophony and dev "
        "scores include the tuning tracks and the held-out half is the one "
        "to report",
    )
    ap.add_argument(
        "--score-dev",
        action="store_true",
        help="also score the official test's dev half (for choosing "
        "checkpoints, recipes and post-processing)",
    )
    ap.add_argument(
        "--score-heldout",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also score the official test's held-out half (default: on "
        "with --tune-on dev, off otherwise; pass --no-score-heldout for "
        "dev-only Stage 1 checks)",
    )
    ap.add_argument(
        "--no-trust",
        action="store_true",
        help="do not tune the confidence gate",
    )
    ap.add_argument(
        "--params-from",
        type=pathlib.Path,
        help="a validated run's <checkpoint>_scores.json whose fusion "
        "settings are reused instead of tuning; required for a run trained "
        "with --val none",
    )
    ap.add_argument(
        "--labels",
        choices=sorted(metadata.LABEL_SOURCES),
        help="label column to tune and score on: LILA's metadata labels or "
        "Cacophony's HDF5 tags (the published tables); default: the labels "
        "the model trained on. Unlabelled validation tracks are left out of "
        "tuning; unlabelled test tracks take part in pooling but are not "
        "scored",
    )
    ap.add_argument(
        "--min-val-tracks",
        type=int,
        default=20,
        help="classes with fewer validation tracks are not scored when "
        "tuning fusion on validation; tuning on dev scores the reported "
        "Cacophony classes",
    )
    ap.add_argument(
        "--no-demote",
        action="store_true",
        help="leave low-confidence wallaby and penguin calls alone (the "
        "published protocol)",
    )
    ap.add_argument(
        "--objective",
        choices=list(fuse.OBJECTIVES),
        default="recall",
        help="metric to tune fusion, pooling and prior correction for: "
        "mean recall (τ ≥ 0, default) or macro-F1 (τ ∈ [-1.5, 1.5], allowing "
        "negative τ to restore the prior on logit-adjusted models)",
    )
    args = ap.parse_args()
    if args.params_from and args.tune_on == "dev":
        ap.error("--params-from and --tune-on dev both set the settings")
    if args.score_heldout is None:
        args.score_heldout = args.tune_on == "dev"
    if args.no_physics and args.physics_model != "published":
        ap.error("--physics-model has no effect with --no-physics")

    tracks = pd.read_parquet(args.run / "tracks.parquet")
    feats = pd.read_parquet(args.run / "physics.parquet")
    meta = tracks[["clip", "track", "site"]].assign(t=feats["t"].to_numpy())
    demoted_names = () if args.no_demote else fuse.DEMOTED
    with np.load(args.run / f"{args.checkpoint}_val_probs.npz") as z:
        val = dict(z)
    with np.load(args.run / f"{args.checkpoint}_test_probs.npz") as z:
        test = dict(z)
    if (
        "physics_token" in val
        and bool(val["physics_token"])
        and not args.no_physics
    ):
        ap.error(
            "the model already uses the physics features; pass --no-physics"
        )
    token_columns = list(physics.recorded_token_columns(val)) or None
    trained_on = str(val["labels"]) if "labels" in val else "metadata"
    size = str(val["size"]) if "size" in val else "base"
    encoder_kind = str(val["backbone"]) if "backbone" in val else "vjepa2.1"
    pretrained = (
        str(val["backbone_checkpoint"]) if "backbone_checkpoint" in val else ""
    )
    pool_kind = str(val["pool"]) if "pool" in val else "grid"
    no_decay_1d = bool(val["no_decay_1d"]) if "no_decay_1d" in val else False
    multilayer = bool(val["multilayer"]) if "multilayer" in val else False
    kept = (
        [float(k) for k in val["keep_tokens_phases"]]
        if "keep_tokens_phases" in val
        else []
    )
    keep_tokens = kept if any(k < 1 for k in kept) else None
    crop_info = args.run / "crop_rows.json"
    crop_meta = json.loads(crop_info.read_text()) if crop_info.exists() else {}
    input_source = crop_meta.get("source", "hdf5")
    if "source" in val:
        input_source = str(val["source"])
    if trained_on not in metadata.LABEL_SOURCES:
        ap.error(
            f"unknown training labels {trained_on!r} in the validation file"
        )
    labels = args.labels or trained_on
    try:
        y = metadata.label_indices(tracks, labels)
        y_train = metadata.label_indices(tracks, trained_on)
    except KeyError as e:
        ap.error(e.args[0])
    pool = np.load(args.run / "tube_rows.npy")
    if "val_rows" not in val:
        ap.error("validation file predates val_rows; re-run train.py")
    val_rows = val["val_rows"]
    train_rows = np.setdiff1d(pool, val_rows)
    train_rows = train_rows[y_train[train_rows] >= 0]
    val_keep = y[val["rows"]] >= 0
    donor_params = donor_conv = None
    if args.params_from:
        try:
            donor = json.loads(args.params_from.read_text())
            donor_params = fuse.FusionParams(**donor["params"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            ap.error(f"cannot read settings from {args.params_from}: {e}")
        donor_conv = donor.get("conventions", {})
        theirs = (
            donor_conv.get("labels", "metadata"),
            donor_conv.get("trained_on", "metadata"),
        )
        if theirs != (labels, trained_on):
            ap.error(
                f"{args.params_from} was tuned with labels {theirs[0]} on a "
                f"model trained on {theirs[1]}; this run is {labels} / "
                f"{trained_on}"
            )
        if donor_conv.get("no_physics", False) != args.no_physics:
            ap.error(
                f"{args.params_from} was tuned with no_physics="
                f"{donor_conv.get('no_physics', False)}; pass the same setting"
            )
        donor_model = donor_conv.get("physics_model", "published")
        if not args.no_physics and donor_model != args.physics_model:
            ap.error(
                f"{args.params_from} was tuned with --physics-model "
                f"{donor_model}; pass the same setting"
            )
        if donor_conv.get("physics_columns") != token_columns:
            ap.error(
                f"{args.params_from} was tuned on a model with another "
                "physics token feature set"
            )
        if donor_conv.get("size", "base") != size:
            ap.error(
                f"{args.params_from} was tuned on encoder size "
                f"{donor_conv.get('size', 'base')}; this run is {size}"
            )
        if donor_conv.get("backbone", "vjepa2.1") != encoder_kind:
            ap.error(
                f"{args.params_from} was tuned on a "
                f"{donor_conv.get('backbone', 'vjepa2.1')} encoder; this run "
                f"is {encoder_kind}"
            )
        if donor_conv.get("backbone_checkpoint", "") != pretrained:
            ap.error(
                f"{args.params_from} was tuned on a model fine-tuned from "
                f"{donor_conv.get('backbone_checkpoint') or 'no snapshot'}; "
                f"this run's is from {pretrained or 'no snapshot'}"
            )
        if donor_conv.get("keep_tokens") != keep_tokens:
            ap.error(
                f"{args.params_from} was tuned on a model fine-tuned with "
                f"--keep-tokens {donor_conv.get('keep_tokens') or 1} per "
                f"phase; this run's phases kept {keep_tokens or 1}"
            )
        if donor_conv.get("input_source", "hdf5") != input_source:
            ap.error(
                f"{args.params_from} was tuned on inputs from "
                f"{donor_conv.get('input_source', 'hdf5')}; this run's are "
                f"from {input_source}"
            )
        if donor_conv.get("pool", "grid") != pool_kind:
            ap.error(
                f"{args.params_from} was tuned with --pool "
                f"{donor_conv.get('pool', 'grid')}; this run is {pool_kind}"
            )
        if donor_conv.get("no_decay_1d", False) != no_decay_1d:
            ap.error(
                f"{args.params_from} was tuned with no_decay_1d="
                f"{donor_conv.get('no_decay_1d', False)}; this run is "
                f"{no_decay_1d}"
            )
        if donor_conv.get("multilayer", False) != multilayer:
            ap.error(
                f"{args.params_from} was tuned with multilayer="
                f"{donor_conv.get('multilayer', False)}; this run is "
                f"{multilayer}"
            )
        if donor_conv.get("checkpoint", args.checkpoint) != args.checkpoint:
            ap.error(
                f"{args.params_from} is for checkpoint "
                f"{donor_conv['checkpoint']}; a final model runs the same "
                "phases as its validated run"
            )
        if args.no_trust and donor_params.trust <= 1:
            ap.error(
                f"{args.params_from} has the confidence gate on "
                f"(trust {donor_params.trust}); --no-trust cannot turn it off"
            )
        if args.no_demote and donor_params.demote > 0:
            ap.error(
                f"{args.params_from} demotes low-confidence calls (demote "
                f"{donor_params.demote}); --no-demote cannot turn it off"
            )
        donor_obj = donor_conv.get("objective", "recall")
        if donor_obj != args.objective:
            ap.error(
                f"{args.params_from} was tuned with --objective {donor_obj}; "
                "pass the same setting"
            )
        demoted_names = tuple(donor_conv.get("demoted", demoted_names))
    demoted = [classes.CLASSES.index(c) for c in demoted_names]
    if (
        not args.params_from
        and args.tune_on == "validation"
        and not len(val["rows"])
    ):
        ap.error(
            "no validation tracks (trained with --val none); pass "
            "--params-from a validated run's scores.json or --tune-on dev"
        )
    matched = np.load(args.run / "matched.npy")
    if args.our_split and crop_meta.get("crop_rows", "all") != "all":
        ap.error("this run has inference crops for official-test tracks only")
    halves = ["official-dev"] * args.score_dev + [
        "official-heldout"
    ] * args.score_heldout
    if halves or args.tune_on == "dev":
        official = splits.test_rows(tracks, "official")
        dev = splits.test_rows(tracks, "official-dev")
        if not 0.4 <= len(dev) / max(len(official), 1) <= 0.6:
            ap.error(
                f"the dev clip list holds {len(dev)} of {len(official)} "
                "official test tracks; it does not match this track table"
            )
    splits_to_score = ["official", *halves] + (
        ["ours"] if args.our_split else []
    )
    for name in splits_to_score:
        try:
            splits.check_scorable(tracks, pool, matched, test["rows"], name)
        except ValueError as e:
            ap.error(
                f"{e} (predict with --split both; --our-split only for v2)"
            )
    n_classes = len(classes.CLASSES)
    fp = classes.CLASSES.index("false-positive")

    if args.no_physics:
        phys_val = np.full((len(val["rows"]), n_classes), 1 / n_classes)
        phys_test = np.full((len(test["rows"]), n_classes), 1 / n_classes)
        w_grid = (1.0,)
    else:
        # LightGBM needs libomp, which --no-physics runs should not.
        from tvac.fusion import physics_model

        tuned = args.physics_model == "tuned"
        cols = physics.SIDE_COLUMNS if tuned else physics.PHYSICS_COLUMNS
        x = feats[list(cols)]
        model = physics_model.PhysicsModel(
            params=physics_model.TUNED_PARAMS if tuned else physics_model.PARAMS
        ).fit(x.iloc[train_rows], y_train[train_rows])
        phys_val = (
            model.predict_proba(x.iloc[val["rows"]], n_classes)
            if len(val["rows"])
            else np.empty((0, n_classes))
        )
        phys_test = model.predict_proba(x.iloc[test["rows"]], n_classes)
        w_grid = fuse.W_GRID
    prior = fuse.log_prior(y_train[train_rows], n_classes)
    if donor_params is not None:
        params = donor_params
    else:
        if args.tune_on == "dev":
            dev_rows = splits.test_rows(tracks, "official-dev")
            keep = np.isin(test["rows"], dev_rows) & (y[test["rows"]] >= 0)
            tune_rows, p_tune, h_tune = (
                test["rows"][keep],
                test["P"][keep],
                phys_test[keep],
            )
        else:
            tune_rows = val["rows"][val_keep]
            p_tune, h_tune = val["P"][val_keep], phys_val[val_keep]
        params = fuse.tune(
            y[tune_rows],
            p_tune,
            h_tune,
            meta.iloc[tune_rows].reset_index(drop=True),
            prior,
            fp,
            min_tracks=args.min_val_tracks,
            w_grid=w_grid,
            trust_grid=(2.0,) if args.no_trust else fuse.TRUST_GRID,
            demoted=demoted,
            objective=args.objective,
            **(
                dict(
                    classes=list(protocol.CACOPHONY),
                    insect_class=protocol.INSECT,
                )
                if args.tune_on == "dev"
                else {}
            ),
        )
    tuned_on = (
        donor_conv.get("tuned_on", "validation")
        if donor_conv is not None
        else args.tune_on
    )
    source = (
        f"from {args.params_from}"
        if args.params_from
        else f"tuned on {'the dev half' if tuned_on == 'dev' else 'validation'}"
    )
    print(f"{source}: {params}")
    if tuned_on == "dev":
        inside = [
            s.replace("official", "cacophony")
            for s in splits_to_score
            if s != "official-heldout"
        ]
        print(
            f"tuned on the dev half: {', '.join(inside)} include the tuning "
            "tracks; report cacophony-heldout"
        )

    rows = test["rows"]
    official_test = splits.test_rows(tracks, "official")
    try:
        unit = cameras.site_units(meta["site"].to_numpy())
        unit[official_test] = cameras.official_test_units(
            meta["site"].to_numpy()[official_test],
            meta["clip"].to_numpy()[official_test],
        )
    except ValueError as e:
        ap.error(f"cannot assign camera units: {e}")
    scores, intervals, precision, f1 = {}, {}, {}, {}
    reported: dict[str, dict] = {"clips": {}, "visits": {}}
    out = []
    for split in splits_to_score:
        name = split.replace("official", "cacophony")
        in_split = np.isin(rows, splits.test_rows(tracks, split))
        r = rows[in_split]
        pred = fuse.predict(
            params,
            test["P"][in_split],
            phys_test[in_split],
            meta.iloc[r].reset_index(drop=True),
            prior,
            fp,
            demoted,
        )
        out.append(
            pd.DataFrame(
                {
                    "split": name,
                    "row": r,
                    "label": y[r],
                    "pred": pred,
                    "site": meta["site"].to_numpy()[r],
                    "clip": meta["clip"].to_numpy()[r],
                    "t": meta["t"].to_numpy()[r],
                    "unit": unit[r],
                    "tuned_on": tuned_on,
                }
            )
        )
        yt, pt, cls, m = protocol.scored_calls(y[r], pred, name)
        scores[name] = 100 * metrics.mean_recall(yt, pt, classes=cls)
        # One camera unit, or none, gives no spread to resample.
        intervals[name] = [float("nan")] * 2
        if len(np.unique(unit[r][m])) > 1:
            intervals[name] = [
                100 * v
                for v in metrics.interval(
                    lambda i, yt=yt, pt=pt, cls=cls: metrics.mean_recall(
                        yt[i], pt[i], classes=cls
                    ),
                    metrics.site_bootstrap(unit[r][m]),
                )
            ]
        # Insect tracks are left out of Cacophony's 16-class table.
        ys, ps = protocol.without_insect_tracks(yt, pt, name)
        p_macro, _, f1_macro = metrics.macro_scores(ys, ps, classes=cls)
        precision[name], f1[name] = 100 * p_macro, 100 * f1_macro
        per_class = {
            classes.CLASSES[c]: (
                100 * float((pt[yt == c] == c).mean()),
                100 * float((ys[ps == c] == c).mean())
                if (ps == c).any()
                else 0,
            )
            for c in cls
            if (yt == c).any()
        }
        lo, hi = intervals[name]
        print(
            f"{name}: mean recall {scores[name]:.1f} [{lo:.1f}, {hi:.1f}], "
            f"macro precision {precision[name]:.1f}, macro F1 "
            f"{f1[name]:.1f} over {m.sum()} tracks at "
            f"{len(np.unique(unit[r][m]))} camera units"
        )
        print(
            "  recall    "
            + "  ".join(f"{k}={v[0]:.0f}" for k, v in per_class.items())
        )
        print(
            "  precision "
            + "  ".join(f"{k}={v[1]:.0f}" for k, v in per_class.items())
        )
        clip, start = (meta[c].to_numpy()[r] for c in ("clip", "t"))
        groups = {"clips": clip[m]}
        untimed = int((~np.isfinite(start.astype(float))).sum())
        if not untimed:
            groups["visits"] = clips.visit_ids(unit[r], clip, start)[m]
        elif untimed < len(r):
            print(f"  no visit scores: {untimed} tracks have no clip time")
        for level, ids in groups.items():
            s = clips.set_scores(ids, yt, pt, n_classes, [fp, protocol.INSECT])
            reported[level][name] = s
            print(
                f"  {level} ({s['groups']}; {s['empty']} empty): recall "
                f"{s['recall']:.1f}, precision {s['precision']:.1f}, F1 "
                f"{s['f1']:.1f}; empty reported empty "
                f"{s['empty_reported_empty']:.1f}%, class set right "
                f"{s['exactly_right']:.1f}%"
            )
    if "cacophony" in scores:
        print(
            f"Cacophony published {metrics.cacophony_mean():.1f}, "
            f"best case {metrics.cacophony_mean(best_case=True):.1f}"
        )
    pd.concat(out, ignore_index=True).to_parquet(
        args.run / f"{args.checkpoint}_preds.parquet"
    )
    (args.run / f"{args.checkpoint}_scores.json").write_text(
        json.dumps(
            dict(
                params=dataclasses.asdict(params),
                scores=scores,
                intervals=intervals,
                clip_scores=reported["clips"],
                visit_scores=reported["visits"],
                macro_precision=precision,
                macro_f1=f1,
                conventions=dict(
                    cacophony_insect_as_false_positive=True,
                    labels=labels,
                    trained_on=trained_on,
                    inputs=str(val["inputs"]) if "inputs" in val else "grey",
                    loss=str(val["loss"]) if "loss" in val else "weighted",
                    no_physics=args.no_physics,
                    physics_model=None
                    if args.no_physics
                    else args.physics_model,
                    checkpoint=args.checkpoint,
                    size=size,
                    backbone=encoder_kind,
                    backbone_checkpoint=pretrained,
                    keep_tokens=keep_tokens,
                    pool=pool_kind,
                    no_decay_1d=no_decay_1d,
                    multilayer=multilayer,
                    input_source=input_source,
                    physics_columns=token_columns,
                    trust_gate_tuned=donor_conv.get("trust_gate_tuned", False)
                    if donor_conv is not None
                    else not args.no_trust,
                    demoted=list(demoted_names),
                    params_from=str(args.params_from)
                    if args.params_from
                    else None,
                    tuned_on=tuned_on,
                    objective=(
                        donor_conv.get("objective", "recall")
                        if donor_conv is not None
                        else args.objective
                    ),
                ),
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
