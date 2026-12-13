"""Score and compare v8 19-class runs against each other and Cacophony prod.

Evaluates one or more `*_test_probs.npz` files (teacher `v8_L` and distilled
`convnext-nano` / `convnext-atto` students) on:
  1. Cacophony's 18-class `cacophony_test` split (`test-tracks.json`), with
     per-class and macro deltas against Cacophony's best production model.
  2. 16-class LILA-compatible scoring (`chicken`/`weka` -> `bird`,
     `insect` -> `false-positive`) for apples-to-apples comparison with `v7_s0`.
  3. Paired camera-unit bootstrap 95% CIs between every pair of supplied runs.

Outputs `<out>/v8_summary.md`, `<out>/v8_scores.json`, and 18-class
row-normalized confusion matrix PNGs (`<out>/<name>_cm18.png`).

Usage:
  uv run python scripts/evaluate_v8.py
    --tracks runs/v8_L/tracks.parquet
    --run v8_L=runs/v8_L/ft2_test_probs.npz
    --run nano=runs/v8_student_convnext_nano/student_test_probs.npz
    --run atto=runs/v8_student_convnext_atto/student_test_probs.npz
    --out runs/v8_eval
"""

import argparse
import json
import pathlib
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score

from tvac.data import classes
from tvac.fusion import cross_track
from tvac.fusion import pooling

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reconstructed from The Cacophony Project's production 18-class confusion
# matrix (39,117 test tracks; cells rounded to integer %, so Macro P/F1 are
# slight upper bounds). Keys match `classes.CACOPHONY_V8_CLASSES`.
CACOPHONY_PROD_18_RECALL: dict[str, float] = {
    "bird": 89.8,
    "cat": 68.0,
    "chicken": 83.8,
    "deer": 54.0,
    "dog": 59.6,
    "false-positive": 96.0,
    "hedgehog": 79.8,
    "human": 90.8,
    "kiwi": 86.0,
    "leporidae": 84.7,
    "mustelid": 66.3,
    "penguin": 98.0,
    "possum": 81.8,
    "rodent": 89.9,
    "sheep": 43.6,
    "vehicle": 92.9,
    "wallaby": 75.0,
    "weka": 22.2,
}
CACOPHONY_PROD_18_F1: dict[str, float] = {
    "bird": 88.4,
    "cat": 75.0,
    "chicken": 83.2,
    "deer": 70.1,
    "dog": 70.1,
    "false-positive": 97.8,
    "hedgehog": 62.0,
    "human": 89.1,
    "kiwi": 86.9,
    "leporidae": 85.1,
    "mustelid": 77.3,
    "penguin": 23.0,
    "possum": 81.7,
    "rodent": 88.6,
    "sheep": 50.6,
    "vehicle": 75.4,
    "wallaby": 47.3,
    "weka": 36.4,
}
CACOPHONY_PROD_SUMMARY = {
    "macro_p_18": 76.8,
    "macro_r_18": 75.7,
    "macro_f1_18": 71.5,
    "acc_18": 88.0,
    "macro_f1_16": 73.1,
}


def training_prior_19(tracks: pd.DataFrame) -> np.ndarray:
    """Natural 19-class training prior from non-test labelled tracks."""
    is_test = tracks["official"].to_numpy() == "test"
    if "cacophony_test" in tracks.columns:
        is_test = is_test | tracks["cacophony_test"].fillna(False).to_numpy(
            dtype=bool
        )
    lbls = tracks.loc[~is_test, "label_hdf5"].dropna().astype(str)
    counts = np.array(
        [(lbls == c).sum() for c in classes.V8_CLASSES], dtype=np.float64
    )
    if counts.sum() == 0:
        raise ValueError("no labelled training tracks found for prior")
    return np.maximum(counts, 1.0) / np.maximum(counts, 1.0).sum()


def apply_prior_tau(
    probs: np.ndarray, prior: np.ndarray, tau: float
) -> np.ndarray:
    """Rescales class-balanced probs by `prior ** tau` (Bayes' rule at 1.0)."""
    if tau == 0.0:
        return probs.astype(np.float64, copy=True)
    adj = probs.astype(np.float64, copy=True) * (prior[None, :] ** tau)
    return adj / np.maximum(adj.sum(axis=1, keepdims=True), 1e-12)


def fold_19_to_18(probs: np.ndarray) -> np.ndarray:
    """Folds 19-class (`V8_CLASSES`) probabilities into 18 Cacophony classes.

    Adds `insect` probability mass into `false-positive` and drops `insect`.
    """
    if probs.shape[1] != len(classes.V8_CLASSES):
        raise ValueError(
            f"expected {len(classes.V8_CLASSES)} classes, got {probs.shape[1]}"
        )
    ins = classes.V8_CLASSES.index("insect")
    fp = classes.V8_CLASSES.index("false-positive")
    out = probs.astype(np.float64, copy=True)
    out[:, fp] += out[:, ins]
    keep = [i for i in range(probs.shape[1]) if i != ins]
    return out[:, keep]


def fold_18_to_16(probs18: np.ndarray) -> np.ndarray:
    """Folds 18-class probs into 16 LILA classes (chicken/weka -> bird)."""
    v8 = classes.CACOPHONY_V8_CLASSES
    bird = v8.index("bird")
    chk = v8.index("chicken")
    weka = v8.index("weka")
    out = probs18.astype(np.float64, copy=True)
    out[:, bird] += out[:, chk] + out[:, weka]
    keep = [i for i in range(len(v8)) if i not in (chk, weka)]
    return out[:, keep]


def score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    """Computes macro P/R/F1, accuracy, and per-class F1/recall."""
    present = sorted({int(x) for x in y_true})
    p_cls = precision_score(
        y_true, y_pred, labels=present, average=None, zero_division=0
    )
    r_cls = recall_score(
        y_true, y_pred, labels=present, average=None, zero_division=0
    )
    f_cls = f1_score(
        y_true, y_pred, labels=present, average=None, zero_division=0
    )
    per_class = {
        class_names[c]: {
            "n": int((y_true == c).sum()),
            "p": round(100.0 * float(p_cls[i]), 2),
            "r": round(100.0 * float(r_cls[i]), 2),
            "f1": round(100.0 * float(f_cls[i]), 2),
        }
        for i, c in enumerate(present)
    }
    return {
        "n_tracks": int(len(y_true)),
        "n_classes_present": len(present),
        "macro_p": round(100.0 * float(np.mean(p_cls)), 2),
        "macro_r": round(100.0 * float(np.mean(r_cls)), 2),
        "macro_f1": round(100.0 * float(np.mean(f_cls)), 2),
        "acc": round(100.0 * float(accuracy_score(y_true, y_pred)), 2),
        "per_class": per_class,
    }


def paired_camera_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    units: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired camera-unit cluster bootstrap 95% CI for `Macro F1(A) - F1(B)`."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(units, return_inverse=True)
    by_unit = [np.flatnonzero(inv == u) for u in range(len(uniq))]
    present = sorted({int(x) for x in y_true})

    def _mf1(yt: np.ndarray, yp: np.ndarray) -> float:
        return 100.0 * float(
            f1_score(yt, yp, labels=present, average="macro", zero_division=0)
        )

    point = _mf1(y_true, pred_a) - _mf1(y_true, pred_b)
    deltas = np.empty(n_boot, dtype=np.float64)
    n_u = len(by_unit)
    for b in range(n_boot):
        draw = rng.integers(0, n_u, size=n_u)
        idx = np.concatenate([by_unit[u] for u in draw])
        deltas[b] = _mf1(y_true[idx], pred_a[idx]) - _mf1(
            y_true[idx], pred_b[idx]
        )
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta_f1": round(float(point), 2),
        "ci_lo": round(float(lo), 2),
        "ci_hi": round(float(hi), 2),
        "n_units": int(n_u),
    }


def plot_cm18(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: pathlib.Path,
) -> None:
    """Saves a row-normalized 18-class confusion matrix PNG."""
    names = list(classes.CACOPHONY_V8_CLASSES)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    sums = cm.sum(axis=1, keepdims=True)
    pct = np.where(
        sums > 0, np.round(100.0 * cm / np.maximum(sums, 1)), 0
    ).astype(int)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(
        [f"{c} ({int(sums[i, 0])})" for i, c in enumerate(names)], fontsize=8.5
    )
    ax.set_xlabel("Predicted label", fontsize=10)
    ax.set_ylabel("True label", fontsize=10)
    ax.set_title(title, fontsize=11)
    for i in range(len(names)):
        for j in range(len(names)):
            val = pct[i, j]
            if val > 0 or i == j:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if val >= 55 else "black",
                    fontsize=7.5,
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row %")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _load_probs(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as z:
        p = z["P"] if "P" in z else z["probs"]
        rows = z["rows"].astype(np.int64)
    return p, rows


def _parse_run_spec(spec: str) -> tuple[str, pathlib.Path]:
    if "=" not in spec:
        raise ValueError(f"--run must be NAME=PATH, got {spec!r}")
    name, p = spec.split("=", 1)
    return name.strip(), pathlib.Path(p.strip())


def main() -> None:
    """Scores v8 runs and writes summary Markdown, JSON, and CM PNGs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", type=pathlib.Path, required=True)
    ap.add_argument(
        "--run",
        action="append",
        required=True,
        help="NAME=PATH to a *_test_probs.npz file (repeatable)",
    )
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument(
        "--split",
        choices=("cacophony-test", "official-test"),
        default="cacophony-test",
        help="Evaluate on Cacophony test-tracks.json or all official-test rows",
    )
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument(
        "--prior-tau",
        type=float,
        default=0.0,
        help="Training-prior exponent (0.0=raw balanced, 1.0=natural Bayes)",
    )
    ap.add_argument(
        "--prior-tracks",
        type=pathlib.Path,
        default=None,
        help="Optional tracks.parquet to compute training prior from "
        "(defaults to --tracks)",
    )
    ap.add_argument(
        "--clip-beta",
        type=float,
        default=0.0,
        help="Same-clip pooling strength on balanced log-probs before prior "
        "rescaling (0.0 disables; v8 default when enabled: 1.0)",
    )
    ap.add_argument(
        "--trust",
        type=float,
        default=0.8,
        help="Confidence gate for --clip-beta: tracks with own confidence >= "
        "trust keep their own prediction (default: 0.8)",
    )
    ap.add_argument(
        "--cross-track",
        type=pathlib.Path,
        default=None,
        help="Optional ClipCrossTrackTransformer (.pt/.safetensors) checkpoint",
    )
    ap.add_argument(
        "--physics",
        type=pathlib.Path,
        default=None,
        help="Optional physics.parquet for --cross-track (defaults next to "
        "--tracks)",
    )
    args = ap.parse_args()

    tracks = pd.read_parquet(args.tracks)
    prior19 = (
        training_prior_19(
            pd.read_parquet(args.prior_tracks)
            if args.prior_tracks is not None
            else tracks
        )
        if args.prior_tau != 0.0
        else None
    )
    runs = [_parse_run_spec(s) for s in args.run]
    args.out.mkdir(parents=True, exist_ok=True)

    # Align rows shared across all runs and matching the requested test split.
    loaded = {name: _load_probs(path) for name, path in runs}
    common_rows: set[int] | None = None
    for _, rows in loaded.values():
        s = set(rows.tolist())
        common_rows = s if common_rows is None else (common_rows & s)
    assert common_rows is not None

    if args.split == "cacophony-test" and "cacophony_test" in tracks.columns:
        split_mask = tracks["cacophony_test"].to_numpy(dtype=bool)
    else:
        split_mask = tracks["official"].to_numpy() == "test"

    valid_idx = sorted(
        r
        for r in common_rows
        if split_mask[r] and pd.notna(tracks.at[r, "label_hdf5"])
    )
    if not valid_idx:
        ap.error(f"no labelled rows found for split {args.split!r}")

    v8_names = classes.CACOPHONY_V8_CLASSES
    lila_names = classes.CACOPHONY_CLASSES
    v8_idx = {c: i for i, c in enumerate(v8_names)}
    lila_idx = {c: i for i, c in enumerate(lila_names)}

    raw_labels = [str(tracks.at[r, "label_hdf5"]) for r in valid_idx]
    keep_mask = [lbl != "insect" and lbl in v8_idx for lbl in raw_labels]
    eval_rows = [r for r, k in zip(valid_idx, keep_mask, strict=True) if k]
    y18 = np.array(
        [v8_idx[str(tracks.at[r, "label_hdf5"])] for r in eval_rows],
        dtype=np.int64,
    )
    y16 = np.array(
        [
            lila_idx[
                "bird"
                if str(tracks.at[r, "label_hdf5"]) in ("chicken", "weka")
                else str(tracks.at[r, "label_hdf5"])
            ]
            for r in eval_rows
        ],
        dtype=np.int64,
    )
    unit_col = "site" if "site" in tracks.columns else "device"
    units = np.array(
        [str(tracks.at[r, unit_col]) for r in eval_rows], dtype=str
    )

    results: dict[str, Any] = {
        "split": args.split,
        "prior_tau": args.prior_tau,
        "clip_beta": args.clip_beta,
        "trust": args.trust,
        "n_tracks": len(eval_rows),
        "n_units": int(len(np.unique(units))),
        "cacophony_prod_ref": CACOPHONY_PROD_SUMMARY,
        "models": {},
        "paired_bootstrap_18": {},
    }
    preds18: dict[str, np.ndarray] = {}
    fp19 = classes.V8_CLASSES.index("false-positive")

    ct_model = (
        cross_track.load_cross_track(args.cross_track, device="cpu")
        if args.cross_track is not None
        else None
    )
    phys_path = (
        args.physics
        if args.physics is not None
        else args.tracks.with_name("physics.parquet")
    )
    phys_df = (
        pd.read_parquet(phys_path)
        if ct_model is not None and phys_path.is_file()
        else None
    )

    for name, (probs, rows) in loaded.items():
        if ct_model is not None:
            sub_df = tracks.iloc[rows].reset_index(drop=True)
            sub_ph = (
                phys_df.iloc[rows].reset_index(drop=True)
                if phys_df is not None
                else None
            )
            refined_all = cross_track.apply_cross_track(
                probs,
                sub_df["clip"].to_numpy(dtype=np.int64),
                ct_model,
                physics_df=sub_ph,
            )
            if prior19 is not None:
                refined_all = apply_prior_tau(
                    refined_all, prior19, args.prior_tau
                )
            row_pos = {int(r): i for i, r in enumerate(rows)}
            sub_p = np.stack([refined_all[row_pos[r]] for r in eval_rows])
        elif args.clip_beta > 0.0:
            sub_df = tracks.iloc[rows].reset_index(drop=True)
            logp = np.log(np.clip(probs.astype(np.float64), 1e-12, 1.0))
            pooled_all = np.exp(
                pooling.clip_pool(
                    logp, sub_df, beta=args.clip_beta, fp_class=fp19
                )
            )
            p_own_all = (
                apply_prior_tau(probs, prior19, args.prior_tau)
                if prior19 is not None
                else probs.astype(np.float64)
            )
            p_pool_all = (
                apply_prior_tau(pooled_all, prior19, args.prior_tau)
                if prior19 is not None
                else pooled_all
            )
            own_conf = p_own_all.max(axis=1)
            eff_all = np.where(
                (own_conf >= args.trust)[:, None], p_own_all, p_pool_all
            )
            row_pos = {int(r): i for i, r in enumerate(rows)}
            sub_p = np.stack([eff_all[row_pos[r]] for r in eval_rows])
        else:
            row_pos = {int(r): i for i, r in enumerate(rows)}
            sub_p = np.stack([probs[row_pos[r]] for r in eval_rows])
            if prior19 is not None:
                sub_p = apply_prior_tau(sub_p, prior19, args.prior_tau)
        p18 = fold_19_to_18(sub_p)
        p16 = fold_18_to_16(p18)
        yhat18 = np.argmax(p18, axis=1)
        yhat16 = np.argmax(p16, axis=1)
        preds18[name] = yhat18

        s18 = score_predictions(y18, yhat18, v8_names)
        s16 = score_predictions(y16, yhat16, lila_names)
        results["models"][name] = {"cls18": s18, "cls16": s16}
        plot_cm18(
            y18,
            yhat18,
            f"{name} on {args.split} ({len(eval_rows)} tracks) | "
            f"18-cls F1={s18['macro_f1']:.1f} R={s18['macro_r']:.1f} "
            f"Acc={s18['acc']:.1f}%",
            args.out / f"{name}_cm18.png",
        )

    names_list = [n for n, _ in runs]
    for i in range(len(names_list)):
        for j in range(i + 1, len(names_list)):
            a, b = names_list[i], names_list[j]
            results["paired_bootstrap_18"][f"{a}_vs_{b}"] = (
                paired_camera_bootstrap(
                    y18,
                    preds18[a],
                    preds18[b],
                    units,
                    n_boot=args.bootstrap,
                )
            )

    # Render clean Markdown summary ready for docs/paper_draft.md.
    tau_note = f", τ={args.prior_tau:g}" if args.prior_tau != 0.0 else ""
    clip_note = (
        f", clip_beta={args.clip_beta:g}" if args.clip_beta > 0.0 else ""
    )
    md = [
        f"# TVAC v8 Evaluation ({args.split}{tau_note}{clip_note}, "
        f"{len(eval_rows)} tracks, {results['n_units']} camera units)",
        "",
        "## Headline Comparison (18-Class & 16-Class)",
        "",
        "| Model | 18-cls Macro P | 18-cls Macro R | **18-cls Macro F1** | "
        "Acc | **16-cls Macro F1** |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Cacophony Prod (CM ref) | "
        f"≤{CACOPHONY_PROD_SUMMARY['macro_p_18']:.1f} "
        f"| {CACOPHONY_PROD_SUMMARY['macro_r_18']:.1f} "
        f"| **≤{CACOPHONY_PROD_SUMMARY['macro_f1_18']:.1f}** "
        f"| {CACOPHONY_PROD_SUMMARY['acc_18']:.1f}% "
        f"| **≤{CACOPHONY_PROD_SUMMARY['macro_f1_16']:.1f}** |",
    ]
    for name in names_list:
        s18 = results["models"][name]["cls18"]
        s16 = results["models"][name]["cls16"]
        md.append(
            f"| **{name}** | {s18['macro_p']:.1f} | {s18['macro_r']:.1f} "
            f"| **{s18['macro_f1']:.1f}** | {s18['acc']:.1f}% "
            f"| **{s16['macro_f1']:.1f}** |"
        )

    if results["paired_bootstrap_18"]:
        md.extend(
            ["", "## Paired Camera-Unit Bootstrap (18-Class Macro F1)", ""]
        )
        for pair, ci in results["paired_bootstrap_18"].items():
            md.append(
                f"- **{pair}:** `{ci['delta_f1']:+.2f}` F1 "
                f"(95% CI `[{ci['ci_lo']:+.2f}, {ci['ci_hi']:+.2f}]`, "
                f"{ci['n_units']} units)"
            )

    primary = names_list[0]
    md.extend(
        [
            "",
            f"## Per-Class 18-Class Breakdown (`{primary}` vs Cacophony Prod)",
            "",
            "| Class | N | Prod R | Prod F1 | "
            f"`{primary}` R | `{primary}` F1 | ΔF1 vs Prod |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    pc = results["models"][primary]["cls18"]["per_class"]
    for c in v8_names:
        if c not in pc:
            continue
        pr = CACOPHONY_PROD_18_RECALL[c]
        pf = CACOPHONY_PROD_18_F1[c]
        mr = pc[c]["r"]
        mf = pc[c]["f1"]
        md.append(
            f"| `{c}` | {pc[c]['n']} | {pr:.1f} | {pf:.1f} "
            f"| {mr:.1f} | **{mf:.1f}** | **{mf - pf:+.1f}** |"
        )

    summary_md = "\n".join(md) + "\n"
    (args.out / "v8_summary.md").write_text(summary_md)
    (args.out / "v8_scores.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    print(summary_md)


if __name__ == "__main__":
    main()
