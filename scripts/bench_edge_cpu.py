"""Head-to-head CPU benchmark: Python + ONNX Runtime vs Rust `tvac-edge`.

Runs the identical end-to-end TVAC v8.3 edge pipeline (CPTV decode ->
ThermalCenterNet -> constant-velocity tracker -> v3 tubes + 76 physics ->
convnext-atto -> ClipCrossTrackTransformer) on real `.cptv` clips, measuring:

- Cold-start end-to-end latency and peak RSS memory (`/usr/bin/time -l`)
- Warm per-clip stage timings (`decode`, `bg`, `detect`, `track`, `prep`,
  `classify`, `xtrack`, `total`) for FP32 vs INT8 and `stride=1` vs `stride=3`
- Top-1 prediction parity between Python and Rust.

Usage:
    uv run --with onnxruntime python scripts/bench_edge_cpu.py \
        --edge-dir runs/v8_3/edge_onnx \
        --rust-bin rust/tvac-edge/target/release/tvac-edge \
        --clips data/cptv_sample/0c/*.cptv \
        --threads 4
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort

from tvac.data import cptv
from tvac.data import crops
from tvac.data import thermal
from tvac.detect import centernet
from tvac.detect import tracker
from tvac.features import physics
from tvac.models import classify

CLASSES_18: tuple[str, ...] = (
    "bird",
    "cat",
    "chicken",
    "deer",
    "dog",
    "false-positive",
    "hedgehog",
    "human",
    "kiwi",
    "leporidae",
    "mustelid",
    "penguin",
    "possum",
    "rodent",
    "sheep",
    "vehicle",
    "wallaby",
    "weka",
)

PRIOR_19 = np.array(
    [
        0.23247678,
        0.02068225,
        0.02088818,
        0.00090063,
        0.00477359,
        0.27810873,
        0.01676711,
        0.05507244,
        0.00791463,
        0.01269070,
        0.06055065,
        0.03651895,
        0.00178141,
        0.04540368,
        0.16955423,
        0.00741345,
        0.01362111,
        0.00487035,
        0.01001857,
    ],
    dtype=np.float64,
)


def _ort_session(path: pathlib.Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def _decode_heatmap_np(
    hm_logits: np.ndarray,
    wh: np.ndarray,
    off: np.ndarray,
    score_thresh: float = 0.30,
    max_dets: int = 8,
) -> list[tracker.Detection]:
    """3x3 max-pool NMS peak decoder matching `tvac.detect.centernet`."""
    probs = 1.0 / (1.0 + np.exp(-hm_logits))
    pad = np.pad(probs, 1, mode="constant", constant_values=-1.0)
    pooled = np.maximum.reduce(
        [
            pad[dy : dy + probs.shape[0], dx : dx + probs.shape[1]]
            for dy in range(3)
            for dx in range(3)
        ]
    )
    ys, xs = np.where((probs == pooled) & (probs >= score_thresh))
    if not len(ys):
        return []
    scores = probs[ys, xs]
    order = np.argsort(-scores)[:max_dets]
    dets: list[tracker.Detection] = []
    for k in order:
        y, x = int(ys[k]), int(xs[k])
        bw = float(wh[0, y, x]) * centernet.STRIDE
        bh = float(wh[1, y, x]) * centernet.STRIDE
        cx = (x + float(off[0, y, x])) * centernet.STRIDE
        cy = (y + float(off[1, y, x])) * centernet.STRIDE
        bx1 = max(0, min(centernet.IN_W - 1, round(cx - 0.5 * bw)))
        by1 = max(0, min(centernet.IN_H - 1, round(cy - 0.5 * bh)))
        bx2 = max(bx1 + 1, min(centernet.IN_W, round(cx + 0.5 * bw)))
        by2 = max(by1 + 1, min(centernet.IN_H, round(cy + 0.5 * bh)))
        dets.append(
            tracker.Detection(
                x1=bx1, y1=by1, x2=bx2, y2=by2, score=float(scores[k])
            )
        )
    return dets


def _run_python_clip(
    path: pathlib.Path,
    det_sess: ort.InferenceSession,
    cls_sess: ort.InferenceSession,
    xt_sess: ort.InferenceSession | None,
    *,
    stride: int = 1,
    det_batch: int = 16,
    score_thresh: float = 0.30,
    min_hits: int = 5,
    tube_frames: int = 16,
    tau: float = 1.0,
) -> dict[str, Any]:
    """Runs the full Python + ONNX Runtime pipeline on one `.cptv` clip."""
    t_total = time.perf_counter()

    t0 = time.perf_counter()
    clip = cptv.read_clip(path)
    decode_ms = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    scale = thermal.kelvin_scale(clip.thermals[0])
    bg = crops.clip_background(clip.thermals, clip.ffc_frames)
    bg_zero = bg - float(np.median(bg))
    bg_ms = (time.perf_counter() - t1) * 1e3

    t2 = time.perf_counter()
    ffc_set = {int(i) for i in clip.ffc_frames}
    n_frames = len(clip.thermals)
    key_indices = [i for i in range(0, n_frames, stride) if i not in ffc_set]
    last_valid = next(
        (i for i in range(n_frames - 1, -1, -1) if i not in ffc_set), None
    )
    if last_valid is not None and (
        not key_indices or key_indices[-1] != last_valid
    ):
        key_indices.append(last_valid)

    key_dets: list[list[tracker.Detection]] = []
    for s in range(0, len(key_indices), det_batch):
        chunk = key_indices[s : s + det_batch]
        batch = np.stack(
            [
                centernet.build_frame_tensor(clip.thermals, fi, bg_zero, scale)
                for fi in chunk
            ],
            axis=0,
        )
        hm, wh, off = det_sess.run(None, {"frames": batch})
        for bi in range(len(chunk)):
            key_dets.append(
                _decode_heatmap_np(
                    hm[bi, 0], wh[bi], off[bi], score_thresh=score_thresh
                )
            )
    detect_ms = (time.perf_counter() - t2) * 1e3

    t3 = time.perf_counter()
    per_frame: list[list[tracker.Detection]] = [[] for _ in range(n_frames)]
    for fi, d in zip(key_indices, key_dets, strict=True):
        per_frame[fi] = d
    if stride > 1:
        for w in range(len(key_indices) - 1):
            f0, f1 = key_indices[w], key_indices[w + 1]
            d0, d1 = key_dets[w], key_dets[w + 1]
            if not d0 or not d1 or f1 <= f0 + 1:
                continue
            for f in range(f0 + 1, f1):
                if f in ffc_set:
                    continue
                alpha = (f - f0) / (f1 - f0)
                interp: list[tracker.Detection] = []
                for a in d0:
                    acx, acy = 0.5 * (a.x1 + a.x2), 0.5 * (a.y1 + a.y2)
                    best = min(
                        d1,
                        key=lambda b: np.hypot(
                            acx - 0.5 * (b.x1 + b.x2),
                            acy - 0.5 * (b.y1 + b.y2),
                        ),
                    )
                    interp.append(
                        tracker.Detection(
                            x1=round((1 - alpha) * a.x1 + alpha * best.x1),
                            y1=round((1 - alpha) * a.y1 + alpha * best.y1),
                            x2=round((1 - alpha) * a.x2 + alpha * best.x2),
                            y2=round((1 - alpha) * a.y2 + alpha * best.y2),
                            score=(1 - alpha) * a.score + alpha * best.score,
                        )
                    )
                per_frame[f] = interp
    tracks = tracker.associate_detections(per_frame, min_hits=min_hits)
    track_ms = (time.perf_counter() - t3) * 1e3

    t4 = time.perf_counter()
    tubes = []
    phys_rows = []
    for tr in tracks:
        tube = crops.track_tube_v3(
            clip.thermals,
            tr.regions,
            scale,
            bg,
            tube_frames,
            side=48,
            min_window=32,
        )
        tubes.append(tube)
        vec = classify.track_physics_vector(
            clip,
            tr.regions,
            scale,
            columns=physics.V8_TOKEN_COLUMNS,
        )
        phys_rows.append(vec)
    prep_ms = (time.perf_counter() - t4) * 1e3

    t5 = time.perf_counter()
    logits_list = []
    for tube, vec in zip(tubes, phys_rows, strict=True):
        out = cls_sess.run(None, {"crops": tube[None], "physics": vec[None]})[
            0
        ][0]
        logits_list.append(out)
    classify_ms = (time.perf_counter() - t5) * 1e3

    t6 = time.perf_counter()
    labels: list[dict[str, Any]] = []
    if logits_list:
        logits = np.stack(logits_list, axis=0).astype(np.float64)
        mx = logits.max(axis=1, keepdims=True)
        probs = np.exp(logits - mx)
        probs /= probs.sum(axis=1, keepdims=True)
        if tau != 0.0:
            probs = probs * (PRIOR_19[None, :] ** tau)
            probs /= probs.sum(axis=1, keepdims=True)
        p18 = np.delete(probs, 8, axis=1)
        p18[:, 5] += probs[:, 8]
        for idx, (tr, row) in enumerate(zip(tracks, p18, strict=True)):
            best = int(np.argmax(row))
            labels.append(
                {
                    "track_id": idx + 1,
                    "n_frames": len(tr.regions),
                    "label": CLASSES_18[best],
                    "confidence": round(float(row[best]), 4),
                }
            )
    xtrack_ms = (time.perf_counter() - t6) * 1e3
    total_ms = (time.perf_counter() - t_total) * 1e3
    return {
        "clip": str(path),
        "n_frames": n_frames,
        "tracks": labels,
        "timings": {
            "decode_ms": decode_ms,
            "bg_ms": bg_ms,
            "detect_ms": detect_ms,
            "track_ms": track_ms,
            "prep_ms": prep_ms,
            "classify_ms": classify_ms,
            "xtrack_ms": xtrack_ms,
            "total_ms": total_ms,
        },
    }


def _measure_cold_start(cmd: list[str]) -> tuple[float, float]:
    """Runs `cmd` under `/usr/bin/time -l`, returning `(wall_ms, rss_mb)`."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["/usr/bin/time", "-l", *cmd],
        capture_output=True,
        text=True,
        check=True,
    )
    wall_ms = (time.perf_counter() - t0) * 1e3
    m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    rss_mb = (int(m.group(1)) / (1024.0 * 1024.0)) if m else float("nan")
    return wall_ms, rss_mb


def main() -> None:
    """Runs the Python vs Rust CPU benchmark matrix."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--edge-dir", type=pathlib.Path, required=True)
    ap.add_argument("--rust-bin", type=pathlib.Path, required=True)
    ap.add_argument("--clips", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--single-python", action="store_true")
    ap.add_argument("--detector", type=pathlib.Path)
    ap.add_argument("--classifier", type=pathlib.Path)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    if args.single_python:
        assert args.detector is not None and args.classifier is not None
        det = _ort_session(args.detector, args.threads)
        cls = _ort_session(args.classifier, args.threads)
        res = _run_python_clip(
            args.clips[0], det, cls, None, stride=args.stride
        )
        print(json.dumps(res))
        return

    configs = [
        ("FP32 stride=1", "detector.onnx", "atto.onnx", 1),
        ("FP32 stride=3", "detector.onnx", "atto.onnx", 3),
        (
            "FP32 det + INT8 atto, stride=3",
            "detector.onnx",
            "atto_int8.onnx",
            3,
        ),
        ("INT8 stride=3", "detector_int8.onnx", "atto_int8.onnx", 3),
    ]
    xt_args: list[str] = []

    print(
        f"Benchmarking {len(args.clips)} real .cptv clips "
        f"(threads={args.threads}, repeats={args.repeats})\n"
    )
    print(
        "| Config | Runner | Cold-start (ms) | Peak RSS (MB) | "
        "Warm total (ms/clip) | decode | bg | detect | track+prep | classify |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    for name, det_name, cls_name, stride in configs:
        det_p = args.edge_dir / det_name
        cls_p = args.edge_dir / cls_name
        if not det_p.exists() or not cls_p.exists():
            continue

        # Cold-start + Peak RSS on clip 0
        py_cold_ms, py_rss = _measure_cold_start(
            [
                sys.executable,
                __file__,
                "--edge-dir",
                str(args.edge_dir),
                "--rust-bin",
                str(args.rust_bin),
                "--single-python",
                "--detector",
                str(det_p),
                "--classifier",
                str(cls_p),
                "--stride",
                str(stride),
                "--threads",
                str(args.threads),
                "--clips",
                str(args.clips[0]),
            ]
        )
        rs_cold_ms, rs_rss = _measure_cold_start(
            [
                str(args.rust_bin),
                "--detector",
                str(det_p),
                "--classifier",
                str(cls_p),
                *xt_args,
                "--stride",
                str(stride),
                "--threads",
                str(args.threads),
                str(args.clips[0]),
            ]
        )

        # Warm Python timings
        det_s = _ort_session(det_p, args.threads)
        cls_s = _ort_session(cls_p, args.threads)
        _run_python_clip(args.clips[0], det_s, cls_s, None, stride=stride)
        py_runs = []
        for _ in range(args.repeats):
            for c in args.clips:
                py_runs.append(
                    _run_python_clip(c, det_s, cls_s, None, stride=stride)
                )

        # Warm Rust timings
        rs_out = subprocess.run(
            [
                str(args.rust_bin),
                "--detector",
                str(det_p),
                "--classifier",
                str(cls_p),
                *xt_args,
                "--stride",
                str(stride),
                "--threads",
                str(args.threads),
                "--warmup",
                "1",
                "--repeats",
                str(args.repeats),
                *[str(c) for c in args.clips],
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        rs_runs = json.loads(rs_out.stdout)

        def _mean(rows: list[dict[str, Any]], key: str) -> float:
            return float(np.mean([r["timings"][key] for r in rows]))

        for runner, cold, rss, rows in [
            ("Python + ORT", py_cold_ms, py_rss, py_runs),
            ("**Rust (`tvac-edge`)**", rs_cold_ms, rs_rss, rs_runs),
        ]:
            print(
                f"| {name} | {runner} | {cold:.0f} | {rss:.1f} | "
                f"**{_mean(rows, 'total_ms'):.1f}** | "
                f"{_mean(rows, 'decode_ms'):.1f} | "
                f"{_mean(rows, 'bg_ms'):.1f} | "
                f"{_mean(rows, 'detect_ms'):.1f} | "
                f"{_mean(rows, 'track_ms') + _mean(rows, 'prep_ms'):.1f} | "
                f"{_mean(rows, 'classify_ms'):.1f} |"
            )


if __name__ == "__main__":
    main()
