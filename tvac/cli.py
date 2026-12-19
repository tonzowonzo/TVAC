"""Command-line entry point for TVAC (`tvac classify|benchmark|export-onnx`)."""

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence

import torch

from tvac import device as device_lib
from tvac.data import cptv
from tvac.features import physics
from tvac.fusion import visit_cross_track
from tvac.models import augment
from tvac.models import classify as classify_lib
from tvac.models import export as export_lib
from tvac.models import finetune as finetune_lib


def _cmd_classify(args: argparse.Namespace) -> None:
    model = classify_lib.load_model(args.checkpoint, device=args.device)
    visit_buf: visit_cross_track.VisitRingBuffer | None = None
    use_visit = (
        not args.no_visit_context
        and args.cross_track is None
        and args.visit_cross_track is not None
        and len(model.class_names) == 19
    )
    if use_visit:
        vt_path = classify_lib.resolve_checkpoint(args.visit_cross_track)
        vt_model = visit_cross_track.load_visit_cross_track(
            vt_path, device="cpu"
        )
        visit_buf = visit_cross_track.VisitRingBuffer(
            vt_model,
            window_sec=args.visit_window,
            blend_alpha=args.visit_alpha,
        )
    all_rows = []
    ts_arr = visit_cross_track.parse_clip_timestamps(
        [str(p) for p in args.clips]
    )
    for path, clip_ts in zip(args.clips, ts_arr, strict=True):
        clip = cptv.read_clip_any(path)
        rows = classify_lib.classify_clip(
            clip,
            model,
            min_window=args.min_window,
            scores_path=args.scores,
            cross_track_checkpoint=args.cross_track,
            visit_buffer=visit_buf,
            clip_timestamp=int(clip_ts),
            detector_checkpoint=args.detector,
            top_k=args.top_k,
        )
        all_rows.extend(rows)
    if args.json:
        print(json.dumps(all_rows, indent=2))
        return
    if not all_rows:
        print("no usable tracks found")
        return
    print(f"{'clip':>10} {'track':>8} {'label':<16} {'conf':>6} {'frames':>6}")
    for r in all_rows:
        print(
            f"{r['clip_id']:>10} {r['track_id']:>8} {r['label']:<16} "
            f"{r['confidence']:>6.3f} {r['n_frames']:>6}"
        )


def _cmd_benchmark(args: argparse.Namespace) -> None:
    if args.checkpoint:
        loaded = classify_lib.load_model(args.checkpoint, device=args.device)
        encoder, head = loaded.encoder, loaded.head
        pool, has_physics = loaded.pool, loaded.has_physics
    else:
        encoder, head = export_lib.build_synthetic_model(
            pool=args.pool, with_physics=not args.no_physics
        )
        pool, has_physics = args.pool, not args.no_physics
    enc_fn: object = encoder
    head_fn: object = head
    if args.compile:
        enc_fn = torch.compile(encoder)
        head_fn = torch.compile(head)
    rows = export_lib.benchmark_model(
        enc_fn,  # type: ignore[arg-type]
        head_fn,  # type: ignore[arg-type]
        pool=pool,
        device=args.device,
        batch_sizes=tuple(args.batch_sizes),
        warmup=args.warmup,
        iters=args.iters,
        has_physics=has_physics,
    )
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(
        f"{'bs':>4} {'p50 ms/trk':>11} {'p95 ms/trk':>11} "
        f"{'tracks/s':>10} {'vram MB':>9}"
    )
    for r in rows:
        vram = "-" if r["peak_vram_mb"] is None else f"{r['peak_vram_mb']:.1f}"
        print(
            f"{r['batch_size']:>4} {r['ms_per_track_p50']:>11.2f} "
            f"{r['ms_per_track_p95']:>11.2f} {r['tracks_per_s']:>10.2f} "
            f"{vram:>9}"
        )


def _cmd_export_onnx(args: argparse.Namespace) -> None:
    if args.checkpoint:
        loaded = classify_lib.load_model(args.checkpoint, device="cpu")
        encoder, head = loaded.encoder, loaded.head
        pool, has_physics = loaded.pool, loaded.has_physics
    else:
        encoder, head = export_lib.build_synthetic_model(
            pool=args.pool, with_physics=not args.no_physics
        )
        pool, has_physics = args.pool, not args.no_physics
    wrapper = export_lib.ExportableTVAC(encoder, head, pool=pool).eval()
    crops = torch.randint(
        0, 256, (1, augment.N_FRAMES, 3, 48, 48), dtype=torch.uint8
    )
    inputs: tuple[torch.Tensor, ...]
    input_names: list[str]
    dynamic_axes: dict[str, dict[int, str]]
    if has_physics:
        phys = torch.zeros((1, len(physics.TOKEN_COLUMNS)), dtype=torch.float32)
        inputs = (crops, phys)
        input_names = ["crops", "physics"]
        dynamic_axes = {
            "crops": {0: "batch"},
            "physics": {0: "batch"},
            "logits": {0: "batch"},
        }
    else:
        inputs = (crops,)
        input_names = ["crops"]
        dynamic_axes = {"crops": {0: "batch"}, "logits": {0: "batch"}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(
            wrapper,
            inputs,
            str(args.out),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
        )
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"ONNX export requires optional dependencies ({exc}); "
            "install with: uv add --optional export onnx onnxscript"
        ) from exc
    print(f"exported ONNX model ({pool}, physics={has_physics}) -> {args.out}")


def _cmd_finetune(args: argparse.Namespace) -> None:
    ds = finetune_lib.extract_regional_dataset(
        args.data_dir,
        n_frames=args.frames,
        n_physics=args.n_physics,
        target_classes=args.classes,
        min_tracks=args.min_tracks,
        max_tracks_per_class=args.max_tracks_per_class,
        jitter_scale=args.jitter_scale,
        jitter_center_px=args.jitter_center_px,
        seed=args.seed,
    )
    summary = finetune_lib.finetune_fewshot(
        ds,
        base_checkpoint=args.base_checkpoint,
        arch=args.arch,
        out_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        unfreeze_backbone=args.unfreeze_backbone,
        export_onnx=not args.no_onnx,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    """Builds the top-level `tvac` argument parser."""
    ap = argparse.ArgumentParser(
        prog="tvac",
        description="Thermal Video Animal Classifier CLI.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_cls = sub.add_parser(
        "classify", help="Classify tracks in one or more raw HDF5 clips."
    )
    p_cls.add_argument(
        "--checkpoint",
        required=True,
        help="Path to <phase>.pt, hf://<owner>/<repo>/<file>, or r2:<key>",
    )
    p_cls.add_argument(
        "--scores",
        type=pathlib.Path,
        help="Optional <phase>_scores.json for clip pooling",
    )
    p_cls.add_argument(
        "--visit-cross-track",
        default=visit_cross_track.DEFAULT_HF_VISIT_URI,
        help="CausalVisitTransformer (.pt/.safetensors or hf://; default on)",
    )
    p_cls.add_argument(
        "--visit-window",
        type=int,
        default=visit_cross_track.DEFAULT_WINDOW_SEC,
        help="Rolling past-only visit window in seconds (default: 300)",
    )
    p_cls.add_argument(
        "--visit-alpha",
        type=float,
        default=visit_cross_track.DEFAULT_BLEND_ALPHA,
        help="Logit blend weight on visit vs single-clip (default: 0.6)",
    )
    p_cls.add_argument(
        "--no-visit-context",
        action="store_true",
        help="Disable default 5-min causal visit context",
    )
    p_cls.add_argument(
        "--cross-track",
        default=None,
        help="Optional legacy ClipCrossTrackTransformer (.pt/.safetensors/hf)",
    )
    p_cls.add_argument(
        "--detector",
        default=None,
        help="Optional ThermalCenterNet (.pt/.safetensors or hf://) to "
        "auto-track raw clips without .txt metadata",
    )
    p_cls.add_argument(
        "--min-window",
        type=int,
        default=classify_lib.DEFAULT_MIN_WINDOW,
        help="Minimum v3 crop window in frame pixels (default: 32)",
    )
    p_cls.add_argument("--top-k", type=int, default=3)
    p_cls.add_argument("--device", default=device_lib.default())
    p_cls.add_argument("--json", action="store_true")
    p_cls.add_argument("clips", nargs="+", type=pathlib.Path)
    p_cls.set_defaults(func=_cmd_classify)

    p_bench = sub.add_parser(
        "benchmark", help="Benchmark inference latency and throughput."
    )
    p_bench.add_argument(
        "--checkpoint",
        help="Optional checkpoint, hf://..., or r2:<key>; omit for synthetic",
    )
    p_bench.add_argument(
        "--pool", choices=["foveated", "grid"], default="foveated"
    )
    p_bench.add_argument("--no-physics", action="store_true")
    p_bench.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 8, 16]
    )
    p_bench.add_argument("--warmup", type=int, default=2)
    p_bench.add_argument("--iters", type=int, default=10)
    p_bench.add_argument("--device", default=device_lib.default())
    p_bench.add_argument("--compile", action="store_true")
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_onnx = sub.add_parser(
        "export-onnx", help="Export a TVAC model to ONNX format."
    )
    p_onnx.add_argument(
        "--checkpoint",
        help="Optional checkpoint, hf://..., or r2:<key>; omit for synthetic",
    )
    p_onnx.add_argument(
        "--pool", choices=["foveated", "grid"], default="foveated"
    )
    p_onnx.add_argument("--no-physics", action="store_true")
    p_onnx.add_argument("--opset", type=int, default=18)
    p_onnx.add_argument("--out", type=pathlib.Path, required=True)
    p_onnx.set_defaults(func=_cmd_export_onnx)

    p_ft = sub.add_parser(
        "finetune",
        help="Few-shot adapt a TVAC student to a new region's .cptv clips.",
    )
    p_ft.add_argument("--data-dir", type=pathlib.Path, required=True)
    p_ft.add_argument("--out", type=pathlib.Path, required=True)
    p_ft.add_argument(
        "--base-checkpoint",
        default="hf://tonzowonzo/TVAC/student_tiny/model.safetensors",
        help="Pretrained TVAC student checkpoint (.safetensors/.pt/hf://).",
    )
    p_ft.add_argument(
        "--arch",
        choices=["convnext-tiny", "convnext-nano", "convnext-atto"],
        default="convnext-tiny",
    )
    p_ft.add_argument("--frames", type=int, default=32)
    p_ft.add_argument("--n-physics", type=int, default=76)
    p_ft.add_argument("--classes", nargs="+", default=None)
    p_ft.add_argument("--min-tracks", type=int, default=5)
    p_ft.add_argument("--max-tracks-per-class", type=int, default=None)
    p_ft.add_argument("--epochs", type=int, default=15)
    p_ft.add_argument("--batch-size", type=int, default=32)
    p_ft.add_argument("--lr", type=float, default=1e-3)
    p_ft.add_argument("--unfreeze-backbone", action="store_true")
    p_ft.add_argument("--jitter-scale", type=float, default=0.15)
    p_ft.add_argument("--jitter-center-px", type=float, default=2.0)
    p_ft.add_argument("--no-onnx", action="store_true")
    p_ft.add_argument("--device", default=device_lib.default())
    p_ft.add_argument("--seed", type=int, default=42)
    p_ft.set_defaults(func=_cmd_finetune)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    """Runs the `tvac` CLI."""
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
