r"""Export TVAC v8.3 edge pipeline models to FP32 and INT8 ONNX.

Exports `ThermalCenterNet` (`detector.onnx`), and optionally quantizes
`detector.onnx` and `convnext-atto` (`student.onnx`) to dynamic INT8 ONNX
for low-spec CPU / Raspberry Pi and Rust (`tvac-edge`) deployment.

Usage:
    uv run --extra export --with onnxruntime \
        python scripts/export_edge_onnx.py \
        --detector runs/v8_3/detector_v8_3/detector.pt \
        --atto-onnx runs/v8_local/v8_student_convnext_atto/student.onnx \
        --cross-track-onnx runs/v8_2_cross_track/model.onnx \
        --out runs/v8_3/edge_onnx \
        --int8
"""

from __future__ import annotations

import argparse
import pathlib
import shutil

import torch

from tvac.detect import centernet


def export_detector_onnx(
    detector_path: pathlib.Path,
    out_path: pathlib.Path,
    *,
    opset: int = 17,
) -> pathlib.Path:
    """Exports a `ThermalCenterNet` checkpoint (`.pt`/`.safetensors`) to ONNX.

    Args:
        detector_path: Path to `detector.pt` or `detector.safetensors`.
        out_path: Destination `.onnx` path.
        opset: ONNX opset version.

    Returns:
        Path to the exported ONNX file.
    """
    model = centernet.load_detector(detector_path, device="cpu").eval()
    dummy = torch.zeros(
        (1, 3, centernet.IN_H, centernet.IN_W), dtype=torch.float32
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(out_path),
        input_names=["frames"],
        output_names=["hm_logits", "wh", "off"],
        dynamic_axes={
            "frames": {0: "batch"},
            "hm_logits": {0: "batch"},
            "wh": {0: "batch"},
            "off": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )
    return out_path


def quantize_int8(
    fp32_path: pathlib.Path,
    int8_path: pathlib.Path,
) -> pathlib.Path:
    """Applies ONNX Runtime dynamic QUInt8 quantization to an ONNX model.

    Args:
        fp32_path: Input FP32 `.onnx` file.
        int8_path: Output INT8 `.onnx` file.

    Returns:
        Path to the quantized ONNX file.
    """
    from onnxruntime.quantization import QuantType
    from onnxruntime.quantization import quantize_dynamic

    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    return int8_path


def main() -> None:
    """Exports the TVAC v8.3 edge ONNX bundle."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--detector",
        type=pathlib.Path,
        required=True,
        help="Path to ThermalCenterNet detector.pt or detector.safetensors",
    )
    ap.add_argument(
        "--atto-onnx",
        type=pathlib.Path,
        help="Optional existing convnext-atto FP32 ONNX to copy & quantize",
    )
    ap.add_argument(
        "--cross-track-onnx",
        type=pathlib.Path,
        help="Optional existing ClipCrossTrackTransformer ONNX to copy",
    )
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument(
        "--int8",
        action="store_true",
        help="Also emit dynamic INT8 quantized ONNX models",
    )
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    det_fp32 = export_detector_onnx(
        args.detector, args.out / "detector.onnx", opset=args.opset
    )
    print(f"detector.onnx: {det_fp32.stat().st_size / 1e6:.2f} MB")

    if args.int8:
        det_int8 = quantize_int8(det_fp32, args.out / "detector_int8.onnx")
        print(f"detector_int8.onnx: {det_int8.stat().st_size / 1e6:.2f} MB")

    if args.atto_onnx is not None:
        atto_dst = args.out / "atto.onnx"
        shutil.copy2(args.atto_onnx, atto_dst)
        print(f"atto.onnx: {atto_dst.stat().st_size / 1e6:.2f} MB")
        if args.int8:
            atto_int8 = quantize_int8(atto_dst, args.out / "atto_int8.onnx")
            print(f"atto_int8.onnx: {atto_int8.stat().st_size / 1e6:.2f} MB")

    if args.cross_track_onnx is not None:
        xt_dst = args.out / "cross_track.onnx"
        shutil.copy2(args.cross_track_onnx, xt_dst)
        print(f"cross_track.onnx: {xt_dst.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
