# `tvac-edge` — Self-Contained Rust End-to-End Edge Runner

Zero-Python Rust CLI that runs the full **TVAC v8.3** edge pipeline on raw `.cptv` thermal clips:

1. Pure-Rust `.cptv` v1/v2 gzip + delta-delta decoding (including the TC2 `bw16` auto-endianness fix)
2. 3-channel radiometric frame tensor prep + **`ThermalCenterNet`** ONNX (`detector.onnx` / `detector_int8.onnx`) with optional `--stride 3` keyframe interpolation
3. Constant-velocity multi-object tracker (zero `.txt` metadata required)
4. Scale-adaptive `v3` 3-channel 48×48 track tubes + 76-feature zero-leakage physics vector
5. **`convnext-atto`** ONNX (`atto.onnx` / `atto_int8.onnx`) + optional **`ClipCrossTrackTransformer`** ONNX (`cross_track.onnx`) + Bayes prior dial `τ`

## Build

```bash
cd rust/tvac-edge
cargo build --release
```

## Export ONNX Bundle (from TVAC repo root)

```bash
uv run --extra export --with onnxruntime python scripts/export_edge_onnx.py \
  --detector runs/v8_3/detector_v8_3/detector.pt \
  --atto-onnx runs/v8_local/v8_student_convnext_atto/student.onnx \
  --cross-track-onnx runs/v8_2_cross_track/model.onnx \
  --out runs/v8_3/edge_onnx \
  --int8
```

## Run End-to-End on CPU

```bash
./rust/tvac-edge/target/release/tvac-edge \
  --detector runs/v8_3/edge_onnx/detector_int8.onnx \
  --classifier runs/v8_3/edge_onnx/atto_int8.onnx \
  --cross-track runs/v8_3/edge_onnx/cross_track.onnx \
  --stride 3 \
  --threads 4 \
  clip.cptv
```
