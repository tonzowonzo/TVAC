# TVAC

[![Project page](https://img.shields.io/badge/project-page-1d63b8)](https://tonzowonzo.github.io/TVAC/)
[![Live Demo](https://img.shields.io/badge/live-in--browser%20demo-0f9d58)](https://tonzowonzo.github.io/TVAC/demo.html)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-models-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/tonzowonzo/TVAC)
[![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face-Space-ff9d00?logo=huggingface&logoColor=000)](https://huggingface.co/spaces/tonzowonzo/TVAC)
[![Model Card](https://img.shields.io/badge/model-card-4c72b0)](MODEL_CARD.md)
[![Results](https://img.shields.io/badge/results-TVAC%20v8.3-22683c)](docs/results.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](#quick-start)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-lightgrey)](LICENSE)
[![Lint](https://github.com/tonzowonzo/TVAC/actions/workflows/lint.yml/badge.svg)](https://github.com/tonzowonzo/TVAC/actions/workflows/lint.yml)
[![Test](https://github.com/tonzowonzo/TVAC/actions/workflows/test.yml/badge.svg)](https://github.com/tonzowonzo/TVAC/actions/workflows/test.yml)

**Thermal Video Animal Classifier** — open-source species classification and standalone multi-animal tracking for
[The Cacophony Project](https://cacophony.org.nz)'s raw radiometric thermal video (FLIR Lepton 3 & 3.5, 160×120 px,
~9 fps, `.cptv` and LILA `.hdf5`).

- [Project page](https://tonzowonzo.github.io/TVAC/) — interactive per-species benchmark, `τ` prior dial, confusion matrices, and tracking examples
- [In-browser demo](https://tonzowonzo.github.io/TVAC/demo.html) ([HF Space](https://huggingface.co/spaces/tonzowonzo/TVAC)) — 100% client-side ONNX WebAssembly
- [Hugging Face weights (`tonzowonzo/TVAC`)](https://huggingface.co/tonzowonzo/TVAC) — FP16 `safetensors`, ONNX FP32/INT8, and `pi_infer.py`

## Results (TVAC v8.3)

Trained on **288,281** Cacophony `.cptv` clips (excluding all test clips) and scored on **38,308** official test tracks
across **140 unseen camera units** (`18` classes, untuned Bayes prior `τ = 1.0`). Models omit GPS/geographic priors so
predictions generalize to unseen cameras and biosecurity incursions.

| Model | Context | Params | 18-cls P / R / **F1** | **16-cls F1** | **PF2050 F1** | **Acc** | Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| **TVAC `v8.3` `v8_L` (`ft3`)** | **+ Cross-Track (70K)** | 304M | 83.7 / **89.4** / **84.6** | **86.5** | **91.6** (+14.7) | **94.1%** | GPU (+0.1 ms) |
| **TVAC `v8.2` `convnext-nano` ($T=32$)** | **+ Cross-Track (70K)** | **9.23M** | 84.2 / 85.2 / **82.8** | **84.7** | **90.0** (+13.1) | **93.4%** | **2.2 ms** MPS / **53 ms** CPU |
| **TVAC `v8.2` `convnext-atto` ($T=16$)** | **+ Cross-Track (70K)** | **2.19M** | 81.7 / 81.8 / **79.3** | **81.1** | **87.6** (+10.7) | **92.4%** | **0.42 ms** MPS / **9.5 ms** CPU |
| **TVAC `v8.3` `v8_L` (`ft3`)** | Per-track | 304M | 80.3 / 84.0 / **79.6** | **82.0** | **89.0** (+12.1) | **92.4%** | GPU |
| Cacophony Prod (CM ref, 39,117) | Per-track | Server | ≤76.8 / 75.7 / ≤71.5 | ≤73.1 | 76.9 | 88.0% | Server |

- **Predator Free 2050 predators** (`mustelid` **96.0**, `rodent` **95.6**, `cat` **92.5**, `possum` **90.8**, `hedgehog` **82.9**): **91.6 Macro F1** (+14.7 over Prod), beating Prod on **17 of 18 classes** (`deer` **88.0**, `wallaby` **90.7**, `weka` **53.6**).
- **Standalone E2E auto-tracker (`ThermalCenterNet`, 0.80M / 3.2 MB):** Trained on 60k non-test clips (`131,717` frames), reaches **96.0% R@30** on 300 unseen official test clips with zero `.txt` metadata. Chained into the Pi `convnext-atto` ONNX model, it hits **81.7 PF2050 F1 / 88.2% micro recall** vs **82.9 PF2050 F1 / 89.0% recall** with official `.txt` tracks (see [docs/results.md](docs/results.md) for full E2E and Rust CPU benchmarks).
- **Zero-Python Rust edge runner (`rust/tvac-edge`):** Runs raw `.cptv` → `ThermalCenterNet` → tracker → `convnext-atto` in **360 ms cold-start / 706 ms/clip** (`stride=3`, 4-thread ARM64 CPU) at **~2× lower RAM** than Python (`315 MB` vs `599 MB`).

Full per-class tables, ablations, and LILA v2–v7 history are in [docs/results.md](docs/results.md) and [MODEL_CARD.md](MODEL_CARD.md).

## How it works

```text
raw .cptv / .hdf5 (uint16 thermals; auto-endianness bw16 decoder)
  ├─► [optional] ThermalCenterNet (0.80M) + constant-velocity tracker (zero .txt needed)
  ▼
3-channel scale-adaptive v3 tube (48×48) + 76 physics features (motion, heat, sensor)
  ├─► V-JEPA 2.1 ViT-L teacher (304M, 1,216 foveated tokens)
  ├─► Distilled ConvNeXt 2.5D students: nano (9.2M server) / atto (2.2M Pi)
  ▼
ClipCrossTrackTransformer (70K, <0.1 ms) ──► Bayes prior dial τ ∈ [0, 1] ──► 18 classes
```

## Quick Start

### 1. In-browser demo (zero install)
Open [tonzowonzo.github.io/TVAC/demo.html](https://tonzowonzo.github.io/TVAC/demo.html) to test 6 unseen-camera clips or drop your own `.cptv` + `.txt` locally in WebAssembly.

### 2. End-to-End raw `.cptv` (zero `.txt` metadata required)

**Python CLI** (CUDA / Apple MPS / CPU; auto-downloads `hf://` weights):
```bash
git clone --recurse-submodules https://github.com/tonzowonzo/TVAC.git
cd TVAC && uv sync

# End-to-end: ThermalCenterNet auto-tracker + classifier + Cross-Track
uv run tvac classify \
  --detector runs/v8_3/detector_v8_3/detector.pt \
  --checkpoint hf://tonzowonzo/TVAC@v0.8.2/teacher_v8_L/model.safetensors \
  --cross-track hf://tonzowonzo/TVAC@v0.8.2/cross_track/model.safetensors \
  clip.cptv --device cpu
```
*(Omit `--detector` to use existing `.txt` track boxes.)*

**Zero-Python Rust CLI (`rust/tvac-edge`, fastest on CPU / Raspberry Pi):**
```bash
# Export FP32/INT8 ONNX bundle once
uv run --extra export --with onnxruntime python scripts/export_edge_onnx.py \
  --detector runs/v8_3/detector_v8_3/detector.pt \
  --atto-onnx runs/v8_local/v8_student_convnext_atto/student.onnx \
  --out runs/v8_3/edge_onnx

# Build & run standalone Rust binary
cd rust/tvac-edge && cargo build --release
./target/release/tvac-edge \
  --detector ../../runs/v8_3/edge_onnx/detector.onnx \
  --classifier ../../runs/v8_3/edge_onnx/atto.onnx \
  --stride 3 --threads 4 clip.cptv
```

### 3. Raspberry Pi ONNX (zero PyTorch, existing `.txt` tracks)
```bash
pip install onnxruntime numpy huggingface_hub
hf download tonzowonzo/TVAC --revision v0.8.2 \
  config.json student_atto_pi/model.onnx student_atto_pi/pi_infer.py --local-dir tvac_pi
python tvac_pi/student_atto_pi/pi_infer.py \
  --model tvac_pi/student_atto_pi/model.onnx --config tvac_pi/config.json --tau 1.0
```

### Development & Cloud Training
```bash
make lint typecheck test   # fast unit tests, no dataset required
```
See [docs/reproduce.md](docs/reproduce.md), [docs/cloud_run.md](docs/cloud_run.md), and [docs/v8_3_plan.md](docs/v8_3_plan.md) for dataset setup and GPU pod workflows.

## Layout

| Path | Contents |
|---|---|
| `tvac.data` | `.cptv` (auto-endianness) & HDF5 readers, v3 track tubes, 19-class mapping, splits |
| `tvac.detect` | `ThermalCenterNet` (0.80M) detector, constant-velocity multi-object tracker, track metrics |
| `tvac.features` | 76-feature track motion, heat, and sensor physics token |
| `tvac.models` | V-JEPA 2.1 teacher, foveated head, ConvNeXt 2.5D students, attention repair, training/export |
| `tvac.fusion` | `ClipCrossTrackTransformer` (70K), Bayes prior dial `τ`, `clip_pool`, visit smoothing |
| `rust/tvac-edge` | Self-contained Rust E2E edge runner (`.cptv` → ONNX Runtime → JSON) |
| `scripts/` | Training, distillation, evaluation, ONNX export, CPU benchmarking, and cloud orchestration |
| `docs/` | Project page (`index.html`), browser demo (`demo.html`), full results (`results.md`), guides |

## Citation & Licence

```bibtex
@software{tvac,
  title   = {TVAC: Thermal Video Animal Classifier},
  author  = {Iles, Tim},
  year    = {2026},
  version = {0.8.3},
  url     = {https://github.com/tonzowonzo/TVAC}
}
```

- **Code:** MIT ([LICENSE](LICENSE), Tim Iles); V-JEPA 2.1 backbone MIT ([facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)).
- **Data & derived weights:** Thermal archive courtesy of [The Cacophony Project](https://cacophony.org.nz) (CC BY-SA 4.0 attribution; LILA metadata tags in `labels/` under CDLA-Permissive-1.0).
