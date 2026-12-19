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

Trained on **288,281** Cacophony `.cptv` clips (strictly excluding all test clips) and scored on **38,308** official test tracks
across **140 camera units** (clip-disjoint `test-tracks.json` split, `18` classes, untuned Bayes prior `τ = 1.0`; `95.0%` acc on the 17 strictly unseen sites). Models omit GPS/geographic priors so
predictions generalize to unseen cameras and biosecurity incursions.

| Model | Context | Params | 18-cls **F1** | **16-cls F1** | **PF2050 F1** | **Acc** | Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| **TVAC `v8_L` (`ft3`)** | **Causal 5-min Visit (72K, default)** | 304M | **84.8** | **86.6** | **92.8** (+15.9) | **94.8%** | GPU (+0.1 ms) |
| **TVAC `v8.3` `convnext-tiny` ($T=32$)** | **Causal 5-min Visit (72K, default)** | **16.05M** | **82.7** | **84.3** | **92.2** (+15.3) | **94.6%** | **3.4 ms** MPS / **56 ms** CPU |
| **TVAC `v8.3` `convnext-nano` ($T=32$)** | **Causal 5-min Visit (72K, default)** | **9.23M** | **82.1** | **83.7** | **92.0** (+15.1) | **94.5%** | **2.2 ms** MPS / **53 ms** CPU |
| **TVAC `v8.3` `convnext-atto` ($T=16$)** | **Causal 5-min Visit (72K, default)** | **2.19M** | **79.0** | **80.9** | **90.5** (+13.6) | **93.7%** | **0.42 ms** MPS / **9.5 ms** CPU |
| TVAC `v8.3` `v8_L` (`ft3`) | Per-track | 304M | **79.6** | **82.0** | **89.0** (+12.1) | **92.4%** | GPU |
| TVAC `v8.3` `convnext-tiny` ($T=32$) | Per-track | **15.98M** | **79.0** | **81.0** | **87.9** (+11.0) | **92.2%** | **3.4 ms** MPS / **56 ms** CPU |
| TVAC `v8.3` `convnext-nano` ($T=32$) | Per-track | **9.16M** | **78.1** | **80.6** | **87.3** (+10.4) | **92.0%** | **2.2 ms** MPS / **53 ms** CPU |
| TVAC `v8.3` `convnext-atto` ($T=16$) | Per-track | **2.12M** | **75.4** | **77.6** | **85.2** (+8.3) | **90.7%** | **0.42 ms** MPS / **9.5 ms** CPU |
| Cacophony Prod (CM ref, 39,117) | Per-track | Server | ≤71.5 | ≤73.1 | 76.9 | 88.0% | Server |

- **Predator Free 2050 predators (default Causal 5-min Visit trained on clean `ft3` logits with `15%` per-track corruption, `α = 0.60`, past-only, zero GPS):** `mustelid` **97.4**, `rodent` **96.6**, `cat` **92.2**, `possum` **92.1**, `hedgehog` **85.4** (**92.8 Macro F1**, +15.9 over Prod), beating Prod on **17 of 18 classes** (`kiwi` **94.2**, `wallaby` **93.0**, `deer` **75.6**, `weka` **54.1**). Full per-class breakdown and species-switch audit in [docs/v9_visit_context.md](docs/v9_visit_context.md).
- **Optional standalone auto-tracker (`ThermalCenterNet`, 0.80M / 3.2 MB):** Fallback for raw `.cptv` clips **without** `.txt` track metadata (`96.0%` R@30; `82.4` PF2050 F1 / `88.6%` recall with `convnext-atto` vs `82.9` PF2050 F1 / `89.0%` recall with `.txt` tracks; keep `.txt` boxes when available — full ablation in [docs/results.md](docs/results.md)).
- **Zero-Python Rust edge runner (`rust/tvac-edge`):** Runs raw `.cptv` → `ThermalCenterNet` → tracker → `convnext-atto` in **360 ms cold-start / 706 ms/clip** (`stride=3`, 4-thread ARM64 CPU) at **~2× lower RAM** than Python (`315 MB` vs `599 MB`).

Full per-class tables, ablations, and LILA v2–v7 history are in [docs/results.md](docs/results.md) and [MODEL_CARD.md](MODEL_CARD.md).

## How it works

```text
raw .cptv / .hdf5 (uint16 thermals; auto-endianness bw16 decoder)
  ├─► [optional] ThermalCenterNet (0.80M) + constant-velocity tracker (zero .txt needed)
  ▼
3-channel scale-adaptive v3 tube (48×48) + 76 physics features (motion, heat, sensor)
  ├─► V-JEPA 2.1 ViT-L teacher (304M, 1,216 foveated tokens)
  ├─► Distilled ConvNeXt 2.5D students: tiny (16.0M) / nano (9.2M server) / atto (2.2M Pi)
  ▼
CausalVisitTransformer (72K, 5-min past-only, α=0.60, <0.1 ms) ──► Bayes prior dial τ ∈ [0, 1] ──► 18 classes
```

## Quick Start

### 1. In-browser demo (zero install)
Open [tonzowonzo.github.io/TVAC/demo.html](https://tonzowonzo.github.io/TVAC/demo.html) to test 6 held-out test clips or drop your own `.cptv` + `.txt` locally in WebAssembly.

### 2. Python CLI (recommended — uses `.txt` track boxes)
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/); auto-selects CUDA → Apple MPS → CPU and downloads `hf://` weights on first run:
```bash
git clone --recurse-submodules https://github.com/tonzowonzo/TVAC.git
cd TVAC && uv sync

# Classify one or more .cptv (paired with .txt) or LILA .hdf5 clips
# (Causal 5-min visit context α=0.60 is enabled by default; pass --no-visit-context to disable)
uv run tvac classify \
  --checkpoint hf://tonzowonzo/TVAC/teacher_v8_L/model.safetensors \
  clip.cptv --device cpu
```
*No `.txt` metadata?* Pass `--detector runs/v8_3/detector_v8_3/detector.pt` to run the optional `ThermalCenterNet` auto-tracker fallback.

### 3. Raspberry Pi ONNX (zero PyTorch, uses `.txt` tracks)
```bash
pip install onnxruntime numpy huggingface_hub
hf download tonzowonzo/TVAC \
  config.json student_atto_pi/model.onnx student_atto_pi/pi_infer.py --local-dir tvac_pi
python tvac_pi/student_atto_pi/pi_infer.py \
  --model tvac_pi/student_atto_pi/model.onnx --config tvac_pi/config.json --tau 1.0
```

### 4. Optional zero-Python Rust E2E runner (`rust/tvac-edge`, raw `.cptv` fallback)
```bash
uv run --extra export --with onnxruntime python scripts/export_edge_onnx.py \
  --detector runs/v8_3/detector_v8_3/detector.pt \
  --atto-onnx runs/v8_local/v8_student_convnext_atto/student.onnx \
  --out runs/v8_3/edge_onnx

cd rust/tvac-edge && cargo build --release
./target/release/tvac-edge \
  --detector ../../runs/v8_3/edge_onnx/detector.onnx \
  --classifier ../../runs/v8_3/edge_onnx/atto.onnx \
  --stride 3 --threads 4 clip.cptv
```

### Development & Cloud Training
```bash
make lint typecheck test   # fast unit tests, no dataset required
```
See [docs/reproduce.md](docs/reproduce.md), [docs/cloud_run.md](docs/cloud_run.md), and [docs/v8_plan.md](docs/v8_plan.md) for dataset setup and GPU pod workflows.

## Layout

| Path | Contents |
|---|---|
| `tvac.data` | `.cptv` (auto-endianness) & HDF5 readers, v3 track tubes, 19-class mapping, splits |
| `tvac.detect` | `ThermalCenterNet` (0.80M) detector, constant-velocity multi-object tracker, track metrics |
| `tvac.features` | 76-feature track motion, heat, and sensor physics token |
| `tvac.models` | V-JEPA 2.1 teacher, foveated head, ConvNeXt 2.5D students, attention repair, training/export |
| `tvac.fusion` | `CausalVisitTransformer` (72K, 5-min past-only), `ClipCrossTrackTransformer` (70K), Bayes `τ`, `clip_pool` |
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
