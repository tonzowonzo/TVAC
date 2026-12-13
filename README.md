# TVAC

[![Project page](https://img.shields.io/badge/project-page-1d63b8)](https://tonzowonzo.github.io/TVAC/)
[![Live Demo](https://img.shields.io/badge/live-in--browser%20demo-0f9d58)](https://tonzowonzo.github.io/TVAC/demo.html)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-models-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/tonzowonzo/TVAC)
[![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face-Space-ff9d00?logo=huggingface&logoColor=000)](https://huggingface.co/spaces/tonzowonzo/TVAC)
[![Model Card](https://img.shields.io/badge/model-card-4c72b0)](MODEL_CARD.md)
[![Results](https://img.shields.io/badge/results-TVAC%20v8-22683c)](docs/results.md)
[![Dataset](https://img.shields.io/badge/data-Cacophony%20NZ%20thermal-eb6834)](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/)
[![Backbone](https://img.shields.io/badge/backbone-V--JEPA%202.1-6a4c93)](https://github.com/facebookresearch/vjepa2)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](#quick-start-run-locally)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-lightgrey)](LICENSE)
[![Lint](https://github.com/tonzowonzo/TVAC/actions/workflows/lint.yml/badge.svg)](https://github.com/tonzowonzo/TVAC/actions/workflows/lint.yml)
[![Test](https://github.com/tonzowonzo/TVAC/actions/workflows/test.yml/badge.svg)](https://github.com/tonzowonzo/TVAC/actions/workflows/test.yml)

**Thermal Video Animal Classifier**: species classification of New Zealand thermal wildlife video with a fine-tuned
[V-JEPA 2.1](https://github.com/facebookresearch/vjepa2) ViT-L teacher distilled into Raspberry Pi and server models.

TVAC classifies tracked animals in [The Cacophony Project](https://cacophony.org.nz)'s raw radiometric thermal camera
clips (FLIR Lepton 3 & 3.5, 160×120 px, ~9 fps) — supporting both raw `.cptv` field recordings and LILA `.hdf5` clips.
The [project page](https://tonzowonzo.github.io/TVAC/) ([docs/index.html](docs/index.html)) has the interactive
per-species benchmark, `τ` operating-point slider, confusion matrices, and animated attention-guided tracking repair
examples. Pretrained weights (`safetensors` + ONNX FP32/INT8 + Raspberry Pi `pi_infer.py`) are hosted on
[Hugging Face (`tonzowonzo/TVAC`)](https://huggingface.co/tonzowonzo/TVAC), with a 100% client-side
[in-browser ONNX Web demo](https://tonzowonzo.github.io/TVAC/demo.html) (also mirrored as a
[Hugging Face Static Space](https://huggingface.co/spaces/tonzowonzo/TVAC)).

## Results (TVAC v8)

Trained on The Cacophony Project's **288,281-clip** `.cptv` archive (**663,375** tracks: `403,051` human-labelled +
`170,675` unlabelled train, strictly excluding every clip overlapping `test-tracks.json` or LILA held-out splits).
Core models are **location-agnostic** (no GPS/lat-lng) and **YOLO-free** for biosecurity incursion safety.

Scored on **38,308** official test tracks across **140 unseen camera units** (`18` Cacophony classes, untuned Bayes
training-prior rescaling `τ = 1.0`, zero test-set tuning):

| Model | Context | Params | 18-cls P / R / **F1** | **16-cls F1** | **PF2050 Predators F1** | **Overall Acc** | Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| **TVAC `v8.2` `v8_L` + 0.35·`nano`** | **+ Cross-Track (70K)** | 313M | 83.3 / **88.8** / **84.0** | **85.8** | **91.3** (+14.4) | **94.1%** | Cloud / GPU |
| **TVAC `v8.2` `v8_L` (`ft2`)** | **+ Cross-Track (70K)** | 304M | **84.4** / 87.2 / **83.7** | **85.8** | **91.3** (+14.4) | **94.0%** | Cloud / GPU |
| **TVAC `v8.2` `convnext-nano` ($T=32$)** | **+ Cross-Track (70K)** | **9.23M** | 84.2 / 85.2 / **82.8** | **84.7** | **90.0** (+13.1) | **93.4%** | **2.15 ms** MPS / **52.8 ms** ONNX CPU |
| **TVAC `v8.2` `convnext-atto` ($T=16$)** | **+ Cross-Track (70K)** | **2.19M** | 81.7 / 81.8 / **79.3** | **81.1** | **87.6** (+10.7) | **92.4%** | **0.42 ms** MPS / **9.5 ms** ONNX CPU |
| **TVAC `v8_L` (`ft2`)** | Per-track | 304M | 81.2 / 81.2 / **78.0** | **80.7** | **88.8** (+11.9) | **92.3%** | Cloud / GPU |
| **TVAC `v8_L` (`ft2`)** | **+ `clip_pool`** | 304M | 81.1 / **84.2** / **80.0** | **81.6** | **90.8** (+13.9) | **93.3%** | Cloud / GPU |
| **TVAC `v8_L` + 0.35·`nano`** | **+ `clip_pool`** | 313M | **83.7** / 83.7 / **81.0** | **82.6** | **91.2** (+14.3) | **93.7%** | Cloud / GPU |
| **TVAC `v8.1` `convnext-nano` ($T=32$)** | Per-track | **9.16M** | 80.3 / 78.1 / **76.2** | **78.0** | **86.5** (+9.6) | **91.6%** | **2.15 ms** MPS / **52.8 ms** ONNX CPU |
| **TVAC `v8.1` `convnext-nano` ($T=32$)** | **+ `clip_pool`** | **9.16M** | 81.6 / 81.1 / **77.9** | **79.3** | **88.8** (+11.9) | **92.6%** | **2.15 ms** MPS / **52.8 ms** ONNX CPU |
| **TVAC `v8.1` `convnext-atto` ($T=16$)** | Per-track | **2.12M** | 77.6 / 76.5 / **74.3** | **76.7** | **84.1** (+7.2) | **90.5%** | **0.42 ms** MPS / **9.5 ms** ONNX CPU |
| **TVAC `v8.1` `convnext-atto` ($T=16$)** | **+ `clip_pool`** | **2.12M** | 79.2 / 79.4 / **76.7** | **78.1** | **86.7** (+9.8) | **91.7%** | **0.42 ms** MPS / **9.5 ms** ONNX CPU |
| Cacophony Prod (CM ref, 39,117) | Per-track | Server | ≤76.8 / 75.7 / ≤71.5 | ≤73.1 | 76.9 | 88.0% | Server |

- **Clip-level Cross-Track Attention (`tvac.fusion.cross_track`, 70.1K params / 276 KB, `< 0.1 ms`):** A shared 2-layer
  residual Transformer over per-track log-probs + 8 clip-relative geometry/time/entropy features replaces naive
  `clip_pool`, lifting `v8_L` to **83.7 18-cls F1 / 94.0% Acc / 91.3 PF2050 F1** (improving over Prod on **17 of 18
  classes**, with `v8_L + 0.35·nano` reaching **84.0 F1 / 94.1% Acc**), `convnext-nano` to **82.8 F1 / 93.4% Acc**
  (+4.9 over `clip_pool`), and `convnext-atto` Pi to **79.3 F1 / 92.4% Acc**.
- **Predator Free 2050 core predators** (`mustelid`, `rodent`, `possum`, `cat`, `hedgehog` — 14,181 unseen test tracks):
  `v8_L` reaches **88.8 Macro F1 per-track (+11.9 over Prod)** and **90.8 with `clip_pool` (+13.9)** (`91.2` with
  `v8_L + 0.35·nano`), led by **`mustelid` 94.6 F1 / 92.8% Recall** across 2,649 unseen mustelids (+17.3 F1, ~5× fewer
  misses), **`hedgehog` 80.8 (+18.8)**, **`cat` 87.6 (+12.6)**, **`possum` 87.3 (+5.6)**, and **`rodent` 93.9 (+5.3)**.
- **Fast server student (`convnext-nano`, 9.16M params, 33× smaller than `v8_L`):** reaches **76.2 F1 / 91.6% accuracy
  per-track** (**77.9 F1 / 92.6% accuracy with `clip_pool`**) at **2.15 ms/track** on Apple MPS (`464 tracks/s`) and
  **52.8 ms/track** on 4-thread CPU via ONNX Runtime — improving over the production baseline on **15 of 18 classes**
  (and surpassing the 304M `v8_L` teacher on `kiwi` 90.7, `weka` 42.9, `chicken` 82.9, `hedgehog` 81.4, and `wallaby` 82.9).
- **Raspberry Pi edge model (`convnext-atto`, 2.12M params, 8.6 MB ONNX FP32 / 2.4 MB INT8, 143× smaller than `v8_L`):**
  reaches **74.3 F1 / 90.5% accuracy per-track** (**76.7 F1 / 91.7% accuracy with `clip_pool`**) on 403k clean labelled
  tracks at **9.5 ms/track** on 4-thread CPU (~105 tracks/s); adding 171k unlabelled tracks shifts toward common-class
  accuracy (`90.7%` / `91.9%` Acc, `84.4` / `86.9` PF2050 F1) while diluting rare-class macro F1 under uniform shuffling
  (full ablation in [docs/results.md](docs/results.md)).
- **CPTV `bit_width == 16` endianness fix (PR #115):** `tvac.data.cptv.CPTVReader` auto-detects little-endian `<i2`
  16-bit delta frames emitted by late-2024/2025 TC2 camera firmware (`2,955` of `38,308` test tracks, 7.7%), lifting
  accuracy on those tracks from 80.3% → 93.4% (+1.8 18-class Macro F1 overall with zero retraining).
- **Single-camera `penguin` label noise (`site 2014`):** `v8_L` catches **50/52 (`96.2%` recall)** of true penguins;
  **286 of 292 (`98.0%`)** false-positive penguin calls come from one camera (`site 2014`, all tagged generically as
  `bird`), affecting both `v8_L` and Cacophony's production model identically.

Full per-class tables, earlier LILA v2–v7 benchmarks (`v7_s0`: **85.2 P / 84.1 R / 83.9 F1** on 15,034 held-out
tracks), and 95% camera-bootstrap intervals are in [docs/results.md](docs/results.md) and
[MODEL_CARD.md](MODEL_CARD.md).

## How it works

TVAC v8 decodes raw radiometric `.cptv` / `.hdf5` frames directly (never contrast-stretched MP4s) and passes each track
through a fine-tuned V-JEPA 2.1 ViT-L teacher — then distills soft teacher logits over all 573,726 labelled and
unlabelled tracks into compact ConvNeXt 2.5D edge/server students:

```text
raw .cptv / .hdf5 clip (uint16 thermals + track boxes; auto-endianness bw16 decoder)
  │  3-channel track tube: fixed ΔT, track-stretched ΔT, warmth above clip background
  │  48 px view, 32 px minimum window (--min-window 32), 32 frames per track
  ▼
V-JEPA 2.1 ViT-L teacher (304M, 24 blocks + patch stem fine-tuned, LLRD 0.85)
  │  1,216 foveated video tokens (centre 6×6 unpooled, outer border 2×2 pooled)
  ├────────────────────────────────────────────────────────────────────────────────┐
  ▼                                                                                │
attentive head ◄── 1 physics token (76 zero-leakage motion, heat, blob features)  ─┘
  │  19-class balanced posteriors (Cacophony 18 + insect)
  ├──► optional same-clip pooling (clip_pool) → Bayes prior dial τ ∈ [0, 1]
  └──► teacher-to-edge distillation (403k / 573k) → convnext-atto (2.12M Pi) / convnext-nano (9.16M)
```

- **Radiometry:** FLIR Lepton 3.5 frames are centi-kelvin; Lepton 3 frames are raw counts scaled at 49.5 counts/K.
- **Zero-leakage inputs:** GPS coordinates (`lat`/`lng`), calendar `month`, `ambient_c`, and third-party YOLO tracks
  are intentionally omitted so models generalise safely to novel biosecurity incursion sites.
- **Inference prior dial (`τ`):** `LogitAdjustedLoss` outputs class-balanced posteriors (`τ = 0.0`, ideal for
  biosecurity alert / rare-species recall); rescaling by training priors (`τ = 1.0`, exact Bayes' rule) restores
  real-world priors for ecological census F1 and accuracy with zero test-set tuning.
- **Attention-guided tracking repair:** `tvac.models.attention` (`snap_to_thermal_blob`, `iterative_refine`) uses the
  teacher's spatial attention + warm connected-component snapping to recover animals when the upstream tracker latches
  onto a tail, paw, or background drift.

## Quick Start (Run Locally)

Three ways to run TVAC v8.1 on your own machine (no cloud account required):

### 1. Zero-install in-browser demo
Open the [live in-browser ONNX Web demo](https://tonzowonzo.github.io/TVAC/demo.html) (or the
[Hugging Face Static Space](https://huggingface.co/spaces/tonzowonzo/TVAC)) to test 6 real unseen-camera examples in
one click, or drop your own `.cptv` + `.txt` clip pair — inference runs 100% locally in WebAssembly.

### 2. Raspberry Pi / CPU-only ONNX (zero PyTorch)
Download the standalone ONNX student (`student_atto_pi/model.onnx` — 8.7 MB, 9.5 ms/track on 4-thread CPU; or
`student_nano/model.onnx` — 36 MB, 52.8 ms/track) directly from
[Hugging Face (`tonzowonzo/TVAC`)](https://huggingface.co/tonzowonzo/TVAC):

```bash
pip install onnxruntime numpy huggingface_hub
hf download tonzowonzo/TVAC --revision v0.8.1 \
  config.json student_atto_pi/model.onnx student_atto_pi/pi_infer.py --local-dir tvac_pi
python tvac_pi/student_atto_pi/pi_infer.py \
  --model tvac_pi/student_atto_pi/model.onnx --config tvac_pi/config.json --tau 1.0
```

### 3. Full repo CLI (CUDA, Apple MPS, or CPU)
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). `tvac classify` auto-selects CUDA → Apple MPS → CPU
(override with `--device cpu|mps|cuda`) and automatically downloads & caches `hf://` weights on first run:

```bash
git clone --recurse-submodules https://github.com/tonzowonzo/TVAC.git
cd TVAC
uv sync

# Classify a raw .cptv (paired with .txt) or .hdf5 clip directly from Hugging Face weights
uv run tvac classify \
  --checkpoint hf://tonzowonzo/TVAC@v0.8.2/teacher_v8_L/model.safetensors \
  --cross-track hf://tonzowonzo/TVAC@v0.8.2/cross_track/model.safetensors \
  clip.cptv --device cpu

# Run linters, type checks, and fast unit tests (no dataset required)
make lint typecheck test
```

The V-JEPA 2.1 model code lives in the pinned submodule `third_party/vjepa2`; for training from scratch, pretrained
ViT-L weights (`vjepa2_1_vitl_dist_vitG_384.pt`) download to the torch hub cache on first use (24 GB+ NVIDIA GPU
recommended for `v8_L`, Ampere+ GPU for BF16 student distillation).

### Evaluation, benchmarking & ONNX export

```bash
# Evaluate predictions on cacophony-test (with Bayes prior τ=1.0 and optional clip pooling)
uv run python scripts/evaluate_v8.py \
  --tracks runs/v8_L/tracks.parquet --run runs/v8_L --out runs/v8_L/eval_v8 \
  --prior-tau 1.0 --prior-tracks runs/v8_L/tracks.parquet --clip-beta 1.0

# Benchmark latency & export to ONNX
uv run tvac benchmark --checkpoint runs/v8_L/ft2.pt --batch-sizes 1 8 16
uv run tvac export-onnx --checkpoint runs/v8_L/ft2.pt --out tvac_v8.onnx
```

### Data & cloud training

- Public LILA dataset (~600 GB): `scripts/download_lila.sh` fetches and unpacks metadata, splits, and raw HDF5 clips
  into `data/` (git-ignored).
- Full reproduction commands and cloud GPU pod workflows (with optional Cloudflare R2 backup and auto-shutdown):
  [docs/reproduce.md](docs/reproduce.md), [docs/cloud_run.md](docs/cloud_run.md), and [docs/v8_plan.md](docs/v8_plan.md).

## Layout

| path | contents |
|---|---|
| `tvac.data` | `.cptv` (auto-endianness) & HDF5 clip readers, LILA metadata, v3 track tubes, 19-class mapping, splits |
| `tvac.features` | 76-feature zero-leakage track motion, blob, heat, and sensor physics token |
| `tvac.models` | V-JEPA 2.1 loading, foveated attentive head, ConvNeXt 2.5D students, attention bbox repair, training/export |
| `tvac.fusion` | prior correction (`τ`), same-clip pooling (`clip_pool`), visit smoothing |
| `tvac.evaluation` | balanced accuracy, macro P/R/F1, camera-unit bootstrap, clip/visit scoring |
| `tvac.labels` | track repair, label transfer, provenance ledger ([docs/labels.md](docs/labels.md)) |
| `tvac.cli` | unified `tvac` CLI (`classify`, `benchmark`, `export-onnx`) |
| `scripts/` | end-to-end v8/v7 pipeline (`prepare_cptv.py`, `train.py`, `dump_teacher_logits.py`, `distill.py`, `evaluate_v8.py`, `run_cloud_v8.sh`, `r2_sync.sh`) |
| `docs/` | project page (`index.html`), full results (`results.md`), experiment log (`experiments.md`), v8 plan & guides |
| `MODEL_CARD.md` | TVAC v8 & v7 model card, limitations, and weights access |

## Status

- **TVAC v8.1 (`v0.8.1`):** All three deployment tiers — `v8_L` (304M ViT-L teacher), `convnext-nano` (9.16M server
  student), and `convnext-atto` (2.12M Raspberry Pi student, plus labelled-only vs semi-supervised ablation) — are
  trained on 100%-clean decoded `.cptv` tracks, benchmarked on all 38,308 official unseen-camera test tracks, and
  published on the [project page](https://tonzowonzo.github.io/TVAC/) and [docs/results.md](docs/results.md).
- **Hugging Face & Demo:** Weights (`v0.8.1`, FP16 `safetensors` + ONNX FP32/INT8 + `pi_infer.py`) are hosted at
  [`tonzowonzo/TVAC`](https://huggingface.co/tonzowonzo/TVAC) alongside the 100% client-side
  [in-browser ONNX Web demo](https://tonzowonzo.github.io/TVAC/demo.html).
- **Next (TVAC v9):** Standalone raw-`.cptv` multi-animal thermal detector & tracker (removing upstream tracker dependency).
- **History & parity:** `tests/test_parity.py` continues to pin the published `v2`/`B` scores and v1 label ledger; see
  [CHANGELOG.md](CHANGELOG.md) for version milestones.

## Citation

If you use TVAC in your work, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{tvac,
  title   = {TVAC: Thermal Video Animal Classifier},
  author  = {Iles, Tim},
  year    = {2026},
  version = {0.8.2},
  url     = {https://github.com/tonzowonzo/TVAC}
}
```

## Licence & Attribution

- **Code:** MIT ([LICENSE](LICENSE), Tim Iles).
- **Backbone:** Meta V-JEPA 2.1 (MIT, [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)).
- **Data & derived weights:** Thermal archive courtesy of [The Cacophony Project](https://cacophony.org.nz) (CC BY-SA
  4.0 attribution for v8 derived tables and weights; public LILA metadata tags in `labels/` under CDLA-Permissive-1.0,
  see [labels/README.md](labels/README.md)).
