# TVAC

[![Project page](https://img.shields.io/badge/project-page-1d63b8)](https://tonzowonzo.github.io/TVAC/)
[![Model Card](https://img.shields.io/badge/model-card-4c72b0)](MODEL_CARD.md)
[![Results](https://img.shields.io/badge/results-held--out%20half-22683c)](docs/results.md)
[![Dataset](https://img.shields.io/badge/data-LILA%20NZ%20thermal-eb6834)](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/)
[![Backbone](https://img.shields.io/badge/backbone-V--JEPA%202.1-6a4c93)](https://github.com/facebookresearch/vjepa2)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](#setup)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-lightgrey)](LICENSE)
[![Lint](https://github.com/tonzowonzo/TVAC/actions/workflows/lint.yml/badge.svg)](https://github.com/tonzowonzo/TVAC/actions/workflows/lint.yml)
[![Test](https://github.com/tonzowonzo/TVAC/actions/workflows/test.yml/badge.svg)](https://github.com/tonzowonzo/TVAC/actions/workflows/test.yml)

**Thermal Video Animal Classifier**: species classification of New Zealand thermal wildlife video with a fine-tuned
[V-JEPA 2.1](https://github.com/facebookresearch/vjepa2) video encoder.

TVAC classifies the tracked animals in [The Cacophony Project](https://cacophony.org.nz)'s raw radiometric thermal
camera clips, published on LILA as
[New Zealand Wildlife Thermal Imaging](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/)
(121k clips, 160×120 px, 9 fps, ~470 sites). It also audits and repairs the dataset's track labels, with a provenance
ledger recording every label change and the reason for it.

The [project page](https://tonzowonzo.github.io/TVAC/) ([docs/index.html](docs/index.html)) has the full interactive
summary, per-species benchmark, and animated attention-guided tracking repair examples for TVAC v8.

## Results

### TVAC v8 (2017–2026 Cacophony archive, 18 classes, 38,308 official test tracks)

Trained on The Cacophony Project's expanded **288,281-clip** `.cptv` archive (**663,375** tracks: `403,051` human-labelled
+ `170,675` unlabelled train, strictly excluding every clip overlapping `test-tracks.json` or LILA held-out splits).
Core models are **location-agnostic** (no GPS/lat-lng) and **YOLO-free** for biosecurity incursion safety.
All v8 numbers below are **pure per-track** with untuned Bayes training-prior rescaling (`τ = 1.0`) — before clip
pooling or ±5 min visit smoothing:

| Model | Context | Params | 18-cls P / R / **F1** | **16-cls F1** | **PF2050 Predators F1** | **Overall Acc** | Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| **TVAC `v8_L` (`ft2`)** | Per-track | 304M | 81.2 / 81.2 / **78.0** | **80.7** | **88.8** (+11.9) | **92.3%** | Cloud / GPU |
| **TVAC `v8_L` (`ft2`)** | **+ `clip_pool`** | 304M | 81.1 / **84.2** / **80.0** | **81.6** | **90.8** (+13.9) | **93.3%** | Cloud / GPU |
| **TVAC `v8_L` + 0.2·`atto`** | **+ `clip_pool`** | 306M | **83.2** / 83.5 / **80.6** | **82.3** | **91.1** (+14.2) | **93.6%** | Cloud / GPU |
| **TVAC `v8` `convnext-nano` ($T=32$)** | *TBD* | 9.15M | *training Sunday* | *TBD* | *TBD* | *TBD* | Server GPU/CPU |
| **TVAC `v8` `convnext-atto` ($T=16$)** | Per-track | **2.12M** | 77.0 / 75.1 / **72.5** | **74.4** | **84.3** (+7.4) | **90.4%** | **0.42 ms** MPS / **9.5 ms** ONNX CPU |
| **TVAC `v8` `convnext-atto` ($T=16$)** | **+ `clip_pool`** | **2.12M** | 78.1 / **78.4** / **74.6** | **76.0** | **87.1** (+10.2) | **91.7%** | **0.42 ms** MPS / **9.5 ms** ONNX CPU |
| Cacophony Prod (CM ref, 39,117) | Per-track | Server | ≤76.8 / 75.7 / ≤71.5 | ≤73.1 | 76.9 | 88.0% | Server |

- **Predator Free 2050 core predators** (`mustelid`, `rodent`, `possum`, `cat`, `hedgehog` — 14,181 unseen test tracks):
  `v8_L` reaches **88.8 Macro F1 per-track (+11.9 over Prod)** and **90.8 with `clip_pool` (+13.9)**, led by
  **`mustelid` 94.6 F1 / 92.8% Recall** across 2,649 unseen mustelids (+17.3 F1, cutting missed stoats/weasels by ~5×),
  **`hedgehog` 80.8 (+18.8)**, **`cat` 87.6 (+12.6)**, **`possum` 87.3 (+5.6)**, and **`rodent` 93.9 (+5.3)**.
- **Raspberry Pi edge model (`convnext-atto`, 2.12M params, 8.6 MB ONNX FP32 / 2.4 MB INT8, 143× smaller than `v8_L`):**
  distilled over all **573,726** labelled + unlabelled tracks, reaches **72.5 18-class F1 / 90.4% accuracy per-track**
  (**74.6 F1 / 91.7% accuracy with `clip_pool`**) and **84.3 PF2050 F1** (`mustelid` 92.0 F1, +14.7) at **9.5 ms/track**
  on 4-thread CPU.
- **CPTV `bit_width == 16` endianness fix (PR #115):** `tvac.data.cptv.CPTVReader` auto-detects little-endian `<i2`
  16-bit delta frames emitted by late-2024/2025 TC2 camera firmware (`2,955` of `38,308` test tracks, 7.7%), lifting
  accuracy on those tracks from 80.3% → 93.4% (+1.8 18-class Macro F1 overall with zero retraining).
- **Single-camera `penguin` label noise (`site 2014`):** `v8_L` catches **50/52 (`96.2%` recall)** of true penguins;
  **286 of 292 (`98.0%`)** false-positive penguin calls come from a single camera (`site 2014`, all tagged generically
  as `bird`), affecting both `v8_L` and Cacophony's production model identically.

### TVAC v7 (LILA held-out half, 16 classes, 15,034 tracks)

Post-processing is tuned on the `cacophony-dev` half (halves split by camera group) and scored on the held-out half
(15,034 labelled tracks; 14,739 non-insect for precision/F1). Sensor columns average the 14 classes with at least 10
held-out tracks on that sensor.

| precision / recall / F1 | all | Lepton 3.5 | Lepton 3 |
|---|---:|---:|---:|
| **TVAC v7, F1-tuned (`--objective f1`, no demote)** | **85.2** / 84.1 / **83.9** | 85.9 / 84.0 / 83.5 | **89.2** / 86.1 / **86.6** |
| **TVAC v7, recall-tuned (`demote 0.8`)** | 80.1 / **85.0** / 82.0 | 80.3 / 84.2 / 81.8 | 86.0 / **87.8** / 86.2 |
| TVAC v6 (previous, no demote) | 78.3 / 83.8 / 80.0 | 81.5 / 84.1 / 80.5 | 84.6 / 85.5 / 83.8 |
| TVAC kiwi-fix (older) | 74.5 / 81.3 / 76.8 | 77.5 / 82.6 / 79.4 | 77.6 / 83.6 / 79.1 |
| Cacophony `server-v1.2`, as deployed | 84.9 / 63.1 / 69.0 | **93.4** / 79.9 / 85.7 | 69.9 / 49.9 / 52.7 |
| Cacophony `server-v1.2`, top class (argmax) | 77.9 / 71.6 / 71.5 | 87.8 / **86.9** / **87.2** | 66.5 / 58.5 / 56.0 |

![Held-out macro precision, mean recall and macro F1 with 95% camera-bootstrap intervals](docs/assets/scoreboard_precision_recall_f1.webp)

Two operating points come from the same single-seed `v7_s0` model via `scripts/evaluate.py`:

- **F1-tuned (`--objective f1 --no-demote`, default):** lets the prior knob go negative (`τ = −1.0`, `trust = 0.8`) to
  undo the logit-adjusted prior boost on uncertain tracks without class-specific demotion, adding **+1.9 [+0.4, +4.8]**
  track F1 (`82.0 → 83.9`) and **+2.8 [+0.4, +6.1]** clip F1 (`80.6 → 83.4`, 98.3% empty clips reported empty). Overall
  precision passes `server-v1.2` as deployed (`85.2` vs `84.9`) at 21 points higher recall (`84.1` vs `63.1`).
- **Recall-tuned (`--objective recall`, `demote 0.8`):** reaches **85.0** mean recall overall (`84.5` without demotion).
- **Sensor & site breakdown:** on Lepton 3.5, `server-v1.2` argmax leads in recall (`86.9` vs `84.2`) and F1 (`87.2` vs
  `83.5`; neither interval excludes 0), mostly on deer (`n = 130` training tracks) and unseen location-less cameras; on
  named Lepton 3.5 sites, F1-tuned v7 leads (`92.1` track F1, `92.6` clip F1). Cacophony's camera model `pi-v1.1`
  (70.5 / 78.2 / 65.8 deployed; 75.0 / 82.1 / 70.5 argmax) and `yolo-v1.0` detector (62.2 vs 90.2 for v7 on its coarse
  classes) trail on every sensor.

Full tables, 95% camera-bootstrap intervals, protocol history and caveats are in
[docs/results.md](docs/results.md) and [MODEL_CARD.md](MODEL_CARD.md).

### Earlier models (full Cacophony official test split, validation-tuned)

| model | mean recall (16 classes) |
|---|---:|
| Cacophony published classifier | 71.1 |
| Cacophony, best case (abstentions removed) | 75.5 |
| TVAC v2 (tracks in both splits' train sets) | 76.2 |
| TVAC B (Cacophony's full train split, LILA metadata labels) | 81.6 |
| **TVAC kiwi-fix (B's split, Cacophony HDF5 tags)** | **82.6** |

## How it works

TVAC v7 reads raw radiometric HDF5 frames directly (not the contrast-stretched MP4s) and passes each track through a
fine-tuned V-JEPA 2.1 ViT-B encoder plus an attentive head that fuses foveated video tokens with a 71-feature physics
token:

```text
raw HDF5 clip (uint16 thermals + Cacophony's track boxes)
  │  3-channel track tube: fixed ΔT, track-stretched ΔT, warmth above clip background
  │  48 px view, 32 px minimum window (--min-window 32), 32 frames per track
  ▼
V-JEPA 2.1 ViT-B (all 12 blocks + patch stem fine-tuned, layer-wise LR decay 0.85)
  │  1,216 foveated video tokens (centre 6×6 unpooled, outer border 2×2 pooled)
  ├──────────────────────────────────────────────────────────────────────────┐
  ▼                                                                          │
attentive head ◄── 1 physics token (71 motion, heat, blob & sensor features) ┘
  │  17-class log-probs (Cacophony's 16 classes + insect)
  ▼
clip pooling → visit smoothing (±5 min) → prior knob τ (confidence gate trust=0.8), tuned on cacophony-dev
```

- **Inputs:** Lepton 3.5 frames are centi-kelvin; Lepton 3 frames are raw counts scaled at 49.5 counts/K.
- **Classes:** Cacophony's 16 classes (`bird`, `cat`, `deer`, `dog`, `false-positive`, `hedgehog`, `human`, `kiwi`,
  `leporidae`, `mustelid`, `penguin`, `possum`, `rodent`, `sheep`, `vehicle`, `wallaby`) plus `insect` (folded into
  `false-positive` under Cacophony's 16-class protocol).
- **Training recipe (v6/v7):** 1-epoch linear probe (`lp1`) followed by 2 fine-tuning epochs (`ft1` with
  `--keep-tokens 0.5`, `ft2` with `--keep-tokens 1.0`) on one cosine schedule, logit-adjusted loss with label smoothing
  0.1, `1/√count` class×site sampler, EMA weights, and `torch.compile`. Earlier models (`v2`, `B`, `kiwi-fix`) used
  1-channel ΔT crops, top-8-block fine-tuning, and LightGBM late fusion.
- **Labels:** Track repair (heat change-point splits, fragment merges) and rule-based transfer are documented in
  [docs/labels.md](docs/labels.md). Models train on Cacophony's own human tags (`v2` and `B` on LILA metadata;
  `kiwi-fix`, `v6` and `v7` on raw HDF5 tags), not the repaired ledger.

[docs/experiments.md](docs/experiments.md) logs every ablation and what did or didn't help.

## Setup

Training needs Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (24 GB+ VRAM; `v7_s0` trains in
~4 hours on a single RTX 5090 / 3090 class GPU). Without CUDA, inference and tests run on Apple MPS (macOS 14+) or CPU
(`--device` overrides either). On macOS, LightGBM (used only by the legacy physics side model) requires
`brew install libomp`.

```bash
git clone --recurse-submodules git@github.com:tonzowonzo/TVAC.git
cd TVAC
uv sync
```

Run linters, type checks, and unit tests:

```bash
make lint test typecheck
```

Tests that need the full LILA dataset skip automatically unless `TVAC_DATA` points at it (default `data/`); parity tests
against published predictions also need `TVAC_RUNS`. The V-JEPA 2.1 model code is the pinned submodule
`third_party/vjepa2`; the ViT-B checkpoint (`vjepa2_1_vitb_dist_vitG_384.pt`) downloads to the torch hub cache on first
use.

### Quick inference, benchmarking & ONNX export

Score a raw HDF5 clip directly (local checkpoint or private `r2:` URI via `.env.cloud`; see [MODEL_CARD.md](MODEL_CARD.md)):

```bash
uv run tvac classify --checkpoint runs/v7_s0/ft2.pt --scores runs/v7_s0/ft2_scores.json clip.hdf5
uv run tvac benchmark --checkpoint runs/v7_s0/ft2.pt --batch-sizes 1 8 16
uv run tvac export-onnx --checkpoint runs/v7_s0/ft2.pt --out tvac_v7.onnx
```

### Data & cloud training

| what | source | size |
|---|---|---|
| clip metadata + MP4s | [LILA dataset page](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/) | 36 GB zip |
| official train/val/test split | `new-zealand-wildlife-thermal-imaging-splits.zip` on the same page | 1 MB |
| raw HDF5 clips | `https://storage.googleapis.com/public-datasets-lila/nz-thermal/hdf/<clip_id>.hdf5` | ~560 GB |

Everything lives under `data/` (git-ignored). `scripts/download_lila.sh` fetches and unpacks the full dataset over
anonymous HTTPS; [docs/reproduce.md](docs/reproduce.md) walks through every command, and
[docs/cloud_run.md](docs/cloud_run.md) covers one-shot GPU pod setup with optional Cloudflare R2 backup and
auto-shutdown.

## Layout

| path | contents |
|---|---|
| `tvac.data` | LILA metadata, HDF5 track reading, v3 track tubes, class mapping, splits |
| `tvac.features` | track motion, blob, heat and physics token features |
| `tvac.models` | V-JEPA 2.1 loading, foveated attentive head, edge students, training, inference, single-clip classify, ONNX/benchmark |
| `tvac.fusion` | late fusion, prior correction (`--objective f1` / `recall`), clip & visit pooling |
| `tvac.evaluation` | balanced accuracy, macro P/R/F1, camera-unit bootstrap, clip/visit scoring |
| `tvac.labels` | track repair, label transfer, provenance ledger |
| `tvac.tracking` | full-frame V-JEPA features per track box, animal-ness probe |
| `tvac.tools` | review galleries and local vote server |
| `tvac.cli` | unified `tvac` CLI (`classify`, `benchmark`, `export-onnx`) |
| `scripts/` | end-to-end pipeline: `download_lila.sh`, `build_tracks.py`, `prepare.py`, `train.py`, `predict.py`, `ensemble.py`, `evaluate.py`, `compare.py`, `make_figures.py`, `run_cloud_v7.sh`, `setup_cloud.sh`, `r2_sync.sh` |
| `docs/` | project page (`index.html`), results, experiment log, label ledger, reproduction & cloud guides |
| `MODEL_CARD.md` | TVAC v7 model card, limitations, and private weights access |

## Status

- **TVAC v7 (`v7_s0`, `v0.7.0`)** is trained, evaluated, and published across [docs/results.md](docs/results.md) and the
  [project page](https://tonzowonzo.github.io/TVAC/) with both F1-tuned (`85.2 P / 84.1 R / 83.9 F1`) and recall-tuned
  (`80.1 P / 85.0 R / 82.0 F1`) operating points.
- **Next:** Stage 2 (3-seed ensemble) and incorporating an expanded ~700 GB Cacophony thermal dataset drop.
- **Parity & history:** `tests/test_parity.py` continues to pin the original `v2`/`B` scores and v1 label ledger; see
  [CHANGELOG.md](CHANGELOG.md) for version milestones.

## Acknowledgements

Data: The Cacophony Project, via [LILA BC](https://lila.science). Backbone: Meta's V-JEPA 2.1 (MIT licence). The
dataset is distributed under its own licence; see the LILA page.

## Citation

If you use TVAC in your work, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{tvac,
  title   = {TVAC: Thermal Video Animal Classifier},
  author  = {Iles, Tim},
  year    = {2026},
  version = {0.7.0},
  url     = {https://github.com/tonzowonzo/TVAC}
}
```

## Licence

Code: MIT, see [LICENSE](LICENSE). The tag file in `labels/` is data from the LILA dataset, published under the
Community Data License Agreement – Permissive 1.0; see [labels/README.md](labels/README.md).
