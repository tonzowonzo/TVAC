# TVAC

[![Project page](https://img.shields.io/badge/project-page-1d63b8)](https://tonzowonzo.github.io/TVAC/)
[![Results](https://img.shields.io/badge/results-held--out%20half-22683c)](docs/results.md)
[![Dataset](https://img.shields.io/badge/data-LILA%20NZ%20thermal-eb6834)](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/)
[![Backbone](https://img.shields.io/badge/backbone-V--JEPA%202.1-6a4c93)](https://github.com/facebookresearch/vjepa2)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](#setup)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-lightgrey)](LICENSE)
[![Lint](https://github.com/tonzowonzo/TVAC/actions/workflows/lint.yml/badge.svg)](https://github.com/tonzowonzo/TVAC/actions/workflows/lint.yml)
[![Test](https://github.com/tonzowonzo/TVAC/actions/workflows/test.yml/badge.svg)](https://github.com/tonzowonzo/TVAC/actions/workflows/test.yml)

**Thermal Video Animal Classifier**: species classification of New Zealand thermal wildlife video with a fine-tuned
[V-JEPA 2.1](https://github.com/facebookresearch/vjepa2) video encoder.

TVAC classifies the tracked animals in the [Cacophony Project](https://cacophony.org.nz)'s thermal camera clips,
published on LILA as
[New Zealand Wildlife Thermal Imaging](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/)
(121k clips, 160×120 px, 9 fps, ~470 sites). It also audits and repairs the dataset's track labels, with a ledger
that records every label change and the reason for it.

The [project page](https://tonzowonzo.github.io/TVAC/) ([docs/index.html](docs/index.html)) has the headline results
and animated examples of what the model sees.

## Results

Cacophony's official test split, 16 classes, mean per-class recall against Cacophony's own (HDF5) tags:

| model | mean recall |
|---|---|
| Cacophony's published classifier | 71.1 |
| Cacophony, best case (abstentions removed) | 75.5 |
| TVAC v2 (trained on tracks in both splits' train sets) | 76.2 |
| TVAC B (trained on Cacophony's full train split) | 81.6 |
| **TVAC kiwi-fix (B's training split, trained on the HDF5 tags)** | **82.6** |

Insect calls count as false-positive (Cacophony's table has no insect class), and post-processing, including a
confidence gate, is tuned on validation only. TVAC kiwi-fix beats Cacophony on 14 of 16 classes and still loses on
false-positive (91.5 vs 97) and rodent (85.3 vs 87). The false-positive gap is mostly tracking and labelling convention
rather than model error; see [docs/labels.md](docs/labels.md). On our harder site-disjoint split (half of all sites
unseen in training), v2 scores 73.6. The first published numbers (77.2 and 81.7) used LILA's metadata labels, which hide
308 test kiwi as bird; full numbers, intervals, the protocol history and caveats are in
[docs/results.md](docs/results.md).

**TVAC v7** (32 px minimum crop window, foveated 1,216-token pooling, single seed `s0`; trained on the same split and
three-channel inputs as v6) is tuned on one half of the test split (halves assigned by camera group) and scored on
the other:

| held-out half, mean recall | all (15,034 tracks) | Lepton 3.5 | Lepton 3 |
|---|---|---|---|
| Cacophony server-v1.2 (their current server model, run here) | 63.1 | 79.9 | 49.9 |
| Cacophony server-v1.2, argmax | 71.6 | **86.9** | 58.5 |
| Cacophony pi-v1.1 (their camera model, run here) | 70.5 | 78.2 | 65.8 |
| Cacophony pi-v1.1, argmax | 75.0 | 82.1 | 70.5 |
| TVAC kiwi-fix | 81.3 | 82.6 | 83.6 |
| TVAC v6 | 83.8 | 84.1 | 85.5 |
| TVAC v7, F1-tuned (`--objective f1`, no demote) | 84.1 | 84.0 | 86.1 |
| **TVAC v7** (recall-tuned, `demote 0.8`) | **85.0** | 84.2 | **87.8** |

The sensor columns average the 14 classes with at least 10 held-out tracks on that sensor. Two operating points come
from the same `v7_s0` model via `evaluate.py`: recall-tuned (`demote 0.8` on wallaby and penguin; 84.5 / 85.4 / 86.1
without demotion) and F1-tuned (`--objective f1 --no-demote`), which lets the prior knob go negative (`τ = −1.0`) to
undo the logit-adjusted prior boost on uncertain tracks without any class-specific demotion rule. With
`--objective f1`, v7 reaches **83.9** macro-F1 overall (85.2 macro precision, **83.5** Lepton 3.5 F1, **86.6**
Lepton 3 F1; `+1.9 [+0.4, +4.8]` F1 over recall-tuned v7's 82.0), passing `server-v1.2` as deployed on overall
precision (85.2 against 84.9) at 21 points higher recall (84.1 against 63.1). On Lepton 3.5, the sensor
server-v1.2 is built for, server-v1.2's argmax leads in recall (+2.7 against recall-tuned v7, +2.9 against
F1-tuned v7) and F1 (87.2 against 83.5; neither established), mostly on deer (`n=130` training tracks) and unseen
location-less cameras; on named sites F1-tuned v7 leads (`92.1` track F1, `92.6` clip F1 on Lepton 3.5). Their
camera model pi-v1.1 trails on every sensor, and their yolo-v1.0 detector, scored on its own coarse classes, is well
behind overall (90.2 for v7 and 88.7 for v6 against 62.2). The details, precision, protocol comparisons and intervals
are in [docs/results.md](docs/results.md#held-out-half-of-the-cacophony-split) and
[its section on their other models](docs/results.md#cacophonys-other-released-models-pi-v11-and-yolo-v10).

## How it works

This is the pipeline of v2, B and kiwi-fix. v6 changes the model: three-channel inputs, the whole encoder and patch
embedding fine-tuned, a logit-adjusted loss, and the track's physics as a head token instead of the LightGBM model.
v7 keeps v6's recipe and lowers the minimum crop window from 48 px to 32 px for small or distant tracks while
keeping the centre 6×6 patch tokens unpooled (1,216 foveated video tokens instead of 784); post-processing is tuned on
the dev half ([docs/results.md](docs/results.md#models)).

```
raw HDF5 clip (uint16 thermals + Cacophony's track boxes)
  │  ΔT crops: frame-median-subtracted temperature on a fixed [-2, 14] K scale, 48 px, 32 frames per track
  ▼
V-JEPA 2.1 ViT-B, top 8 blocks fine-tuned ──► full-token attentive head ──► 17-class log-probs ─┐
track physics (speed, size, heat, gait) ──► LightGBM ──────────────────────────────────────────┤
                                                                                               ▼
     late fusion → clip pooling → visit smoothing (±5 min) → one-knob prior correction; a confident track keeps its call
```

- **Inputs** are the raw radiometric HDF5 frames, not the MP4s. Lepton 3.5 frames are centi-kelvin. Lepton 3 frames
  are raw counts, scaled at 49.5 counts per kelvin.
- **Classes** follow Cacophony's own label mapping: their 16 classes (bird, cat, deer, dog, false-positive, hedgehog,
  human, kiwi, leporidae, mustelid, penguin, possum, rodent, sheep, vehicle, wallaby) plus insect.
- **Fine-tuning** is a linear probe followed by a fine-tune (LP-FT), with layer-wise LR decay 0.75, EMA weights and
  a sampler weighted towards rare classes and sites (1/√count). It runs one epoch at a time and continues only while
  validation improves.
- **Labels** are repaired without using the labels themselves (heat change-point splits, fragment merges), then
  transferred back onto the repaired tracks by rule. Ledger v2 only turns a hot Cacophony false-positive into an
  animal when full-frame V-JEPA agrees there is an animal in the box (869 relabels instead of 6,294; tuned and
  checked on 119 manually reviewed tracks). [docs/labels.md](docs/labels.md) describes the rules and the provenance ledger. The
  models are trained on Cacophony's tags (v2 and B on the LILA metadata; kiwi-fix, v6 and v7 on the HDF5 tags), not the ledger.

[docs/experiments.md](docs/experiments.md) is the log of what was tried and what did and didn't help.

## Setup

Training needs Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (developed on a 24 GB RTX
3090). Without CUDA the scripts run on Apple's MPS (macOS 14+) when available, else the CPU (`--device` overrides
either): enough for smoke runs on a few tracks, not for training. On macOS, LightGBM (the physics model) also needs
`brew install libomp`.

```bash
git clone --recurse-submodules git@github.com:tonzowonzo/TVAC.git
cd TVAC
uv sync
```

Run the linters and tests with:

```bash
make lint test typecheck
```

### Quick inference, benchmarking & export

Score a raw HDF5 clip directly (local checkpoint or private `r2:` URI; see [MODEL_CARD.md](MODEL_CARD.md)):

```bash
uv run tvac classify --checkpoint runs/v7_s0/ft2.pt clip.hdf5
uv run tvac benchmark --checkpoint runs/v7_s0/ft2.pt --batch-sizes 1 8 16
uv run tvac export-onnx --checkpoint runs/v7_s0/ft2.pt --out tvac_v7.onnx
```

Tests that need the dataset are skipped unless `TVAC_DATA` points at it (default `data/`); parity tests against the
published predictions and ledger also need `TVAC_RUNS`. The V-JEPA 2 model code is the pinned submodule
`third_party/vjepa2`; the ViT-B checkpoint (`vjepa2_1_vitb_dist_vitG_384.pt`) downloads to the torch hub cache on
first use.

### Data

| what | source | size |
|---|---|---|
| clip metadata + MP4s | [LILA dataset page](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/) | 36 GB zip |
| official train/val/test split | `new-zealand-wildlife-thermal-imaging-splits.zip` on the same page | 1 MB |
| raw HDF5 clips | `https://storage.googleapis.com/public-datasets-lila/nz-thermal/hdf/<clip_id>.hdf5` | ~560 GB |

Everything goes under `data/`, which is git-ignored. `scripts/download_hdf5.sh` fetches the HDF5 clips;
[docs/reproduce.md](docs/reproduce.md) walks through the whole pipeline.

## Layout

| package | contents |
|---|---|
| `tvac.data` | LILA metadata, HDF5 track reading, class mapping, splits |
| `tvac.features` | track physics and blob features |
| `tvac.models` | V-JEPA 2.1 loading, attentive head, fine-tuning, inference |
| `tvac.fusion` | late fusion, prior correction, clip and visit pooling |
| `tvac.evaluation` | balanced accuracy, site bootstrap, Cacophony comparison |
| `tvac.labels` | track repair, label transfer, provenance ledger |
| `tvac.tracking` | full-frame V-JEPA features per track box, animal-ness probe |
| `tvac.tools` | review galleries and the local vote server |
| `scripts/` | end-to-end runs: download, prepare, train, predict, evaluate, full-frame features, ledger |
| `docs/` | results, label rules and ledger, experiment log, reproduction guide |

## Status

Ported from the research workspace with tests against the published outputs: track table and splits, physics
features, fusion scores (`tests/test_parity.py`) and the v1 label ledger reproduce exactly, and full-frame features to
float precision (cosine ≥ 0.999 on the checked clips).
Ledger v2 is built; retraining on its labels did not beat the original labels, so models keep training on Cacophony's
tags (see [docs/experiments.md](docs/experiments.md), sections 7–9, and its open threads).

## Acknowledgements

Data: The Cacophony Project, via [LILA BC](https://lila.science). Backbone: Meta's V-JEPA 2.1 (MIT licence). The
dataset is distributed under its own licence; see the LILA page.

## Citation

If you use TVAC in your work, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{tvac,
  title   = {TVAC: Thermal Video Animal Classifier},
  author  = {tonzowonzo},
  year    = {2026},
  version = {0.7.0},
  url     = {https://github.com/tonzowonzo/TVAC}
}
```

## Licence

Code: MIT, see [LICENSE](LICENSE). The tag file in `labels/` is data from the LILA dataset, published under the
Community Data License Agreement – Permissive 1.0; see [labels/README.md](labels/README.md).
