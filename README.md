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
| **TVAC v7** | **85.0** | 84.2 | **87.8** |

The sensor columns average the 14 classes with at least 10 held-out tracks on that sensor. TVAC v7 uses
`evaluate.py`'s dev-tuned rare-class demotion (`demote 0.8` on wallaby and penguin); without demotion, v7 scores
84.5 overall (85.4 on Lepton 3.5, 86.1 on Lepton 3), while v6 with `demote 0.8` scores 83.9 (81.8 macro-F1). On
Lepton 3.5, the sensor server-v1.2 is built for, server-v1.2's argmax leads v7 by 2.7 points and v6 by 2.8 (neither
established), mostly on deer, hedgehog and dog at location-less cameras; on the classes both Lepton 3.5 subsets
share, TVAC leads at named sites. On macro-F1, which also counts false calls, v7 reaches **82.0** overall (81.8 on
Lepton 3.5, **86.2** on Lepton 3; 78.9 / 79.4 / 84.5 without demotion), ahead of v6 (80.0 without demotion, 81.8
with) and server-v1.2's argmax (71.5 overall, 56.0 on Lepton 3), though behind server-v1.2's argmax on Lepton 3.5
(87.2, not established): aiming at mean recall, TVAC still over-calls kiwi and (before demotion) wallaby and
penguin. Their camera model pi-v1.1 trails on every sensor (+2.0 [+1.1, +8.6] on Lepton 3.5 for v6 against its argmax,
+5.9 [+5.1, +12.8] as deployed; v7 is at 84.2), and their yolo-v1.0 tracking detector, scored as a classifier on its
own coarse classes, is well behind overall (90.2 for v7 and 88.7 for v6 vs 62.2). The details, precision, protocol
comparisons and intervals are in
[docs/results.md](docs/results.md#held-out-half-of-the-cacophony-split) and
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
  models are trained on Cacophony's tags (v2 and B on the LILA metadata, kiwi-fix on the HDF5 tags), not the ledger.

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
uv run ruff check && uv run ruff format --check && uv run pytest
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

## Licence

Code: MIT, see [LICENSE](LICENSE). The tag file in `labels/` is data from the LILA dataset, published under the
Community Data License Agreement – Permissive 1.0; see [labels/README.md](labels/README.md).
