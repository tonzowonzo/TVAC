# Model Card: TVAC v7

**TVAC (Thermal Video Animal Classifier)** classifies tracked animals in raw
radiometric thermal clips from [The Cacophony Project](https://cacophony.org.nz)
(New Zealand wildlife monitoring cameras).

## Model Details

- **Architecture:** Meta V-JEPA 2.1 ViT-B video encoder (all 12 transformer
  blocks + patch embedding fine-tuned with layer-wise LR decay 0.85) paired
  with a 1,216-token foveated attentive head (`--pool foveated`) and a
  71-feature physics token (`tvac.features.physics.TOKEN_COLUMNS`).
- **Inputs:** 32-frame 3-channel 48×48 px track tubes (`--inputs v3`,
  `--min-window 32`) cut from raw HDF5 frames (fixed-scale ΔT, per-track
  stretched ΔT, and warmth above clip background) plus track motion/heat
  physics features.
- **Outputs:** 17 classes — Cacophony's 16 species/categories (`bird`, `cat`,
  `deer`, `dog`, `false-positive`, `hedgehog`, `human`, `kiwi`, `leporidae`,
  `mustelid`, `penguin`, `possum`, `rodent`, `sheep`, `vehicle`, `wallaby`)
  plus `insect` (folded into `false-positive` under Cacophony's 16-class
  scoring protocol).
- **Training recipe:** Linear probe (1 epoch) + 2 fine-tuning epochs on one
  cosine schedule (`--keep-tokens 0.5` in `ft1`, `1.0` in `ft2`), logit-adjusted
  loss with label smoothing 0.1, EMA weights.
- **Post-processing:** Clip pooling, ±5 min visit smoothing, confidence gate
  (`trust = 0.8`), and prior knob `τ` tuned on the `cacophony-dev` half:
  - **F1-tuned (default):** `evaluate.py --objective f1 --no-demote` (`τ = -1.0`).
  - **Recall-tuned:** `evaluate.py --objective recall` (`τ = 0.4`, `demote = 0.8`
    on wallaby and penguin).
- **Licence:** TVAC code is MIT ([LICENSE](LICENSE)). The upstream V-JEPA 2.1
  backbone is MIT ([facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)).
  The training dataset is distributed under its own licence on
  [LILA BC](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/).

## Intended Use

- **Primary use:** Offline or server-side species classification of tracked
  animals in Cacophony thermal HDF5 clips (Lepton 3 and Lepton 3.5 sensors,
  160×120 px, ~9 fps).
- **Out of scope:** Uncalibrated RGB/IR cameras, non-NZ fauna outside the 17
  trained classes, or safety-critical human detection without human review.

## Evaluation Results (Held-out Half, 15,034 Tracks / 14,739 Non-Insect)

Single-seed `v7_s0` (`ft2`), 16 classes overall and 14 classes (≥ 10 tracks)
per sensor, with 95% camera-unit bootstrap intervals (see
[docs/results.md](docs/results.md) for full tables and caveats):

| Operating point | All (P / R / F1) | Lepton 3.5 (P / R / F1) | Lepton 3 (P / R / F1) |
|---|---|---|---|
| **TVAC v7 (`--objective f1`, no demote)** | **85.2 / 84.1 / 83.9** | **85.9 / 84.0 / 83.5** | **89.2 / 86.1 / 86.6** |
| TVAC v7 (recall-tuned, `demote 0.8`) | 80.1 / **85.0** / 82.0 | 80.3 / 84.2 / 81.8 | 86.0 / **87.8** / 86.2 |
| Cacophony `server-v1.2` (top class) | 77.9 / 71.6 / 71.5 | 87.8 / 86.9 / **87.2** | 66.5 / 58.5 / 56.0 |

## Known Limitations & Biases

- **Deer and sheep:** Few training tracks (130 deer); held-out recall is ~42–45%
  on deer and ~31–37% on sheep, mostly confused with each other.
- **Penguin concentration:** 803 of 844 dataset penguin tracks come from a
  single site, so close passes at new sites remain hard.
- **Location-less Lepton 3.5 cameras:** ~80% of held-out tracks have `site = 0`
  (no location), and 58 of 76 location-less clip-ID batches span both dev and
  held-out halves.
- **Sensor assumptions:** Radiometric scaling assumes FLIR Lepton 3.5
  (centi-kelvin) or Lepton 3 (49.5 counts/K) at 160×120 px.

## Weights Access (Private)

Checkpoints are currently stored privately in Cloudflare R2 (not publicly
released yet). With `.env.cloud` configured, `tvac classify` can load a private
checkpoint directly:

```bash
uv run tvac classify --checkpoint r2:runs/v7_s0/ft2.pt clip.hdf5
```
