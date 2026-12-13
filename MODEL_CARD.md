# Model Card: TVAC v8 & v7

**TVAC (Thermal Video Animal Classifier)** classifies tracked animals in raw
radiometric thermal clips from [The Cacophony Project](https://cacophony.org.nz)
(New Zealand wildlife monitoring cameras, FLIR Lepton 3 & 3.5 at 160×120 px, ~9 fps).

## Model Family (TVAC v8)

- **Teacher (`v8_L`, 304M params):** Meta V-JEPA 2.1 ViT-L (all 24 transformer
  blocks + patch stem fine-tuned with layer-wise LR decay 0.85, `--keep-tokens 0.5`
  in `ft1` and `0.95` in `ft2`), 1,216-token foveated attentive head (`--pool foveated`),
  and a **76-feature zero-leakage physics token** (`tvac.features.physics.V8_TOKEN_COLUMNS`).
- **Edge / Raspberry Pi Student (`v8` `convnext-atto`, 2.12M params, 8.6 MB ONNX FP32 / 2.4 MB INT8):**
  Pretrained `convnext_atto` backbone over $T=16$ frames + 76-feature physics token,
  semi-supervised distilled from cached `v8_L` soft logits over **573,726** training
  tracks (`403,051` labelled + `170,675` unlabelled). Runs at **0.42 ms/track** (MPS
  batched) and **9.5 ms/track** on 4-thread CPU via ONNX Runtime (**105 tracks/s**).
- **Server Student (`v8.1` `convnext-nano`, 9.16M params, $T=32$, ~35 MB ONNX FP32 / 10 MB INT8):**
  Pretrained `convnext_nano` backbone over $T=32$ frames + 76-feature physics token,
  distilled from 100%-clean `v8_L` soft logits. Runs at **2.15 ms/track** (MPS batched,
  464 tracks/s) and **52.8 ms/track** on 4-thread CPU via ONNX Runtime (18.9 tracks/s).
- **Inputs:** 32-frame 3-channel 48×48 px track tubes (`--inputs v3`, `--min-window 32`)
  decoded directly from raw `.cptv` / HDF5 frames (fixed-scale ΔT, per-track stretched
  ΔT, and warmth above clip background). GPS coordinates (`lat/lng`), `month`,
  `ambient_c`, and third-party `yolo_positions` are intentionally excluded.
- **Outputs:** 19 classes (`V8_CLASSES`: Cacophony's 18 production classes plus
  `insect`, folded into `false-positive` under 18-class and 16-class scoring;
  `chicken` and `weka` fold into `bird` under 16-class LILA scoring).
- **Inference Prior Dial (`τ`):** `LogitAdjustedLoss` outputs class-balanced
  posteriors (`τ = 0.0`, optimal for rare-species recall / biosecurity). Multiplying
  by training-set class frequencies (`τ = 1.0`, exact Bayes' rule, zero test tuning)
  restores real-world priors for overall accuracy and Macro F1.
- **Licensing & Attribution:** TVAC code is MIT ([LICENSE](LICENSE), Tim Iles).
  Upstream V-JEPA 2.1 is MIT ([facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)).
  Derived label tables and weights trained on The Cacophony Project's thermal archive
  carry **CC BY-SA 4.0** attribution to The Cacophony Project.

## Evaluation Results

### TVAC v8 on 2026 `cacophony-test` (38,308 Tracks, 140 Unseen Camera Units, 18 Classes)

Pure per-track evaluation with untuned Bayes training prior (`τ = 1.0`, zero clip/visit
smoothing; see [docs/results.md](docs/results.md) for full per-class tables):

| Model | Context | Params | 18-cls P / R / **F1** | **16-cls F1** | **PF2050 Predators F1** | **Overall Acc** |
|---|---|---:|---:|---:|---:|---:|
| **TVAC `v8.2` `v8_L` + 0.35·`nano`** | **+ Cross-Track (70K)** | 313M | 83.3 / **88.8** / **84.0** | **85.8** | **91.3** | **94.1%** |
| **TVAC `v8.2` `v8_L` (`ft2`)** | **+ Cross-Track (70K)** | 304M | **84.4** / 87.2 / **83.7** | **85.8** | **91.3** | **94.0%** |
| **TVAC `v8.2` `convnext-nano` ($T=32$)** | **+ Cross-Track (70K)** | 9.23M | 84.2 / 85.2 / **82.8** | **84.7** | **90.0** | **93.4%** |
| **TVAC `v8.2` `convnext-atto` ($T=16$)** | **+ Cross-Track (70K)** | 2.19M | 81.7 / 81.8 / **79.3** | **81.1** | **87.6** | **92.4%** |
| **TVAC `v8_L` (`ft2`)** | Per-track | 304M | 81.2 / 81.2 / **78.0** | **80.7** | **88.8** | **92.3%** |
| **TVAC `v8_L` (`ft2`)** | **+ `clip_pool`** | 304M | 81.1 / **84.2** / **80.0** | **81.6** | **90.8** | **93.3%** |
| **TVAC `v8_L` + 0.35·`nano`** | **+ `clip_pool`** | 313M | **83.7** / 83.7 / **81.0** | **82.6** | **91.2** | **93.7%** |
| **TVAC `v8.1` `convnext-nano` ($T=32$)** | Per-track | 9.16M | 80.3 / 78.1 / **76.2** | **78.0** | **86.5** | **91.6%** |
| **TVAC `v8.1` `convnext-nano` ($T=32$)** | **+ `clip_pool`** | 9.16M | 81.6 / 81.1 / **77.9** | **79.3** | **88.8** | **92.6%** |
| **TVAC `v8.1` `convnext-atto` ($T=16$, 403k)** | Per-track | 2.12M | 77.6 / 76.5 / **74.3** | **76.7** | **84.1** | **90.5%** |
| **TVAC `v8.1` `convnext-atto` ($T=16$, 403k)** | **+ `clip_pool`** | 2.12M | 79.2 / 79.4 / **76.7** | **78.1** | **86.7** | **91.7%** |
| **TVAC `v8.1` `convnext-atto` ($T=16$, 573k)** | Per-track | 2.12M | 76.4 / 76.2 / **73.6** | **75.6** | **84.4** | **90.7%** |
| **TVAC `v8.1` `convnext-atto` ($T=16$, 573k)** | **+ `clip_pool`** | 2.12M | 77.1 / 79.7 / **75.7** | **76.9** | **86.9** | **91.9%** |
| Cacophony Prod (CM ref, 39,117) | Per-track | Server | ≤76.8 / 75.7 / ≤71.5 | ≤73.1 | 76.9 | 88.0% |

### TVAC v7 on LILA Held-Out Half (15,034 Tracks / 14,739 Non-Insect, 16 Classes)

Single-seed `v7_s0` (`ft2`, ViT-B 86M), dev-tuned clip/visit post-processing:

| Operating point | All (P / R / F1) | Lepton 3.5 (P / R / F1) | Lepton 3 (P / R / F1) |
|---|---|---|---|
| **TVAC v7 (`--objective f1`, no demote)** | **85.2 / 84.1 / 83.9** | **85.9 / 84.0 / 83.5** | **89.2 / 86.1 / 86.6** |
| TVAC v7 (recall-tuned, `demote 0.8`) | 80.1 / **85.0** / 82.0 | 80.3 / 84.2 / 81.8 | 86.0 / **87.8** / 86.2 |
| Cacophony `server-v1.2` (top class) | 77.9 / 71.6 / 71.5 | 87.8 / 86.9 / **87.2** | 66.5 / 58.5 / 56.0 |

## Intended Use & Limitations

- **Intended use:** Species classification of tracked animals in FLIR Lepton 3 / 3.5
  thermal camera clips (`160×120` px, ~9 fps) for conservation monitoring and
  predator detection.
- **Out of scope:** Uncalibrated RGB/IR cameras, non-NZ fauna outside the 19 trained
  classes, or safety-critical human detection without human review.
- **Known failure modes:**
  - **`deer` (363 train tracks, 24 test tracks):** Rarest class; frequently confused
    with `sheep` (12/24 test deer called `sheep`).
  - **`penguin` single-site label noise (`site 2014`):** `v8_L` achieves 96.2%
    recall (50/52), but 286 of 292 false-positive penguin calls come from a single
    camera (`site 2014`) where penguin-shaped coastal birds are tagged generically
    as `bird` (affecting Cacophony's production model identically).
  - **Ground birds (`chicken` / `weka` vs `bird`):** Without geographic priors,
    distant stationary ground birds remain visually ambiguous in 160×120 thermal.

## Weights Access

Pretrained TVAC v8.1 weights (tagged `v0.8.1`, CC BY-SA 4.0) are hosted on
[Hugging Face (`tonzowonzo/TVAC`)](https://huggingface.co/tonzowonzo/TVAC), with
a zero-server in-browser ONNX Web demo on
[GitHub Pages](https://tonzowonzo.github.io/TVAC/demo.html) and
[Hugging Face Spaces](https://huggingface.co/spaces/tonzowonzo/TVAC):

- `teacher_v8_L/model.safetensors` — `v8_L` ViT-L teacher (FP16, 584 MiB)
- `student_nano/` — `convnext-nano` 9.16M server student (`safetensors`, ONNX FP32/INT8)
- `student_atto_pi/` — `convnext-atto` 2.12M Raspberry Pi student (`safetensors`, ONNX FP32/INT8, standalone `pi_infer.py`)
- `cross_track/` — TVAC v8.2 70K `ClipCrossTrackTransformer` (`model.safetensors` 276 KB, `model.onnx` 342 KB)

`tvac classify` accepts local paths, `hf://` Hub URIs (auto-cached via
`huggingface_hub`), or private `r2:` URIs:

```bash
uv run tvac classify --checkpoint hf://tonzowonzo/TVAC@v0.8.1/teacher_v8_L/model.safetensors clip.cptv
uv run tvac classify --checkpoint r2:runs_v8/v8_L/ft2.pt clip.cptv
```
