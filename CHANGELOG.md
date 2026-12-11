# Changelog

All notable model and codebase milestones for TVAC.

## [0.8.0] - 2026-12-11

### Added
- **TVAC v8 (`v8_L`, ViT-L 304M):** Full 24-block + stem fine-tuning of Meta
  V-JEPA 2.1 ViT-L on The Cacophony Project's 288,281-clip (2017–2026) `.cptv`
  archive (663,375 tracks; 19 classes). Achieves **91.3% overall accuracy**,
  **76.2 18-class Macro F1** (+4.7 over Cacophony Prod), **79.5 16-class F1**
  (+6.4), and **87.5 Predator Free 2050 Core Predators F1** (+10.6; `mustelid`
  **94.6 F1 / 92.8% recall** across 2,649 unseen test tracks) with untuned
  Bayes prior `τ = 1.0` and zero clip/visit smoothing.
- **Semi-supervised Raspberry Pi student (`v8` `convnext-atto`, 2.12M, $T=16$):**
  Distilled from cached `v8_L` soft logits over all **573,726** labelled +
  170,675 unlabelled training tracks. Reaches **89.4% accuracy** (+1.4% over
  Cacophony's server production model), **73.2 16-class F1**, and **83.0 PF2050
  Predators F1** (`mustelid` **92.0 F1**) at **0.42 ms/track** on MPS.
- **Native `.cptv` pipeline & 76-feature zero-leakage physics token:**
  `tvac/data/cptv.py`, `scripts/prepare_cptv.py`, and 5 new raw-thermal physics
  features (`V8_TOKEN_COLUMNS`), strictly excluding GPS/season proxies and YOLO.
- **Evaluation, attention diagnostics & performance:**
  `scripts/evaluate_v8.py` (with `--prior-tau` and paired camera-unit bootstrap),
  `tvac/models/attention.py` (`TokenHead` attention heatmaps & bbox refiner),
  continued V-JEPA 2.1 SSL (`scripts/pretrain_vjepa.py`), `sdp_kernel`
  `torch.compile` graph-break fix, and CUDA BF16 autocast in `scripts/distill.py`.

## [0.7.0] - 2026-11-29

### Added
- **TVAC v7 (`v7_s0`)**: 32 px minimum crop window (`prepare.py --min-window 32`),
  foveated 1,216-token pooling (`--pool foveated`), `--keep-tokens` schedule
  (`0.5` in `ft1`, `1.0` in `ft2`), and `--compile` support.
- **Macro-F1 post-processing (`evaluate.py --objective f1`)**: allows negative
  prior-correction `τ ∈ [-1.5, 1.5]` to restore the training prior on uncertain
  tracks, lifting `v7_s0` held-out macro-F1 from 82.0 to **83.9** (+1.9
  [+0.4, +4.8]) and precision from 80.1 to **85.2** without class-specific
  demotion.
- **Single-clip CLI, benchmark & ONNX export**: `tvac classify`, `tvac benchmark`,
  and `tvac export-onnx` (also exposed via `scripts/classify.py`,
  `scripts/benchmark.py`, and `scripts/export_onnx.py`), with private `r2:`
  checkpoint loading.
- **Cloud training & R2 sync**: zero-GCP pod bootstrapper, resumable
  multi-GPU `run_cloud_v7.sh`, interactive `setup_cloud.sh`, and `r2_sync.sh`.
- **Repo standards**: `MODEL_CARD.md`, `CITATION.cff`, `Makefile`, `mypy` and
  `pytest-cov` CI checks.

## [0.6.0] - 2026-11-20

### Added
- **TVAC v6**: 3-channel v3 track tubes (fixed ΔT, per-track stretched ΔT,
  warmth above clip background), full 12-block + stem fine-tuning (layer decay
  0.85), logit-adjusted loss with label smoothing, and 71-feature physics token.
- Reached 83.8 held-out mean recall (80.0 F1; 81.8 F1 with `demote 0.8`).

## [0.5.0] - 2026-11-15

### Added
- **TVAC kiwi-fix**: switched training labels from LILA metadata to Cacophony's
  raw HDF5 human tags (fixing 1,167 kiwi tracks collapsed into `bird`), reaching
  82.6 mean recall on Cacophony's official test split (97.3 kiwi recall).
- **Label ledger v1 & v2**: track repair, rule-based label transfer, and
  full-frame V-JEPA animal-ness probe.

## [0.2.0] - 2026-11-13

### Added
- Initial public release of TVAC (`v2` and `B` recipes, V-JEPA 2.1 ViT-B +
  LightGBM physics late fusion, clip/visit pooling, and parity test suite).
