# Changelog

All notable model and codebase milestones for TVAC.

## [0.8.3] - 2026-12-14

### Added
- **Targeted Rare-Species Polish (`v8.3` `v8_L` `ft3`, +8,331 mined rare tracks):**
  Mined high-confidence (`≥ 0.85`) rare unlabelled tracks (`+244 deer`, `+320 wallaby`,
  `+185 weka`, `+615 kiwi`, `+125 mustelid`, etc.) and ran a 6k-step clean-`bw16` polish,
  lifting single-model `v8_L` to **79.6** per-track and **84.6 18-cls F1 / 86.5 16-cls F1 /
  91.6 PF2050 F1 / 94.1% Acc** with Cross-Track (`deer` **88.0**, `weka` **53.6**,
  `wallaby` **90.7**, `mustelid` **96.0**, `rodent` **95.6**; 17/18 > Prod).
- **Optional Standalone Auto-Tracker (`tvac.detect`, 0.80M `ThermalCenterNet`):**
  Trained on 60k non-test `.cptv` clips (`131,717` frames, FP32 focal loss), achieving
  **96.0% R@30** and near-parity PF2050 F1 (`82.8` vs `83.1` with `.txt` tracks under
  `max_age=12 + clip_pool`) as a fallback when `.txt` track metadata is unavailable.
- **Zero-Python Rust Edge Runner (`rust/tvac-edge`) & ONNX Exporter (`scripts/export_edge_onnx.py`):**
  Self-contained Rust CLI (`.cptv` → ONNX Runtime → JSON) delivering **4.3× faster
  cold-start (`360 ms` vs `1,552 ms`)**, **~2× lower RAM (`315 MB` vs `599 MB`)**, and
  `705.8 ms/clip` warm CPU latency (`FP32 stride=3`), plus reproducible CPU benchmark
  (`scripts/bench_edge_cpu.py`).

## [0.8.2] - 2026-12-13

### Added
- **Clip-Level Cross-Track Attention (`tvac.fusion.cross_track`, 70.1K params / 276 KB, `< 0.1 ms`):**
  Shared 2-layer residual Transformer over per-track log-probs + 8 clip-relative geometry/time/entropy
  features, lifting `v8_L` (`78.0 → 83.7` F1), `convnext-nano` (`76.2 → 82.8` F1), and
  `convnext-atto` (`74.3 → 79.3` F1) while passing unseen-site and multi-species stress tests.
- **Hugging Face & Client-Side Demo:** Added `hf://` checkpoint resolver (`tvac/models/classify.py`),
  100% client-side ONNX WebAssembly demo (`docs/demo.html`), and Hugging Face Static Space.

## [0.8.1] - 2026-12-13

### Added
- **Fast Server Student (`v8.1` `convnext-nano`, 9.16M, $T=32$):** BF16-compiled
  distillation on 100%-clean decoded tracks (`573,726` tracks, 15 epochs in
  1h39m on H100 NVL). Reaches **76.2 18-cls F1 / 78.0 16-cls F1 / 86.5 PF2050
  F1 / 91.6% Acc** per-track and **77.9 18-cls F1 / 79.3 16-cls F1 / 88.8
  PF2050 F1 / 92.6% Acc** with `clip_pool` at **2.15 ms/track** (MPS) and
  **52.8 ms/track** (4-thread ONNX CPU) — improving over the production
  baseline on 15/18 classes.
- **Clean `v8.1` `convnext-atto` (2.12M Pi) + semi-supervised ablation:**
  Retrained on 100%-clean decoded tracks; reaches **74.3 / 76.7 18-cls F1**
  (403k labelled-only) and **90.7% / 91.9% Acc, 84.4 / 86.9 PF2050 F1** (573k
  semi-supervised). Ensemble `v8_L + 0.35·nano` + `clip_pool` reaches **81.0
  18-cls F1 / 82.6 16-cls F1 / 91.2 PF2050 F1 / 93.7% Acc**.
- **Pipeline speedups:** `scripts/distill.py` adds `--compile`,
  `--labelled-only`, `persistent_workers=True`, `non_blocking=True`, and
  subset row alignment (~5.4× faster on H100); `scripts/prepare_cptv.py`
  switches metadata scanning to `ProcessPoolExecutor` (`chunksize=256`).

## [0.8.0] - 2026-12-11

### Added
- **TVAC v8 (`v8_L`, ViT-L 304M):** Full 24-block + stem fine-tuning of Meta
  V-JEPA 2.1 ViT-L on The Cacophony Project's 288,281-clip (2017–2026) `.cptv`
  archive (663,375 tracks; 19 classes). Achieves **91.3% accuracy / 76.2 18-cls
  F1 / 87.5 PF2050 Predators F1** per-track (`τ = 1.0`), and **92.4% accuracy /
  78.1 18-cls F1 / 89.7 PF2050 Predators F1** with same-clip pooling
  (`clip_pool`, `b=1.0, trust=0.8`; `v8_L + 0.2·atto` reaches **92.7% Acc /
  78.8 F1 / 90.1 PF2050 F1**).
- **Semi-supervised Raspberry Pi student (`v8` `convnext-atto`, 2.12M, $T=16$):**
  Distilled from cached `v8_L` soft logits over all **573,726** labelled +
  170,675 unlabelled training tracks. Reaches **89.4% accuracy / 70.5 18-cls F1**
  per-track and **90.8% accuracy / 72.8 18-cls F1 / 75.0 16-cls F1 / 85.5 PF2050
  Predators F1** with `clip_pool` at **0.42 ms/track** on MPS.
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
