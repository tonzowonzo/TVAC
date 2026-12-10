# TVAC v8 Plan: Expanded Cacophony Drop, Teacher Ensemble & Edge Distillation

Pre-registered plan for integrating The Cacophony Project's ~700 GB thermal
dataset drop (licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).

## Goals & Pre-Registered Predictions

Current baseline (`v7_s0`, single-seed ViT-B, `--objective f1 --no-demote`) on
the held-out half of LILA's official test split (15,034 labelled tracks /
14,739 non-insect):

- **Overall:** `85.2 P / 84.1 R / 83.9 F1` (`85.0` recall-tuned)
- **Lepton 3.5:** `85.9 P / 84.0 R / 83.5 F1` (`server-v1.2` argmax: `87.2 F1`)
- **Lepton 3:** `89.2 P / 86.1 R / 86.6 F1`

Pre-registered predictions once LILA train is combined with the new ~700 GB
drop (assuming ~2–3× more deer/sheep/mustelid tracks and broader Lepton 3.5
camera coverage):

| Milestone | Overall F1 | Overall Recall | Lepton 3.5 F1 |
|---|---:|---:|---:|
| **`v8_L`** (Flagship 304M ViT-L teacher) | **89.0 – 91.0** | **89.5 – 91.5** | **89.5 – 92.0** |
| **`v8` Distilled Server** (`convnext-nano`, 9.15M) | **85.5 – 88.0** | **86.0 – 88.5** | **86.0 – 89.0** |
| **`v8` Distilled Edge** (`convnext-atto`, 2.12M) | **84.0 – 87.0** | **84.5 – 87.5** | **84.5 – 88.0** |

## Phase 0 — Zero-GPU Peek, Transfer & Leakage Audit

1. **Peek locally (2 min, ~50 MB):**
   ```bash
   scripts/sftp_to_r2.sh peek --host <HOST> --user <USER> \
     --key ~/.ssh/cacophony_sftp --count 5 --out /tmp/cacophony_peek
   uv run python scripts/audit_drop.py --hdf-dir /tmp/cacophony_peek \
     --lila-tracks runs/v7_s0/tracks.parquet
   ```
   Verify file format (HDF5 vs CPTV), camera models, frame resolutions, raw
   human tags not yet in `tvac.data.classes`, and whether MP4s are present.

2. **Stream SFTP → Cloudflare R2 (zero local scratch disk):**
   ```bash
   scripts/sftp_to_r2.sh sync --host <HOST> --user <USER> \
     --key ~/.ssh/cacophony_sftp --dest cacophony_2026 --transfers 16
   ```
   Run on a cheap cloud CPU VM if SFTP is open to cloud IPs, or locally if
   IP-restricted. Once training is complete, archive into large `.tar` chunks
   for cold backup on Google Drive and remove the raw 700 GB copy from R2.

3. **Full leakage & class-balance audit:**
   Run `scripts/audit_drop.py` over the full drop before building `tracks.parquet`:
   - Exclude every clip overlapping LILA's `cacophony-dev` or
     `cacophony-heldout` clip IDs (and any background-fingerprint matches via
     `tvac.data.devsplit`) from training so the held-out benchmark remains
     strictly comparable to `v7_s0` and `server-v1.2`.
   - Freeze a zero-touch site-disjoint evaluation slice
     (`cacophony-2026-heldout`, stratified across species and camera models with
     zero background-fingerprint overlap against train or dev, and never used
     for `--tune-on` or model selection) alongside `cacophony-heldout` to track
     generalisation on newer cameras/species.

## Phase 1 — Flagship Teacher First (`v8_L`, V-JEPA 2.1 ViT-L)

Start at the top of the model ladder so one `prepare.py` pass feeds the best
possible teacher and all downstream distilled students:

- Train V-JEPA 2.1 **ViT-L** (`--size large`, 304M params, 24 blocks + stem)
  using the exact `v7` single-layer final-block recipe (`--min-window 32`,
  `--pool foveated`, `--keep-tokens 0.5 → 1.0`, `--planned-epochs 2`,
  `--layer-decay 0.85`, `--physics-token`, `--compile`,
  `--objective f1 --no-demote`) on an A100/H100 over LILA train +
  de-duplicated new drop.
  - **Do not enable `--multilayer`:** full-scale ViT-B ablation on
    `cacophony-heldout` (15,034 tracks / 10,149 clips) showed multi-layer
    `[6, 9, 12]` readout hurt unseen-camera generalisation once all blocks
    were unfrozen (`84.1 → 82.3` track recall, `83.9 → 82.6` track F1,
    `84.7 → 82.7` visit F1). Standard final-block readout wins cleanly.
- Includes the Core ML fixes landed ahead of `v8`:
  - `hdf_ffc_frac` computed on in-range boxes before FFC filtering.
  - MP4-less / trackless HDF5 and non-160×120 resolution hardening.
  - Evaluate `pooling.visit_smooth(..., skip_unknown_site=True)` on `cacophony-dev`.
- *(Optional)* Train 1 ViT-B seed (`v8_s0`) and ensemble with `v8_L` via
  `scripts/ensemble.py` only if a 2-backbone teacher ensemble is needed for
  extra server accuracy or distillation diversity.

## Phase 2 — Cache Teacher Logits & Distill Down the Ladder

1. **Cache teacher logits once** over all training tracks (including unlabelled
   tracks in the 700 GB drop for free):
   ```bash
   uv run python scripts/dump_teacher_logits.py \
     --runs runs/v8_L --checkpoint ft2 --out runs/v8_teacher --batch-size 128
   ```
2. **Distill down to both deployment tiers** from that single logit table via
   `scripts/distill.py` (clean `64px` `v3` tubes + the 71-feature physics
   token, logit-adjusted KL + ground-truth loss + EMA; our 1,068-clip
   unseen-camera ablation confirmed clean `64px` pure KL+CE beats `96px`,
   Stage 1+2 fusion, Residual TSM, and feature-hint losses):
   - **Edge / Raspberry Pi student (`--arch convnext-atto --frames 16`, 2.12M params):**
     primary on-camera / edge model (111× faster batched GPU inference than
     ViT-B and ~60–130 ms/track on 4-thread CPU before ONNX/INT8 export;
     outperforms `T=32` on small-animal F1), exported via
     `uv run tvac export-onnx` and benchmarked with `uv run tvac benchmark`.
   - **Fast server student (`--arch convnext-nano --frames 32`, 9.15M params):**
     cheap single-pass server model (`+2.2 F1 / +3.1 R` over `convnext-atto`
     on unseen cameras while still 23× faster than ViT-B on GPU), exported
     via `uv run tvac export-onnx` and benchmarked with
     `uv run tvac benchmark`.

## Phase 2.5 — SSL & Semi-Supervised Expansion (~800k Tracks)

Auditing the 500-clip Cacophony `.cptv` sample (`data/cptv_sample/00/`) showed
that **~43% of tracks have no human tag** (`642/1,495`, scaling to **~340,000+
unlabelled tracks** across the full ~271,600-clip drop, out of ~800k total
tracks). Visual inspection of live `v7_s0` predictions on unlabelled
disagreements confirmed that TVAC already recovers real animals marked
`unidentified`, catches missed `mustelid`s, and rejects `0.99`-confidence
horizon-glare `possum` false alarms.

### Metadata Guardrails (Core vs Optional Ablations)

- **No geographic priors (`location` lat/lng) in core models:** core `v8_L` and
  distilled students must remain location-agnostic so they generalise to new NZ
  reserves and traps. Geographic priors may only be tested as a clearly
  separated, optional post-hoc ablation at the end.
- **No YOLO features (`yolo_positions` / `yolo_bb`) in core models:** because
  TVAC is designed as a standalone thermal classifier (and potential detector
  replacement), core models must not depend on Cacophony's YOLO outputs. If ever
  tested, YOLO-derived features must be an isolated ablation with heavy feature
  dropout (e.g. `p = 0.5–0.8`) to verify standalone degradation is zero.

### Staged SSL & Semi-Supervised Roadmap

1. **Semi-supervised distillation (Phase 2 — wired now):**
   `scripts/dump_teacher_logits.py` scores **all** training tubes (human-labelled
   + ~340k unlabelled, strictly excluding `cacophony-dev`, `cacophony-heldout`,
   and `test-tracks.json`). Distilling `convnext-atto` (`T=16`) and
   `convnext-nano` (`T=32`) over all ~700k+ tubes provides ~1.8× more training
   tracks for free. Compare labelled-only vs labelled+unlabelled in the Phase 2
   ablation.
2. **Domain-adaptive continued V-JEPA 2.1 SSL pretraining (LWIR thermal):**
   With ~800k real thermal tracks (94%+ Lepton 3.5, 2017–2025), run continued
   masked latent prediction directly on 3-channel `v3` thermal tubes (`48×48`,
   32–48 frames) before supervised `lp1`/`ft2`:
   - Start from Meta's pretrained V-JEPA 2.1 ViT-L weights (do **not** train from
     scratch — our earlier scratch `LeVJEPA` ablation underperformed).
   - Use an EMA target encoder (`τ = 0.996 → 0.9995`), lightweight narrow
     predictor, multi-block 3D tubelet masking (`~75–85%` masked), and L1/smooth-L1
     feature prediction on unlabelled + labelled **train-only** clips (zero
     overlap with dev/heldout/test).
   - Gate on `cacophony-dev` paired bootstrap against standard `v8_L`: keep only
     if continued thermal SSL improves fine-tuned unseen-camera F1 (especially
     small/low-contrast `rodent` vs `mustelid` and `weka` vs `bird`).
3. **Noisy-Student / self-training round for `v8_L`:**
   - Score the ~340k unlabelled training tracks with `v8_L` (using temperature-
     calibrated probabilities from `cacophony-dev`).
   - Filter pseudo-labels by **per-class confidence margin** (`p_top1 - p_top2`)
     and minimum track length (`>= 12` frames) so rare tail classes (`weka`,
     `deer`, `wallaby`, `dog`, `sheep`, `mustelid`) are mined cleanly without
     flooding the set with easy `false-positive`s.
   - Retrain `v8_L` from pretrained/SSL init on human-labelled tracks (`w = 1.0`)
     + soft/hard pseudo-labelled tracks (`w = 0.5`) with full `v3` tube
     augmentation and stochastic depth; accept only if paired camera-unit
     bootstrap improves on `cacophony-dev`.
4. **Active-learning disagreement queue for The Cacophony Project:**
   - Export top high-confidence `v8_L` vs Cacophony `ai_tag` disagreements (plus
     high-entropy `weka`/`mustelid`/`deer` candidates) from the unlabelled pool
     as a lightweight review CSV/JSONL so human taggers can verify the highest-
     leverage clips first for future `v9` drops.
5. **Attention-refined box cleaning ablation on distilled students (post-`v8_L`):**
   - Keep the flagship `v8_L` + baseline distilled student runs completely clean
     first. Afterwards, run `tvac.models.attention.track_attention` +
     `refine_regions` (`min_offset_cells=2.0`, `border_zoom_thresh=0.45`) over
     drifted/unlabelled tracks to re-centre off-centre crops and trim dead edge
     frames, and ablate on `convnext-atto` (`T=16`, ~20 min reusing cached
     `teacher_logits.npz`) plus optional 2-pass test-time TTA on extreme
     outliers (`offset >= 2.0`, keeping original `regions` for physics). Also
     feeds cleaner ground-truth boxes into Phase 3's thermal detector.

## Paper & Benchmark Artefacts (Capture Before Deleting Network Volume)

Before deleting the 2 TB Network Volume after `v8` completes, generate and sync
every artefact needed for a reproducible paper write-up so no GPU pod ever needs
to be spun back up:

1. **Zero-touch generalisation & scaling split (`cacophony-heldout` vs `cacophony-2026-heldout`):**
   Score `v8_L`, `convnext-nano` (`T=32`), and `convnext-atto` (`T=16`) once on
   both `cacophony-heldout` (apples-to-apples against `v7_s0` and `server-v1.2`)
   and the untouched `cacophony-2026-heldout` site-disjoint slice, with paired
   camera-unit bootstrap CIs (`scripts/compare.py`).
2. **Semi-supervised distillation ablation (~15 min, reuses cached `teacher_logits.npz`):**
   Train one `convnext-atto` run on labelled tracks only versus all tracks
   (labelled + unlabelled) to quantify the gain from unlabelled thermal tracks in
   the 700 GB drop.
3. **Precision–coverage (abstention) & sensor breakdowns:**
   Sync raw `*_test_probs.npz`, `*_preds.parquet`, and `*_scores.json` for both
   test splits to R2 (`scripts/r2_sync.sh push-runs`) so precision–coverage
   curves (for high-precision field predator alerts) and Lepton 3 vs Lepton 3.5
   breakdowns can be rendered offline without GPU re-runs.
4. **Cross-tier hardware latency & ONNX/INT8 table:**
   Export `convnext-atto` (`T=16`) and `convnext-nano` (`T=32`) via
   `uv run tvac export-onnx` and record `ms/track` and peak memory via
   `uv run tvac benchmark` across server GPU (H100/A100), laptop GPU/CPU, and
   Raspberry Pi 4/5 ARM CPU (FP32 & INT8), paired with the completed
   negative-ablation ledger (`--multilayer` ViT `[6, 9, 12]`, CNN Stage 1+2
   fusion, `96px` student upsampling, Residual TSM on pretrained `7×7` depthwise
   convs, feature-hint cosine loss, and scratch `LeVJEPA` SSL).

## Phase 3 — Tracking Upgrades (Optional)

- Auxiliary per-tubelet animal-presence head to trim warm footprints/tails.
- Fine-tuned V-JEPA Re-ID embeddings for fragment linking across occlusions.
- 3-channel thermal detector trained on `v8`-cleaned boxes + ByteTrack.

## Licensing & Attribution

- TVAC source code remains **MIT** (`LICENSE`).
- Any derived datasets, label tables, or publicly released weights trained on
  the new Cacophony drop must attribute **The Cacophony Project** under
  **CC BY-SA 4.0**.
