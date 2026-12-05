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
   - Hold out a fresh site-disjoint evaluation slice of the new drop to track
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

## Phase 3 — Tracking Upgrades (Optional)

- Auxiliary per-tubelet animal-presence head to trim warm footprints/tails.
- Fine-tuned V-JEPA Re-ID embeddings for fragment linking across occlusions.
- 3-channel thermal detector trained on `v8`-cleaned boxes + ByteTrack.

## Licensing & Attribution

- TVAC source code remains **MIT** (`LICENSE`).
- Any derived datasets, label tables, or publicly released weights trained on
  the new Cacophony drop must attribute **The Cacophony Project** under
  **CC BY-SA 4.0**.
