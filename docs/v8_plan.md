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
| **`v8_s0`** (1-seed ViT-B, same v7 recipe) | **87.5 – 89.5** | **88.0 – 90.0** | **88.0 – 90.5** |
| **`v8` Teacher** (ViT-L + ViT-B ensemble) | **89.0 – 91.0** | **89.5 – 91.5** | **89.5 – 92.0** |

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

## Phase 1 — Clean 1-Seed Baseline (`v8_s0`, ViT-B)

- Train the exact `v7` ViT-B recipe (`--min-window 32`, `--pool foveated`,
  `--keep-tokens 0.5 → 1.0`, `--compile`, `--objective f1 --no-demote`) on
  LILA train + de-duplicated new drop.
- Includes the Core ML fixes landed ahead of `v8`:
  - `hdf_ffc_frac` computed on in-range boxes before FFC filtering.
  - MP4-less / trackless HDF5 and non-160×120 resolution hardening.
  - Evaluate `pooling.visit_smooth(..., skip_unknown_site=True)` on `cacophony-dev`.

## Phase 2 — Teacher Scaling (ViT-L + Ensemble)

- Train V-JEPA 2.1 **ViT-L** (`--size large`, ~300M params) on the combined
  dataset if `v8_s0` confirms the data gain.
- Ensemble `v8` seeds (`ViT-L` + `ViT-B` via `scripts/ensemble.py`) as the
  server-grade Teacher and benchmark throughput with `uv run tvac benchmark`.

## Phase 3 — Distillation & Tracking Upgrades (For Deployment)

1. **Cheap server & edge (Raspberry Pi) students:**
   - Distill the `v8` Teacher ensemble's soft logits (KL + ground-truth loss,
     including any unlabelled tracks in the 700 GB drop) into:
     - a single fast server model exported via `uv run tvac export-onnx`, and
     - a compact 2–5M param 2.5D CNN / MobileNet student taking `48×48×16` v3
       tubes + the 71-feature physics token for on-camera Pi inference.
2. **Tracking improvements (optional Phase 4):**
   - Auxiliary per-tubelet animal-presence head to trim warm footprints/tails.
   - Fine-tuned V-JEPA Re-ID embeddings for fragment linking across occlusions.
   - 3-channel thermal detector trained on `v8`-cleaned boxes + ByteTrack.

## Licensing & Attribution

- TVAC source code remains **MIT** (`LICENSE`).
- Any derived datasets, label tables, or publicly released weights trained on
  the new Cacophony drop must attribute **The Cacophony Project** under
  **CC BY-SA 4.0**.
