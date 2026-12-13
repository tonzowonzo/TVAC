# TVAC v8.3 Plan — Clean-`bw16` Teacher Polish, Rare-Class Mining & Standalone Auto-Tracker

> **Budget target:** ~\$18–\$25 on 1× H100 NVL (~6–8 hours total, auto-shutdown on exit).
> **Status:** Prepared and ready to launch via `scripts/run_cloud_v8_3.sh` once Cacophony feedback is in.

## Goals

1. **Part 1 — Clean-`bw16` `v8_L` `ft3` + Rare-Class Mining (~\$10–\$14):**
   - `v8_L` (`ft2`, 78.0 per-track / 83.7 Cross-Track F1) was trained before the CPTV `bit_width == 16` little-endian fix (35% of training `deer` and 23% of `chicken` were striped).
   - Patch `tubes.npy` in-place via `scripts/patch_bw16_crops.py`, mine **only** high-confidence (`≥ 0.85`) rare species from the 171k unlabelled tracks (`scripts/mine_rare_unlabelled.py` — zero common-class dilution), and run a short 4-epoch `v8_L` `ft3` with **activation checkpointing ON** (preventing the v8.1 overnight OOM).
   - Re-distil `convnext-nano` (9.16M) and `convnext-atto` (2.12M Pi) **only if** `ft3` improves over `ft2`.

2. **Part 2 — Full-Archive Standalone `0.80M ThermalCenterNet` Auto-Tracker (~\$8–\$10):**
   - Our local Mac prototype (`5,357` clips = 1.8% of the archive, 11 min on MPS) already reached **95.9% R@30 / 90.2% R@50 / 0.725 IoU** and **98.0% PF2050 clip recall / 92.4–93.7 PF2050 F1** chained into `convnext-atto` with zero `.txt` boxes.
   - Train `ThermalCenterNet(base=64)` (0.80M params, ~3.2 MB) across all ~260k strictly non-test `.cptv` clips (`scripts/train_detector_v8_3.py`), export `detector.safetensors` / `detector.onnx`, and ship single-file `.cptv` inference via `tvac classify --detector ... --cross-track ... clip.cptv` (and in `docs/demo.html`).

## Launch Command (RunPod H100 NVL)

```bash
# On a fresh RunPod H100 NVL pod (with .env.cloud configured):
nohup bash scripts/run_cloud_v8_3.sh > /workspace/v8_3.log 2>&1 &
tail -f /workspace/v8_3.log
```

## Safety & Cost Controls

- `trap terminate_pod EXIT` guarantees R2 sync of all finished artefacts + automatic RunPod pod termination even on failure.
- Activation checkpointing stays **enabled** for `v8_L ft3` (`bs=32` BF16).
- All scripts exclude `test-tracks.json` clips and test devices strictly at the clip/device level.
