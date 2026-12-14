# TVAC v9.2 Candidate: Causal Visit-Level Cross-Clip Context

`tvac/fusion/visit_cross_track.py` extends TVAC's single-clip Cross-Track
Transformer (`70K` params) across **same-camera rolling visits** (5–10 min,
zero GPS, zero camera IDs) using a **strict clip-causal (past-only)** attention
mask: a track in clip `c_i` at timestamp `t_i` may attend only to tracks in
`c_i` or strictly earlier clips (`t_j <= t_i`) within the visit window — never
future clips.

## Unseen-Camera Benchmark (`n = 38,308` tracks, 140 cameras, `τ = 1.0`)

Trained on `573,726` non-test teacher logits (`runs/v8_local/v8_teacher/teacher_logits.npz`)
and evaluated cold on `v8.3 v8_L ft3` unseen-camera test tracks:

| Model | 18-F1 | PF2050 F1 | Acc | Notes |
|---|---:|---:|---:|---|
| Per-track (`v8_L ft3`) | `79.44` | `89.10` | `92.41%` | No cross-track context |
| Single-clip Cross-Track (`0s`) | `83.63` | `91.30` | `94.03%` | Same-clip tracks only |
| **Causal past-only 5 min (`300s`)** | **`84.73` (+1.10)** | **`92.87` (+1.57)** | **`94.80%` (+0.77%)** | **Recommended edge default** |
| **Causal past-only 10 min (`600s`)** | **`85.32` (+1.69)** | **`93.12` (+1.82)** | **`94.89%` (+0.86%)** | Captures ~80% of bidir gain |
| Bidirectional ±10 min (server ref) | `85.76` (+2.13) | `93.90` (+2.60) | `95.23%` (+1.20%) | Peeks at future clips |

### Per-Class & Generalization Summary (`causal_600s` vs `clip_0s`)

- **16/18 classes improve:** `weka +11.09` (`49.1 → 60.2`), `hedgehog +3.96`
  (`82.2 → 86.2`), `wallaby +3.50` (`90.5 → 94.0`), `kiwi +2.10` (`92.9 → 95.0`),
  `possum +1.63`, `leporidae +1.51`, `mustelid +1.34` (`96.6 → 97.9`),
  `cat +1.13`, `rodent +1.04`.
- **2 minor dips:** `dog -0.47` (`89.2 → 88.7`), `sheep -0.22` (`75.4 → 75.2`).
- **Unseen camera win/loss** (104 test cameras with `n >= 10`): **51 improved,
  37 tied, 16 regressed**.
- **Zero-shot cross-architecture transfer** (same teacher-trained causal model,
  evaluated cold with zero retraining):
  - `convnext-nano (9.2M)`: `0s` `79.37 / 90.00 PF2050` → `causal_600s`
    **`80.91 (+1.54) / 91.72 (+1.72)`**
  - `convnext-atto (2.2M Pi)`: `0s` `76.40 / 87.79 PF2050` → `causal_600s`
    **`78.13 (+1.73) / 89.77 (+1.98)`**

### Adversarial Stress Test: Species-Switch Inertia

| Subset (unseen-camera test) | `n` | `0s` | `Causal 5m` | `Causal 10m` |
|---|---:|---:|---:|---:|
| Lone-clip visits (no prior clip) | `15,649` | `93.05%` | `93.08%` | `93.03%` |
| Clip #1 of multi-clip visit | `5,700` | `94.16%` | `94.28%` | `94.18%` |
| Same species continuing (Clips #2+) | `12,294` | `94.68%` | `97.09%` | **`97.49%` (+2.81%)** |
| **Species switch (new animal in Clips #2+)** | **`538`** | **`83.46%`** | **`81.23%` (-2.23%)** | **`79.74%` (-3.72%)** |

In the wild, `95.8%` of back-to-back clips within 10 min are the same species
(`+345` tracks fixed vs `~20` lost → ~17:1 net gain), but high-traffic bait
stations with frequent back-to-back different species would feel the switch
penalty more acutely.

---

## Two Ideas Required to Bring This Into Production

Before merging and enabling visit context by default in TVAC v9, two pieces
need to be validated and wired into the edge/training stack:

### 1. Bounded 5-Minute Rolling RAM Ring Buffer on Edge (`VisitRingBuffer`)

- **Why `300s` (5 min) instead of `600s`:** Cuts the species-switch penalty
  nearly in half (`-2.23%` vs `-3.72%`) while keeping `86%` of the PF2050 F1
  gain (`92.87` vs `93.12`) and zero lone-clip regression (`93.08%` vs
  `93.05%`).
- **Edge footprint:** `VisitRingBuffer` (`tvac/fusion/visit_cross_track.py`)
  stores only `29` float32 values per track (`19` zero-mean log-probs + `10`
  geometry/time scalars — ~`2.3 KB` in RAM for 20 tracks), evicts clips older
  than `300s` on each new trigger, requires **zero disk persistence**, and runs
  in `< 0.5 ms` on a Raspberry Pi CPU.
- **Production wiring needed:**
  1. Export `CausalVisitTransformer` to dynamic-`L` ONNX (matching the
     `-1`-reshape pattern used for `cross_track/model.onnx`) so it runs in
     `rust/tvac-edge` with zero Python dependency.
  2. Wire an optional `--visit-window 300` flag into `tvac-edge` / daemon mode
     so single-clip CLI runs stay stateless while continuous camera daemons
     keep the rolling 5-min RAM ring buffer.

### 2. Synthetic Species-Switch Augmentation (`--switch-splice-prob 0.15`)

- **The problem:** Standard visit training reflects the dataset's `95.8%`
  same-species continuation rate, so the transformer learns a strong prior to
  copy the previous clip's label even when the new clip looks different.
- **The fix (implemented in `scripts/train_visit_cross_track.py`):** During
  training, randomly splice two different-species visits together ~`15%` of
  the time (`_splice_species_switch`) with a realistic inter-clip gap
  (`15..window_sec` s) and distinct clip IDs. This forces the attention heads
  to **only borrow from past clips when the current clip is genuinely
  ambiguous (high entropy)**, and ignore past clips when the current clip has
  clear visual/physics evidence of a different species.
- **Acceptance gate before shipping:** Re-run the unseen-camera stress test on
  the splice-trained `300s` model and verify that:
  1. Species-switch accuracy (`n = 538`) recovers to **`>= 83.0%`** (within
     `0.5%` of single-clip `0s`'s `83.46%`), AND
  2. Overall PF2050 F1 stays **`>= 92.5`** (keeping `>= 80%` of the visit
     gain) with zero lone-clip regression.
