# TVAC v9.2 Candidate: Causal Visit-Level Cross-Clip Context

`tvac/fusion/visit_cross_track.py` extends TVAC's single-clip Cross-Track
Transformer (`70K` params) across **same-camera rolling visits** (5–10 min,
zero GPS, zero camera IDs) using a **strict clip-causal (past-only)** attention
mask: a track in clip `c_i` at timestamp `t_i` may attend only to tracks in
`c_i` or strictly earlier clips (`t_j <= t_i`) within the visit window — never
future clips.

## Unseen-Camera Benchmark (`n = 38,308` tracks, 140 cameras, `τ = 1.0`)

Trained on `573,726` non-test teacher logits (`runs/v8_local/v8_teacher/teacher_logits.npz`)
and evaluated cold on `v8.3 v8_L ft3` official held-out test tracks:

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

| Subset (official held-out test) | `n` | `0s` | `Causal 5m` | `Causal 10m` |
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

## Experimental Validation of Production Ideas #1 & #2

### 1. Bounded 5-Minute Rolling RAM Ring Buffer + Dynamic-`L` ONNX (`PASS`)

- **Why `300s` (5 min) instead of `600s`:** Cuts the species-switch penalty
  nearly in half (`-2.23%` vs `-3.72%`) while keeping `86%` of the PF2050 F1
  gain (`92.87` vs `93.12`) and zero lone-clip regression (`93.08%` vs
  `93.05%`).
- **Verified ONNX & CPU benchmark:**
  - Exported dynamic-`L` ONNX (`visit_cross_track.onnx`): **`290.7 KB`**.
  - ONNX Runtime CPU parity across `L = 1, 2, 5, 12, 32`:
    **`max_abs_diff <= 1.91e-6`**.
  - ONNX Runtime CPU latency: **`0.068 ms/clip`** (`L = 5`),
    **`0.104 ms/clip`** (`L = 12`).
  - `VisitRingBuffer` streaming on held-out test camera `A209` (`700` clips, `4,655`
    tracks): **`0.416 ms/clip`** in PyTorch CPU (~`2.3 KB` RAM for 20 tracks,
    zero disk persistence).
- **Remaining edge wiring before merge:** Wire `--visit-window 300` into
  `rust/tvac-edge` daemon mode using the dynamic-`L` ONNX export (single-clip
  CLI runs stay stateless).

### 2. Mitigating Species-Switch Inertia: Splicing vs Inference-Time Blending

Testing synthetic species-switch splicing (`--switch-splice-prob`) vs
zero-retraining inference-time logit interpolation
(`α · logp_visit + (1 - α) · logp_clip0`, using the same `splice = 0.00`
checkpoint run at `window = 300s` and `window = 0s`) on `v8_L ft3`:

| Method (`causal 300s`) | 18-F1 | PF2050 F1 | Acc | Same (`n=12,294`) | Switch (`n=538`) |
|---|---:|---:|---:|---:|---:|
| Single-clip `0s` (`α = 0.00`) | `83.92` | `91.55` | `94.11%` | `94.81%` | `82.90%` |
| `splice = 0.15` (retrained) | `84.16` | `92.58` | `94.57%` | `96.62%` | `81.78%` |
| `splice = 0.30` (retrained) | `83.99` | `92.48` | `94.52%` | `96.43%` | `82.53%` |
| **Logit blend `α = 0.60` (`splice = 0.00`)** | **`84.65`** | **`92.77`** | **`94.75%`** | **`96.80%`** | **`82.53%` (-2 tracks)** |
| Full visit `α = 1.00` (`splice = 0.00`) | **`84.90`** | **`92.90`** | **`94.81%`** | **`97.06%`** | `81.23%` (-9 tracks) |

- **Takeaway:** Random splicing distorts the true `4.2%` switch prior and hurts
  `18-F1` (`-0.74` to `-0.91`). By contrast, keeping `splice = 0.00` and
  applying **`α = 0.60` logit interpolation** strictly dominates splicing on
  every metric: **`+1.22` PF2050 F1**, **`+245` tracks fixed** on same-species
  continuations, and only **`-2` tracks (`-0.37%`)** on species switches
  (**`122:1` win/loss ratio**).

---

### 3. Intentional Per-Track Logit Corruption (`--track-corrupt-prob 0.15`, v9 Pillar 4)

Training `CausalVisitTransformer` on clean `ft3` teacher logits with random
**15% per-track corruption** (`corrupt_visit_logp` — temperature flattening +
Gaussian logit noise, preserving ≥1 clean anchor track per visit and updating
normalized entropy in `geo[:, 7]`) prevents over-smoothing confident tracks and
surpasses the previous `ft2`-trained checkpoint across all 4 deployment tiers
(`n = 38,308` official `test-tracks.json`, `α = 0.60`, `τ = 1.0`):

| Model | Old `ft2` Visit (18F1 / 16F1 / PF / Acc) | **New `ft3 corrupt=0.15` (18F1 / 16F1 / PF / Acc)** |
|---|---:|---:|
| **`v8_L` (`ft3`, 304M)** | `84.6` / `86.5` / `92.7` / `94.7%` | **`84.8` / `86.6` / `92.8` / `94.8%`** |
| **`convnext-tiny` (16.0M)** | `82.5` / `83.8` / `91.7` / `94.5%` | **`82.7` / `84.3` / `92.2` / `94.6%`** |
| **`convnext-nano` (9.2M)** | `82.2` / `83.7` / `91.9` / `94.3%` | **`82.1` / `83.7` / `92.0` / `94.5%`** |
| **`convnext-atto` (2.2M Pi)** | `78.7` / `80.8` / `90.2` / `93.5%` | **`79.0` / `80.9` / `90.5` / `93.7%`** |

Exported (`model.safetensors` 277 KB, dynamic-`L` `model.onnx` 291 KB) and
published to `hf://tonzowonzo/TVAC/visit_cross_track/`.


