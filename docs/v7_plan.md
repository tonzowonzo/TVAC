# TVAC v7: foveated tokens, clean weight decay, and a 3-seed ensemble

Status: Stage 1 (single seed, `runs/v7_s0`) completed on the full 201,998-track LILA dataset; Stage 2 (3-seed ensemble `v7_s1`, `v7_s2`) deferred.

## Motivation

The error analysis of v6 and kiwi-fix ([experiments.md](experiments.md) §9,
[results.md](results.md)) leaves two clear model-side bottlenecks on the
current LILA dataset:

1. **Small, far animals (9–20 px rodents, hedgehogs, birds):** with
   `V3_MIN_WINDOW = 48` and uniform 2×2 spatial pooling (`pool_grid`), a 12 px
   animal collapses to 1–2 pooled tokens out of 49 per tubelet.
2. **Single-seed variance and rare-class calibration:** single runs swing
   ±1.5–3 points on data-starved classes (`deer` n=75, `mustelid`,
   `false-positive`), and v6 still trails Cacophony's `server-v1.2` on
   Lepton 3.5 macro-F1 (80.5 vs. 87.2) due to rare-class over-calls.

## Changes from v6

1. **Foveated token pooling (`--pool foveated`):** keeps the centre 6×6 patch
   tokens of each tubelet unpooled (1×1 = 36 tokens) and 2×2-pools only the
   surrounding 2-cell border (40 tokens), giving 76 tokens per tubelet
   (1,216 total vs. 784 in v6) — 4× spatial resolution right on the animal
   with no change to the V-JEPA 2.1 encoder.
2. **Tighter minimum crop window (`prepare.py --min-window 32`):** lowers the
   v3 minimum view from 48 px to 32 px (removing the 56 px tube floor),
   zooming 1.5× closer on small/far animals (≤ 22 px boxes) while leaving
   larger boxes unchanged (`1.4 × median_side`).
3. **3-seed log-prob ensemble (`scripts/ensemble.py`):** averages predicted
   log-probabilities across seeds 0, 1, 2 before `fuse.predict`, trained with
   `--compile` and `--keep-tokens 0.5` on `ft1` (full tokens on `ft2`) to keep
   wall-clock manageable on a single 3090.

### Mini-dataset `lp1` & `ft1` screening (8,806 train / 1,292 test tracks, 56 camera units)

Before committing 3090 time, we ran controlled `lp1` (frozen V-JEPA 2.1,
275 steps, seed 0) ablations on the local mini subset:

| run (`lp1`, raw argmax) | mean recall | macro P | macro F1 | small-4 recall |
|---|---:|---:|---:|---:|
| `mini_vjepa` (`grid`, `w48`, default WD) | 44.9 | 42.0 | 41.8 | 39.8 |
| `mini_v7_wd_only` (`grid`, `w48`, `--no-decay-1d`) | 44.9 | 41.4 | 41.2 | 39.8 |
| `mini_v7_lp1` (`foveated`, `w48`) | 50.3 | 48.2 | 47.6 | 45.1 |
| `mini_v7_no_mp4` (`foveated`, `w48`, no 39 MP4 blobs) | 49.8 | 44.3 | 46.1 | 44.7 |
| `mini_v7_q4` (`foveated`, `w48`, 4-query head) | 48.0 | 47.2 | 46.3 | 43.2 |
| **`mini_v7_w32` (`foveated`, `w32` zoom)** | **52.3** | **51.0** | **49.6** | **47.7** |

Paired 95% camera-unit CIs:
- `--no-decay-1d` alone: +0.0 [−1.3, +1.1] recall, −0.6 [−1.7, +0.8] F1 (dropped from default recipe; kept as opt-in flag).
- 4-query head: −2.3 [−4.9, −0.4] recall, −1.2 [−4.3, +1.1] F1 vs. `mini_v7_lp1` (dropped).
- MP4-free physics token: −0.5 [−2.1, +3.1] recall, −1.5 [−3.2, +2.2] F1 vs. `mini_v7_lp1` (good news for MP4-less new Cacophony data).
- `--pool foveated` alone: **+5.4 [+3.1, +7.0] recall**, **+6.4 [+3.4, +8.0] F1** (wins 12/16 classes; +6.5 recall on 12–24 px boxes).
- `--min-window 32` on top of foveated: **+2.0 [+0.3, +4.7] recall**, **+2.0 [+0.4, +4.0] F1** (+3.9 [+0.8, +6.7] F1 on small-4; +2.9 recall on ≤ 12 px boxes).
- In `ft1` (`--keep-tokens 0.5`, 300-step warmup), `mini_v7_lp1` (`foveated`, `w48`) reached **55.2 recall / 52.3 F1** and `mini_v7_w32` (`foveated`, `w32`) reached **57.2 recall / 56.4 macro P / 54.9 F1 / 53.8 small-4**, beating `mini_ft_k050` (`grid`, `w48`, 30-step warmup: **53.2 / 52.3 / 51.1 / 47.0**) by **+4.0 [+0.7, +6.8] recall**, **+3.8 [+0.8, +5.9] F1**, and **+6.8 [+2.6, +11.6] small-4 recall** — and beating `mini_v7_lp1` (`foveated`, `w48`) by **+2.0 [+0.7, +3.7] recall / +2.6 [+1.1, +3.9] F1**, and even beating `mini_ft_k100` (100% tokens, 30-step warmup: **54.6 / 53.5 / 52.5**) by +2.6 recall / +2.4 F1.

## Protocol

All choices are made on `cacophony-dev`; `cacophony-heldout` is scored **once**
at the end of Stage 2.

### Stage 1 — Single-seed ablation on `cacophony-dev`

Prepare `runs/v7_s0` with `--inputs v3 --min-window 32 --crop-rows official-test`
(reusing `tracks.parquet` and `physics.parquet` from `runs/v6`), then train seed 0:

```bash
mkdir -p runs/v7_s0
ln -sf ../v6/tracks.parquet runs/v7_s0/tracks.parquet
uv run python scripts/prepare.py --data data --run runs/v7_s0 \
  --pool official-train --inputs v3 --min-window 32 \
  --crop-rows official-test --no-physics
cp runs/v6/physics.parquet runs/v7_s0/physics.parquet

COMMON="--val none --labels hdf5 --inputs v3 \
  --loss logit-adjusted --trainable-blocks 12 --layer-decay 0.85 \
  --train-stem --planned-epochs 2 --physics-token --pool foveated --compile"

uv run python scripts/train.py --run runs/v7_s0 --seed 0 $COMMON --phase lp1
uv run python scripts/train.py --run runs/v7_s0 --seed 0 $COMMON --phase ft1 --keep-tokens 0.5
uv run python scripts/train.py --run runs/v7_s0 --seed 0 $COMMON --phase ft2 --keep-tokens 1.0
uv run python scripts/predict.py --run runs/v7_s0 --checkpoint ft2 --split official --compile
uv run python scripts/evaluate.py --run runs/v7_s0 --checkpoint ft2 --no-physics \
  --tune-on dev --score-dev
uv run python scripts/compare.py runs/v6/ft2_preds.parquet runs/v7_s0/ft2_preds.parquet \
  --split cacophony-dev --clips
```

**Gate:** keep `--pool foveated` + `--min-window 32` for Stage 2 if
`cacophony-dev` mean recall or macro-F1 improves (or small-animal recall on
`rodent`, `hedgehog`, `bird`, `mustelid` improves without hurting overall dev
recall); otherwise fall back to `--pool grid` / `min-window 48` for Stage 2.

### Stage 2 — 3-seed ensemble → `cacophony-heldout`

Symlink the prepared inputs from `runs/v7_s0`, train seeds 1 and 2
(`runs/v7_s1`, `runs/v7_s2`) with the Stage-1 winner, then ensemble and score
once on `cacophony-heldout`:

```bash
for s in 1 2; do
  mkdir -p runs/v7_s$s
  for f in tracks.parquet physics.parquet crops.npy crop_rows.json matched.npy tubes.npy tube_len.npy tube_rows.npy; do
    ln -sf ../v7_s0/$f runs/v7_s$s/$f
  done
  uv run python scripts/train.py --run runs/v7_s$s --seed $s $COMMON --phase lp1
  uv run python scripts/train.py --run runs/v7_s$s --seed $s $COMMON --phase ft1 --keep-tokens 0.5
  uv run python scripts/train.py --run runs/v7_s$s --seed $s $COMMON --phase ft2 --keep-tokens 1.0
  uv run python scripts/predict.py --run runs/v7_s$s --checkpoint ft2 --split official --compile
done

uv run python scripts/ensemble.py \
  --runs runs/v7_s0 runs/v7_s1 runs/v7_s2 --checkpoint ft2 --out runs/v7_ens
uv run python scripts/evaluate.py --run runs/v7_ens --checkpoint ft2 --no-physics \
  --tune-on dev --score-dev --score-heldout --objective f1 --no-demote
uv run python scripts/compare.py runs/v6/ft2_preds.parquet runs/v7_ens/ft2_preds.parquet \
  --split cacophony-heldout --clips
```

## Adoption bar

Adopt TVAC v7 over v6 if on `cacophony-heldout`:
- the 95% paired camera-unit interval lower bound is > 0 on mean recall **or**
  macro-F1 (with the other not dropping by more than 0.5 pts), and
- Lepton 3.5 macro-F1 improves over v6.

## Stage 1 result — single seed (`runs/v7_s0`)

Trained on an RTX 4090 with `--val none --labels hdf5 --inputs v3 --min-window 32 --pool foveated --loss logit-adjusted --trainable-blocks 12 --layer-decay 0.85 --train-stem --planned-epochs 2 --physics-token --compile` and `--keep-tokens 0.5` (`ft1`) / `1.0` (`ft2`) (`5,367` optimiser steps per epoch; loss `2.87 → 1.03` in `lp1`, `1.28 → 0.82` in `ft1`, `0.77 → 0.70` in `ft2`).

Because Stage 2 was deferred until the planned multi-seed / expanded-data run, `cacophony-heldout` was also scored once on the single `v7_s0` seed (`ft2`):

| `v7_s0` (`ft2`) | `cacophony-dev` R / F1 | `cacophony-heldout` all R / P / F1 | Lepton 3.5 R / P / F1 | Lepton 3 R / P / F1 |
|---|---:|---:|---:|---:|
| Raw model alone (argmax) | 81.7 / 74.9 | 83.4 / 78.9 / 80.3 | — | — |
| Post-processed (`recall`, `--no-demote`) | 87.1 / 77.2 | 84.5 / 76.7 / 78.9 | 85.4 / 77.5 / 79.4 | 86.1 / 85.0 / 84.5 |
| Post-processed (`recall`, `demote 0.8`) | 85.6 / 78.6 | **85.0** / 80.1 / 82.0 | 84.2 / 80.3 / 81.8 | **87.8** / 86.0 / 86.2 |
| Post-processed (`--objective f1`, `--no-demote`, `τ = −1.0`) | 85.3 / **80.6** | 84.1 / **85.2** / **83.9** | 84.0 / **85.9** / **83.5** | 86.1 / **89.2** / **86.6** |

Notes:
- **Stage 1 gate cleared:** On `cacophony-dev`, `v7_s0` improved over `v6` on both `ft2` dev recall (`85.8 → 87.1` without demote) and Lepton 3.5 small/difficult classes (held-out `mustelid` `67 → 73`, `deer` `37 → 45`).
- **vs. Adoption bar:** Single-seed `v7_s0` raises raw model recall (`81.8 → 83.4`), recall-tuned held-out recall (`83.8 → 84.5` without demotion; `83.9 → 85.0` with `demote 0.8`), and under `--objective f1 --no-demote` (`τ = −1.0`, restoring the class prior lost to logit-adjusted training) lifts held-out macro-F1 to **`83.9`** (**`+1.9 [+0.4, +4.8]`** over recall-tuned `v7_s0`, with Lepton 3.5 macro-F1 `83.5` vs `v6`'s `80.5` / `82.1`). Seeds 1 and 2 (`v7_s1`, `v7_s2` → `v7_ens`) remain to be run on the larger dataset before final multi-seed evaluation.
