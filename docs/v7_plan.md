# TVAC v7: foveated tokens, clean weight decay, and a 3-seed ensemble

Status: pre-registered before any v7 training run.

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
   with no change to the V-JEPA 2.1 encoder or `crops.npy`.
2. **Clean weight decay (`--no-decay-1d`):** excludes 1D parameters (biases,
   LayerNorm weights) and learned head tokens (`pos`, `q`, `phys_type`,
   `phys_missing`) from weight decay, matching `pretrain_levjepa.py`.
3. **3-seed log-prob ensemble (`scripts/ensemble.py`):** averages predicted
   log-probabilities across seeds 0, 1, 2 before `fuse.predict`, trained with
   `--compile` and `--keep-tokens 0.5` on `ft1` (full tokens on `ft2`) to keep
   wall-clock manageable on a single 3090.

## Protocol

All choices are made on `cacophony-dev`; `cacophony-heldout` is scored **once**
at the end of Stage 2.

### Stage 1 — Single-seed ablation on `cacophony-dev`

Train seed 0 of v7 on the existing `runs/v6` inputs (symlinked or copied into
`runs/v7_s0`):

```bash
COMMON="--run runs/v7_s0 --val none --labels hdf5 --inputs v3 \
  --loss logit-adjusted --trainable-blocks 12 --train-stem \
  --physics-token --pool foveated --no-decay-1d --compile --seed 0"

uv run python scripts/train.py $COMMON --phase lp1
uv run python scripts/train.py $COMMON --phase ft1 --keep-tokens 0.5
uv run python scripts/train.py $COMMON --phase ft2 --keep-tokens 1.0
uv run python scripts/predict.py --run runs/v7_s0 --checkpoint ft2 --split official --compile
uv run python scripts/evaluate.py --run runs/v7_s0 --checkpoint ft2 --no-physics \
  --tune-on dev --score-dev
uv run python scripts/compare.py runs/v6/ft2_preds.parquet runs/v7_s0/ft2_preds.parquet \
  --split cacophony-dev --clips
```

**Gate:** keep `--pool foveated` for Stage 2 if `cacophony-dev` mean recall or
macro-F1 improves (or small-animal recall on `rodent`, `hedgehog`, `bird`,
`mustelid` improves without hurting overall dev recall); otherwise fall back
to `--pool grid --no-decay-1d` for Stage 2.

### Stage 2 — 3-seed ensemble → `cacophony-heldout`

Train seeds 1 and 2 (`runs/v7_s1`, `runs/v7_s2`) with the Stage-1 winner, then
ensemble and score once on `cacophony-heldout`:

```bash
uv run python scripts/ensemble.py \
  --runs runs/v7_s0 runs/v7_s1 runs/v7_s2 --checkpoint ft2 --out runs/v7_ens
uv run python scripts/evaluate.py --run runs/v7_ens --checkpoint ft2 --no-physics \
  --tune-on dev --score-dev --score-heldout
uv run python scripts/compare.py runs/v6/ft2_preds.parquet runs/v7_ens/ft2_preds.parquet \
  --split cacophony-heldout --clips
```

## Adoption bar

Adopt TVAC v7 over v6 if on `cacophony-heldout`:
- the 95% paired camera-unit interval lower bound is > 0 on mean recall **or**
  macro-F1 (with the other not dropping by more than 0.5 pts), and
- Lepton 3.5 macro-F1 improves over v6.
