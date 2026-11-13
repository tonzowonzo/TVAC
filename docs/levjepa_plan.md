# Thermal pretraining with LeVJEPA: pre-registered plan

Status: not started. This plan is fixed once merged. Later changes go in [Amendments](#amendments) with a date and a
reason, and must be made before the result they could affect has been seen.

## Question

Take a ViT-B pretrained with LeVJEPA on TVAC's own thermal track tubes and fine-tune it with the v6 recipe. Does it
beat v6, which starts from V-JEPA 2.1 ViT-B, on the held-out half of the Cacophony split?

**For.** The inputs are far from RGB internet video: three synthetic ΔT channels and 48 px crops scaled up 4.7×. The
remaining misses ([experiments.md](experiments.md) §9) are faint animals (0–2 K contrast: 80.7% track accuracy against
87–89%) and small, far animals, which is where an RGB prior is least likely to help. LeVJEPA is cheap enough to
pretrain on one 3090. Its v2 code is MIT, so weights trained here don't inherit the CC BY-NC licence on the released
checkpoint.

**Against.** Pretraining would see the same ~172k official-train tracks that fine-tuning already sees with labels, so
the only thing it adds is a prior learned without labels. The paper reports no fine-tuning results. On motion probes it
trails V-JEPA 2: 40.4 against 42.5 on SSv2 for ViT-B at matched FLOPs, and 68.9 against 74.6 on the authors' video
suite for the released ViT-L. Its loss only reaches the readout token, while TVAC's head reads every patch token.

**Expectation:** within about a point of v6. A gain big enough to clear the bar below would be a surprise.

## Held fixed

- **Pretraining data:** `tubes.npy` from the v6 run (official-train pool, v3 three-channel tubes, 48 frames at 56 px).
  Labels are not used. No official-test clip, from either the dev or the held-out half, enters pretraining.
- **Fine-tune:** v6's command line exactly (`--val none --labels hdf5 --inputs v3 --loss logit-adjusted
  --trainable-blocks 12 --layer-decay 0.85 --train-stem --planned-epochs 2 --physics-token`, seed 0). Only the
  backbone changes.
- **Scoring:** `evaluate.py --no-physics --tune-on dev --score-dev --score-heldout`, on the published protocol
  (`--no-demote`) for the bar, with demotion also reported. Each arm's held-out half is scored once, after its
  checkpoint has been chosen on dev.

## Stage 0: plumbing (no decisions)

1. Add `third_party/levjepa` as a submodule, pinned to a commit of MLO-lab/LeVJEPA. Use only `model.py`, `loss.py`
   and `train.py` (all MIT); `legacy/` and `eval/datasets.py` carry CC BY-NC code.
2. Add `scripts/pretrain_levjepa.py`. It reuses LeVJEPA's `Encoder`, `Projector`, `SIGReg`, loss step and WSD
   schedule. In place of the Lance store and episode sampler, it reads `tubes.npy` directly, one tube per sample, with
   32 frames drawn using `augment.train_view`'s temporal jitter (span 0.6–1.0, frame drop 0.1). Frames stay whole
   (56 px) with all three channels.
3. Change the view builder for thermal input. Keep the random crops and the horizontal flip. Drop brightness,
   saturation and greyscale jitter, because they mix three channels that mean different things. On local views,
   apply the fine-tune's ΔT gain (0.85–1.15) and offset (±0.3 K) to channel 0 instead.
4. Add `tvac/models/levjepa.py` with the same interface as `vjepa.py` (`build_encoder`, `load_pretrained`,
   `pooled_tokens`, `embed_dim`), and `--backbone {vjepa2.1,levjepa}` and `--backbone-checkpoint` on `train.py` and
   `predict.py`, recorded in the run like `--size`.
   - `pooled_tokens` maps 32 frames to (b, 32, 14, 14, 768), pools 2×2 in space and averages frame pairs, giving
     (b, 16·49, 768). `TokenHead` and its token count stay as they are.
   - Add activation checkpointing to the encoder blocks for fine-tuning.
   - Map layer decay onto `blocks.N`, with `patch_embed` at the bottom and `readout` and `norm` at the top.
5. Attention: causal, with a 32-frame window (the whole clip), in both pretraining and fine-tuning.

Smoke tests, on a few items first:

- Pretrain on 50 tubes for 300 steps. The loss should fall, and the readout's per-dimension std on 1,024 held-back
  tubes should stay away from zero.
- Run `train.py --backbone levjepa --max-steps 20` from a random init to check shapes, memory at batch 16 × accumulate
  2, and step time against V-JEPA 2.1. Expect about 2×: one token per frame gives 32 × 196 = 6,272 tokens per track,
  against 3,136 for V-JEPA 2.1, which makes one token per two frames.
- Measure pretraining throughput at batch 64 and 128, then record the pretraining budget in Amendments before stage 1:
  the lesser of 50k steps at batch 128 and 48 GPU-hours per config.

## Stage 1: pretrain and screen (chosen on dev)

Two configs. Everything not listed stays at LeVJEPA's `config.yaml` defaults: AdamW 4e-4, WSD, λ 0.06, EMA 0.9998,
4 local views, projector 2048 → 256.

| config | tokens kept per view | local crop area | why |
|---|---|---|---|
| A | 0.05 (10 of 196 global) | 0.02–0.4 | the paper's defaults |
| B | 0.25 | 0.1–0.5 | a 12 px bird covers ~10 of the 196 global tokens; at 0.05 a frame keeps about half of one |

**Screen.** Run each config's EMA encoder, at half-way and at the end (4 encoders), through lp1 of the v6 recipe
(frozen encoder, head only) and score it on dev. Re-score v6's own lp1 (78.6 on dev as published) with the current
`evaluate.py`, so both arms share one protocol.

- **Pick:** the encoder with the highest dev mean recall goes to stage 2.
- **Kill:** if the best is more than 5 points below v6's lp1 on dev, stop. v6's fine-tune added 7 points over its
  probe (78.6 → 85.8), so a backbone starting 5 behind would need its fine-tune to gain more than 12.
- **Optional, informational:** the released LeVJEPA-1.5-Large (RGB, CC BY-NC) through the same lp1. This shows whether
  a thermal prior beats an RGB one from the same method. No decision rests on it.

## Stage 2: decision run (dev chooses, held-out decides)

Fine-tune the chosen encoder with v6's command line plus `--backbone levjepa`: lp1, ft1 and ft2 on one cosine
schedule. Keep whichever of ft1 and ft2 is higher on dev, as for v6. Score the held-out half once and compare it with v6
ft2 using the paired camera bootstrap (the 44 named sites and 69 location-0 batches, 300 resamples), from unrounded
scores.

**Bar.** The thermal backbone is adopted only if all three of these hold:

1. Held-out mean recall is at least v6 + 1.5 (83.8 → 85.3) and the lower end of the paired interval is above 0. The
   1.5 is there because each arm is one seed, and §10 puts single-seed noise at about 1.5 points.
2. Neither sensor drops by more than a point: Lepton 3.5 at least 83.1 (v6 84.1) and Lepton 3 at least 84.5 (v6 85.5).
3. Held-out macro F1 is at least 79.0 (v6 80.0), so the gain doesn't come from over-calling rare classes.

**Outcomes:**

- **All three hold:** adopt. The thermal backbone becomes v7's starting point.
- **Gain between +0.5 and +1.5, or interval crossing 0, with 2 and 3 holding:** run seed 1 for both arms (v6 and the
  thermal backbone), then apply the same bar to the two-seed means. The interval resamples cameras with both seed
  pairs in each resample. This extension can be used once.
- **Otherwise:** stop and record the result as §11 of experiments.md.

## Reported, not decided on

- Per-class recall, and per-bucket results for the faint (0–2 K) and small (rodent ↔ hedgehog at 9–20 px) tracks of
  §9, where an in-domain prior should help most if it helps anywhere.
- The stage 1 screen: lp1 dev scores for both configs at both checkpoints.
- Clip-level F1 and the named-sites table.
- Cost: pretraining GPU-hours, time per fine-tuning epoch, and inference time per 1,000 tracks, each against v6.

## Out of scope

- **More unlabelled thermal footage** (Cacophony's archive, beyond LILA). This is where in-domain pretraining usually
  pays off, and it's worth asking for only if stage 2 shows a gain.
- **ViT-L, or continuing from the released RGB checkpoint:** §3 found ViT-L to be noise, and that checkpoint is
  CC BY-NC.
- **Pretraining on whole 160×120 frames:** §1 showed that full scenes learn the site, not the animal.
- **Streaming or on-camera use of the causal encoder:** TVAC classifies finished tracks.

## Budget (RTX 3090)

| stage | estimate |
|---|---|
| 0 | 1–2 days of code and smoke tests |
| 1 | 2 configs × ≤ 48 GPU-h of pretraining, plus 4 lp1 runs at ~2–3 h each (about twice v6's 70 min) |
| 2 | lp1 + 2 fine-tuning epochs at about twice v6's ~10 h, so ~20 GPU-h; a second seed for both arms adds ~30 h |

That is about 6 GPU-days in all, or about 7 with the second seed. Stage 0 replaces the 2× figures with measured ones.

## Amendments

None yet.
