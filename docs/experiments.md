# Experiment log

What was tried, in order, and what it showed. Numbers in different sections are **not** directly comparable: the
class set, data subset and split changed as the project went on. Each section states its setting.

## 1. Label-free embeddings (EmbeddingGemma 2)

Setting: 600 clips, 12 classes, kNN with sites held out (chance 0.08).

| input | accuracy |
|---|---|
| 48 px greyscale track crop, 32 frames | **0.44** |
| full scene | 0.33 (learns the site, not the animal) |
| inferno palette, adaptive crop, filtered video | 0.36–0.38 |
| context/motion text added into the embedding | worse (embeddings collapse, pairwise cosine 0.98) |

An automated search over the embedding pipeline reached 0.50–0.52 on its dev split (mean-centring, background-patch
site removal, multi-scale crops). Removing per-site directions hurt, because site and species are entangled: 41% of
clips match their site's majority species. **Verdict:** a label-free embedding plateaus around 0.5, so the project
switched to supervised, track-level classification.

## 2. Frozen backbones + physics (MP4 inputs)

Setting: our site-disjoint split, capped subset, balanced accuracy.

| model | balanced accuracy |
|---|---|
| track physics (points only) | 0.40 |
| + blob size, contrast, gait | 0.57 |
| DINOv2-B attentive probe | 0.62 |
| V-JEPA 2.1 ViT-B attentive probe | **0.69** (best single model; motion matters) |
| late fusion physics + V-JEPA | 0.727 |

A learned input adapter (tone curve, 1→3 channels, trained end-to-end through frozen V-JEPA) gave no gain
(validation 0.65 vs 0.66). V-JEPA is robust to how the input is presented.

## 3. Raw HDF5 inputs

Setting: 4,910-track frozen iteration set, 5-seed ensembles, fused balanced accuracy, paired site bootstrap.

| change | effect |
|---|---|
| raw HDF5 fixed-scale ΔT crops instead of MP4 | baseline 0.732 → 0.743 (5 seeds) |
| **32 frames instead of 16** | **+0.018 (0.761)**: time is the lever |
| 64 frames | 0.753 (plateaus at 32) |
| ViT-L, B+L, 4-view TTA, view augmentation | 0.756–0.764: noise |
| true-box crops / 96 px context | −0.010 / −0.039 |
| fixed-rate stride-2 windows | −0.032 (uniform whole-track sampling wins) |
| full-token attentive head (all patch tokens) | fused 0.794 vs 0.761 (+0.034) |
| input resolution 112 / 160 / 224 / 288 px | 0.771 / 0.777 / 0.794 / 0.796 → 224 |
| clip pooling + visit smoothing (±5 min) | +0.018 |
| label smoothing 0 / 0.1 / 0.2 / 0.3 | 0.1 best (0 is −0.013) |

Per-site prior adaptation (EM) hurt on the Cacophony split (−0.030), so it was dropped.

## 4. Fine-tuning

A pre-registered hedge on both-train tracks (fine-tune only if the fused gain is ≥ +0.015 with CI > 0):

| | V-JEPA alone | fused |
|---|---|---|
| frozen | 0.753 | 0.777 |
| top 8 blocks fine-tuned | 0.796 (+0.043 [+0.020, +0.064]) | 0.799 (+0.023 [+0.006, +0.043]) |

Result: go. The recipe: LP-FT, layer-wise LR decay 0.75, encoder LR 5e-5, head LR 3e-4, EMA 0.999, temporal and
spatial augmentation, ΔT gain/offset jitter, and a sampler weighted by 1/√(class count) × 1/√(site-class count).
Training runs one epoch at a time and continues only if validation gains ≥ +0.005.

**v1** (11 classes) scored 0.851 on our split, but its class list dropped Cacophony's sub-labels (rat/mouse,
stoat/ferret, rabbit/hare, kiwi variants). **v2** fixed this with Cacophony's own mapping (17 classes).

v2 found a validation-split bug: site-random validation put most kiwi and wallaby in validation. Classes at fewer than
15 sites are now split by clip (15%), the rest by greedy site assignment (≤ 20% per class).

v2 results as first published (metadata labels): 77.2 on the Cacophony split, 72.1 on ours. **B** (all of
Cacophony's training split): 81.7. [results.md](results.md) has them on the current protocol.

## 5. False positives

Once V-JEPA is fine-tuned the physics model adds little (validation weight 0.1 for v2, 0 for B). The main remaining gap was false-positive
(82 vs Cacophony's 97).

- An error gallery of 110 confident errors showed ~10% label errors, mostly human/vehicle and bird. Labels are not
  the main barrier.
- A false-positive gallery of 71 confident false-positive "errors": 45% partial tracks, 34% animal elsewhere in the
  frame, 20% box really on an animal, 1 genuine model error on noise.
- A false-positive gate reached 98% false-positive recall but cost insect and vehicle recall; mean recall was flat.

**Verdict:** the gap comes from the tracker and the labelling convention. The false-positive class should only cover
genuine tracking failures.

## 6. Tracking and labels

| attempt | result |
|---|---|
| diagnostics on Cacophony's tracker | 7.2% fragmentation, 10% duplicate or overlapping tracks |
| new classical tracker from scratch | failed: 77.5% / 67.8% animal-frame coverage, 2–4× too many tracks |
| **repair** of Cacophony's tracks (heat change-point split, fragment merge, flags) | 99.8% animal-frame coverage, 0 bad merges in 121 |
| label transfer onto repaired tracks | 93% precision on false-positive → animal flips in the gallery votes; a blind review later showed heat-only flips are mostly wrong where V-JEPA disagrees |
| full-frame V-JEPA animal-ness | AUC 0.985 per tubelet, 0.97 on Tim's "box on animal" votes |

See [labels.md](labels.md) for the rules and the provenance ledger.

## 7. Retraining on repaired labels

Setting: Cacophony's official test split, scored against Cacophony's own HDF5 human tags, called **original labels**
from here on. LILA's metadata JSON, which the earlier sections use, collapses "bird/kiwi" to "bird"; that relabelled
1,475 kiwi tracks as bird (1,167 training, 308 test), and it is why B's 81.7 as first published is 81.5 here. This
section uses B re-predicted from track crops with crop-based validation views; [results.md](results.md) uses B's saved
probabilities (tube-centre validation views), which tune slightly differently (81.6 there vs 81.8 here with the insect
fold). Insect calls count as errors in this section. Intervals are the site bootstrap of [results.md](results.md), with
one caveat the next section explains: location 0 is a single "site" holding 77% of the test tracks, so intervals on this
split are coarse. Sections 7–9 were produced with the research scripts in the thermalmap workspace
(`retrain_compare.py`, `decision_layer.py`, `tracker_quality.py`), not with `evaluate.py`; [results.md](results.md) has
the numbers on the current protocol.

Three arms, one run each, the same recipe for two fine-tuning epochs, post-processing tuned per model on validation:

| model (ft2) | training labels | mean recall | Δ vs B (from unrounded scores) |
|---|---|---|---|
| B | LILA metadata labels | 81.5 | — |
| ledger v2 | repaired pieces with ledger v2 labels | 82.8 | +1.2 [−0.2, +3.2] |
| kiwi fix | original labels on Cacophony's tracks | 81.3 | −0.2 [−1.9, +1.9] |

Scored instead on ledger-v2 pieces with ledger labels, B 81.8 → ledger v2 82.7 (+0.9 [−0.4, +2.2]). The pre-registered
bar (≥ +1.0 on ledger labels with CI > 0, and ≥ −1.0 on original labels) was not met. The ledger model's gain is kiwi
(81 → 97, the tag fix: B trained on 300 kiwi-tagged tracks, the kiwi-fix arm on 1,228, validation excluded) and sheep
(33 → 54, n=123); it loses 3 points of false-positive and bird, the two largest classes. With one run per arm and a
known run-to-run swing of ±3 on false-positive, the bar decides: ledger labels were not adopted for training. The
kiwi-fix arm is B retrained with the kiwi tags corrected; its headline is flat because deer (n=75, mostly one camera)
swung 44 → 27 between runs. Its validation mean recall was still rising at epoch 2 (+1.3 points), so it continues under
the +0.5-point rule.

## 8. Post-processing levers

Setting as in 7, B and kiwi-fix models at ft2. Levers were fitted or screened on validation first; the test numbers
are confirmations, quoted so the reader can see what did and did not transfer.

| lever | result | kept |
|---|---|---|
| insect call scored as false-positive (a scoring convention, not a model change: Cacophony's published table has no insect column) | +0.3, false-positive +4.5 | yes, `metrics.fold_insect` |
| per-class decision biases in place of the single prior knob τ | B +0.7 [+0.1, +0.9], kiwi fix +0.3 [−0.4, +0.5] on test; held-out validation site halves +0.1 to +0.3 | tested on v7 and rejected (section 12) |
| cold false-positive gate: track never ≥ 1 K above the frame median, or two-sided local contrast below 1 K | validation chooses no gate; a +0.1 seen on test halves did not transfer | no |
| horizontal-flip test-time augmentation | +2.1 on 480 validation tracks; through fusion on the full test B −0.1 [−0.5, +0.6], kiwi fix +0.1 | no |
| peak-mass 32-frame window instead of 32 frames spread over the track | −2.9 on the same 480 validation tracks; the whole trajectory is signal | no |
| ΔT gain views ±15% | 2.5–3.8% of calls change on those 480 tracks, ensembles +0.2 at most | no; the model is scale-robust |
| physics side model: smaller trees, more of them (31 leaves, 1,200 trees at 0.03), without the recording month and the clip's count of human-tagged tracks | alone: validation 57.6 → 57.4, Cacophony test 54.7 → 55.9 (+1.1 [−0.3, +2.5]); the month adds about 1.5 on validation (cameras shared with training) and nothing on test, and drives wallaby over-calls | opt-in, `evaluate.py --physics-model tuned`; gain not established |
| physics token without the tracker's mass and box sizes and the absolute and ambient temperatures (the old tracker records mass 0: 64% of the Cacophony test; absolute temperatures stand in for place and season; 77% of the test is location-less site 0) | head-only on v3 ft1, the eight set to their training median: site-0 Lepton 3.5 test birds 52.0 → 58.7 (150 birds), site-0 mean recall 82.9 → 81.0 (640 tracks), named sites 83.0 → 83.1 (298); no other token feature shifts with the tracker version (within-class median shift ≤ 0.14 IQR, mass 1.6–3.4) except the sensor flags, because old-tracker clips are mostly Lepton 3. Chosen from error analysis on the Cacophony test, so a retrained test score is selected on test | yes, `physics.NOT_IN_TOKEN`; retrained as v6 ([results.md](results.md)) |
| post-processing tuned on the dev half for macro-F1 instead of mean recall, v6 ft2, with τ allowed below 0 (adding the prior back, since the logit-adjusted loss already favours rare classes); research code only (thermalmap `runs/v6_f1`, scored by `runs/v6/precision_f1.py`) | dev picks τ = −0.9; held-out precision 78.3 → 80.8, recall 83.8 → 81.3, F1 80.0 → 80.2 (+0.2 [−1.2, +3.2]); Lepton 3.5 F1 −0.4 [−2.1, +3.2]; deer recall 37 → 16 | no on v6; later shipped as `evaluate.py --objective f1` on v7 (+1.9 F1, section 12) |
| low-confidence wallaby and penguin calls moved to the track's next class (`FusionParams.demote`, one threshold tuned on the dev half for macro F1 after the recall-tuned settings), v6 ft2 | dev picks 0.8; held-out F1 80.0 → 81.8 (+1.9 [+0.4, +2.5]), precision +2.3 [−0.1, +2.8], recall +0.2 [−0.8, +1.1]; 1.6% of calls change; kiwi deliberately not demoted (its recall would fall 93 → 82) | yes, shipped in `fuse.tune`; the published tables keep it off |
| per-camera class-mix re-estimation (Saerens EM over a camera's own probabilities, damped; a camera = the site or a run of location-less clip ids), tuned with the recall-stage settings | dev picks 0.5 with τ 0.7 and trust 0.7; held-out F1 +1.0 [−0.7, +3.0], recall ±0, Lepton 3.5 recall −3.1 [−4.6, +0.2]; the 4 × 4 surface (thermalmap `runs/v6_fuse/grid.out`) shows 0.25 would have done better on held-out, but dev does not pick it | no; not established, and it costs Lepton 3.5 recall |
| temperature calibration of v6 ft2's probabilities before pooling (the idea of Cacophony's `classify-fit` branch), the whole post-processing re-tuned on dev for each T in 0.5–2.0, T chosen by dev clip-level F1 | T = 1 wins (dev clip F1 75.6; 1.2 ties); from T = 1 up the tuned gate threshold falls (0.8, 0.7) and is off from 1.5, and the prior knob moves with T, so the gate, prior knob and demotion already absorb a temperature; held-out unchanged by construction (thermalmap `runs/v6_fuse/temperature.out`) | no |
| test views cut like the validation views (centre 48 px of the clamped 64 px tube) instead of 48 px crops cut directly; kiwi-fix ft3 and results.md's B | kiwi-fix −1.4 [−4.2, +0.5], B −0.8 [−2.6, +0.0]; on tracks where only the window differs, −1.4 [−3.0, +0.2] and −1.0 [−2.6, −0.2] | no |

The bias fit is coordinate ascent on validation mean recall with an L2 pull toward the τ solution, and classes with
fewer than 150 validation tracks stay at τ. An earlier attempt with 17 free offsets overfit ([results.md](results.md));
the held-out numbers above are what the constrained version is worth.

Validation views are the centre 48 px of a 64 px tube, and training views are augmented crops around that same centre;
both the tube and a directly cut 48 px crop are clamped to the frame, so for a box centre within 32 px of an edge the
tube view sits up to 8 px further in, and an animal near the edge lands near the view's border (for a box centre within
8 px of the edge, the centre itself falls outside the view). The tube also keeps at most 96 frames, so for tracks with
more than 96 usable boxes the 32 frames picked differ as well. Only 10% of test tracks get identical inputs either way.
Rebuilt from the HDF5 clips, the tube-style views match B's stored validation views exactly on 2,000 sampled tracks.
They were used for kiwi-fix's validation and test (its published validation views were direct crops) and for B's test
(its validation views were already tube-framed). The half of the test set with at most 96 usable boxes uses the same
frames in both arms, so only the window differs there; it shows the same drop (kiwi-fix 81.8 → 80.4, B 80.6 → 79.5).
The intervals resample camera units with location 0 split into clip-id batches (1,000 resamples for the halves). The
published test path is kept. Whether training on direct-crop framing would help is untested.

## 9. Where the misses are

Setting: official test split, kiwi-fix ft2, original labels, insect calls counted as errors. "Accuracy" below is
per-track accuracy within a bucket; "recall" is per class.

- **Location 0 is LILA's no-location bucket:** 77% of the official test (23,206 tracks, 15,252 clips, ~76 batches of
  consecutive clip ids). This is the "79% of test tracks at training locations" of [results.md](results.md). A
  background fingerprint per clip (first and last frame, 32×24, correlation) matches 5.4% of those clips (6.6% of
  tracks) to a training camera above a strict threshold, against a 1.8% floor measured on named-site test clips matched
  to training clips of *different* named sites; the matches sit in vehicle, wallaby and insect. We read this as mostly
  unseen cameras and no evidence that B's margin over Cacophony is camera leakage. It also means the site bootstrap
  resamples location 0 as one unit; [results.md](results.md) gives intervals with it split into camera batches.
- **The tracker does not limit animal recall.** Boxes sit on the hot blob (median cover 1.00, centroid 1–3 px off)
  for every class but penguin crowds; track accuracy is 85–90% in every box-defect bucket and 83% for clean boxes,
  and the clean-box tracks are the small, far animals. Splits, fragments and cold tails cost nothing measurable. The
  false-positive class is a different matter (section 5): 40% of false-positive tracks are phantoms with nothing ≥ 1 K
  in any frame, and 17% of those are mis-called. On this evidence a detector of our own is not worth building.
- **Remaining misses:** small far animals (12 px birds and rodents), single cameras (site 134 holds 181 of 841
  mustelids at 32% recall; mustelid is 75% elsewhere), data-starved classes (99 deer training tracks), rodent ↔
  hedgehog at 9–20 px, and one location-0 scene where "bird" tracks are called kiwi (label check pending).
- **Faint animals:** tracks with 0–2 K of contrast are 15% of animals and score 80.7% track accuracy against 87–89%
  above 2 K; on the fixed −2…+14 K input window they occupy 32 grey levels. A candidate fix is a three-channel input
  (fixed ΔT, per-track contrast stretch, background-subtracted). A learned 1→3-channel adapter on the frozen model
  gave nothing (section 3), so a fair test needs a fine-tune.
- **Against the 2020 Auckland I3D report** ([PDF](https://www.cacophony.org.nz/s/Species-Classification-in-Thermal-Imaging-Videos.pdf):
  91.6% accuracy over 13 classes on a random 1,500-clip hold-out, each clip trimmed to its 45 highest-mass frames):
  under their 13 classes on our unseen-camera test, B scores 86.2% track accuracy (87.1% on tracks ≥ 45 frames) and
  83.5 mean recall against their 83.1. Different data, so a comparison of protocols, not of models; theirs is not
  released.

## 10. Training-view augmentation

v6 recipe and inputs, seed 0, scored against v6's own lp1 and ft1 re-fused under the current protocol (demotion on,
dev-tuned), so the pairs differ only in the training views. One seed: differences under about 1.5 points are noise.

| profile | result | kept |
|---|---|---|
| `--augment strong` (gain 0.5–1.25, offset ±0.5 K, noise ≤ 0.25 K on the fixed-ΔT channel, blur ≤ 0.8 px; the profile and flag were added in #59 and removed in #61 after this result), lp1 then ft1 | model alone, held-out: probe −0.9 [−1.9, +0.3], ft1 −0.6 [−1.4, +0.7], ft1 on Lepton 3.5 −1.2 [−2.1, −0.3], on Lepton 3 ±0; dev probe +1.8 [−0.1, +4.5], dev ft1 +0.5 [−1.6, +1.9]. After post-processing, held-out ft1 −0.7 [−1.4, +1.4], Lepton 3.5 −2.0 [−3.7, +0.1], Lepton 3 +1.6 [−0.3, +2.4]. Per class, model alone, ft1: hedgehog on Lepton 3.5 (the target) 74.5 → 75.8 on 525 tracks, deer 58 → 42 on 38, mustelid 70 → 61 on 90, rodents and possum −1 to −2 on both sensors (thermalmap `runs/aug_strong/compare_{lp1,ft1}.out`, `per_class_ft1.out`) | no: no gain anywhere that clears the noise, and the one interval that does is a loss on Lepton 3.5 |

## 11. Foveated pooling and tighter minimum crop window (v7)

Same training split, loss, physics token (`71` columns), layer-wise decay (`0.85`), and 1+2 epoch cosine schedule as
`v6`, adding `prepare.py --min-window 32` (zooming 1.5× closer on small animals ≤ 22 px), `--pool foveated` (`1,216`
video tokens: centre `6×6` patches kept `1×1`, outer border `2×2`-pooled), `--keep-tokens 0.5` in `ft1` / `1.0` in `ft2`,
and `--compile`. Single seed (`s0`, `runs/v7_s0` archived in Cloudflare R2):

- **Training:** `5,367` optimiser steps per epoch on 171,771 pool tracks; loss `2.87 → 1.03` (`lp1`), `1.28 → 0.82`
  (`ft1`), `0.77 → 0.70` (`ft2`).
- **Model alone (argmax, no pooling or prior correction):** `cacophony-heldout` recall **83.4** (`78.9` P, `80.3` F1),
  up `+1.6` over `v6`'s `81.8` (`cacophony-dev` `81.7`).
- **After `evaluate.py --tune-on dev` (`w=1, clip_beta=2, visit_beta=1, tau=0.4, trust=0.8`):**
  - Default protocol (`demote=0.8` on wallaby and penguin): `cacophony-heldout` **85.0** `[82.7, 92.2]` recall, `80.1` P,
    **82.0** F1 (Lepton 3.5: `84.2` R / `80.3` P / `81.8` F1; Lepton 3: `87.8` R / `86.0` P / `86.2` F1; clips `85.3` R /
    `78.5` P / `80.6` F1; visits `86.8` R / `78.0` P / `81.0` F1). On Lepton 3.5, `mustelid` recall rises from `67` to
    `73` and `deer` overall from `37` to `45`.
  - Without demotion (`--no-demote`, like-for-like with `v6`'s published table): `cacophony-heldout` `84.5` `[82.5, 91.7]`
    recall, `76.7` P, `78.9` F1 (Lepton 3.5: `85.4` / `77.5` / `79.4`; Lepton 3: `86.1` / `85.0` / `84.5`; `cacophony-dev`
    `87.1` R).

## 12. Prior restoration (`τ < 0`), per-class biases, and abstention on v7

Zero-GPU post-processing checks on `runs/v7_s0/ft2_test_probs.npz` resolving three open threads:

- **One negative-capable prior knob (`evaluate.py --objective f1`, `F1_TAU_GRID` ∈ `[-1.5, 1.5]`):** Because `v6`/`v7` train
  with `--loss logit-adjusted` (subtracting `log prior` in the loss), restricting `TAU_GRID ≥ 0` prevented post-processing
  from restoring the natural class prior on uncertain tracks. Tuning `--objective f1 --no-demote` on `cacophony-dev`
  selects `w=1, clip_beta=2, visit_beta=1, tau=-1.0, trust=0.8, demote=0.0`, adding **`+1.9 [+0.4, +4.8]`** held-out
  macro-F1 over recall-tuned `v7` (`83.9` vs `82.0`; macro precision `85.2`, recall `84.1 [81.7, 89.0]`; Lepton 3.5
  `85.9 / 84.0 / 83.5`; Lepton 3 `89.2 / 86.1 / 86.6`; clips `85.0 P / 83.6 R / 83.4 F1`, `+2.8 [+0.4, +6.1]` clip F1;
  visits `85.7 P / 84.6 R / 84.7 F1`, `+3.7 [+1.3, +7.3]` visit F1) with no class-specific demotion rule. Kept as
  `--objective f1` (`fuse.tune(..., objective="f1")`).
- **16 per-class decision biases:** On a 2-fold camera-unit split inside `cacophony-dev` (82 camera units, `6,747` /
  `8,330` tracks), coordinate-ascent per-class biases scored `81.6` track F1 / `80.6` clip F1 against `82.4` / `81.3` for
  the single negative-`τ` knob — overfitting rare dev classes (`penguin` `n=7`). Not shipped.
- **Species-report abstention on Lepton 3.5:** Adding a confidence abstain threshold (`pred < thr` marked unidentified)
  on top of `--objective f1` reaches `89.7%` track precision at `79.9%` recall (`6.0%` abstained at `thr=0.80`; clip
  precision `81.6%` at `79.6%` recall), whereas dev-fitted per-class thresholds overfit (`target 0.85` drops held-out
  recall to `74.6%` at `89.8%` precision). The remaining ~3.7-point Lepton 3.5 precision gap to `server-v1.2` as
  deployed (`93.4` at `79.9` recall) sits in data-starved `deer` and unseen location-0 cameras rather than decision
  thresholds.

## Open threads

- Check the ported camera-unit intervals and clip/visit scores (`tvac.evaluation.cameras`, `tvac.evaluation.clips`,
  both printed by `evaluate.py`; `scripts/compare.py --clips` pairs two runs at the clip and visit levels too)
  against the research scripts' numbers in [results.md](results.md) on the saved predictions, and add single-run
  intervals for the clip and visit scores in `evaluate.py`.
- Ask Cacophony whether server-v1.2's training set includes LILA's official test clips.
- Use animal-ness inside tracker association (stage 3b).
- Cut training tubes so that their centre 48 px is the direct test crop (padding past the frame edge instead of
  shifting the window) and retrain. Section 8's framing test suggests, but does not show, that this framing is better
  for training too.
- Pretrain a ViT-B with LeVJEPA on TVAC's own thermal tubes and fine-tune it with the v6 recipe; pre-registered in
  [levjepa_plan.md](levjepa_plan.md).
- Run Stage 2 of TVAC v7: train seeds 1 and 2 (`runs/v7_s1`, `runs/v7_s2`) with the same `v7_s0` recipe and
  combine them via `scripts/ensemble.py` into `runs/v7_ens` (single-seed `v7_s0` results are in section 11 and
  [v7_plan.md](v7_plan.md)).
