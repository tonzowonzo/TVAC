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

v2 results: 77.2 on the Cacophony split, 72.1 on ours. **B** (all of Cacophony's training split): 81.7. See
[results.md](results.md).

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

Setting: Cacophony's official test split, scored against Cacophony's own HDF5 tags (LILA's metadata JSON collapses
"bird/kiwi" to "bird", which had hidden 210 test kiwi), 16-class mean recall, insect calls counted as errors. Three
arms with the same recipe, two fine-tuning epochs each, the same post-processing tuned per model on validation:

| model (ft2) | training labels | mean recall | Δ vs B |
|---|---|---|---|
| B | Cacophony metadata labels | 81.5 | — |
| ledger v2 | repaired pieces with ledger v2 labels | 82.8 | +1.2 [−0.2, +3.2] |
| kiwi fix | Cacophony HDF5 tags on the original tracks | 81.3 | −0.2 [−1.9, +1.9] |

The ledger-v2 gain is kiwi (81 → 97, the tag fix) and sheep (33 → 54, n=123); it costs false-positive −3 and
bird −3, the two largest classes, so ledger labels were not adopted for training. The pre-registered bar (+1.0 on
ledger labels with CI > 0 and ≥ −1.0 on original labels) was not met. The kiwi-fix model is B with kiwi corrected;
its headline is flat because deer (n=75, mostly one camera) swung 44 → 27 between runs. Its validation was still
climbing at epoch 2 (+0.013), so it continues under the +0.005 rule.

## 8. Post-processing levers

Setting as in 7, B and kiwi-fix models at ft2. Each lever was fitted on validation and cross-fitted before test.

| lever | result | kept |
|---|---|---|
| insect call scored as false-positive (Cacophony's published table has no insect column) | +0.3, false-positive +4.5 | yes, `metrics.fold_insect` |
| per-class decision biases in place of the single prior knob τ (coordinate ascent on validation mean recall, shrunk toward τ, classes with ≥ 150 validation tracks) | B +0.69 [+0.12, +0.85], kiwi fix +0.27 [−0.40, +0.51]; held-out site halves +0.1 to +0.3 | modest; refit on the final pipeline |
| cold false-positive gate (track never ≥ 1 K above the frame median, or two-sided local contrast) | validation picks no gate; the +0.14 seen on test halves does not transfer | no |
| horizontal-flip test-time augmentation | +2.1 on a 480-track validation sample; through fusion on the full test B −0.14 [−0.47, +0.57], kiwi fix +0.09 | no |
| peak-mass 32-frame window instead of 32 frames spread over the track | −2.9 on 480 validation tracks; the whole trajectory is signal | no |
| ΔT gain views ±15 % | 2.5–3.8 % of calls change, ensembles +0.2 at most | no; the model is scale-robust |

## 9. Where the misses are

Setting: official test split, kiwi-fix ft2, HDF5-tag labels.

- **"Site 0" is LILA's no-location bucket:** 77 % of the official test (23,206 tracks, 15,252 clips, ~76 camera
  batches by clip id). Background fingerprints of every clip show 5.4 % of those clips (6.6 % of tracks) matching a
  training camera above a strict threshold, against a 1.8 % false-match floor, concentrated in vehicle, wallaby and
  insect. The split is mostly unseen cameras; B's margin over Cacophony is not camera leakage.
- **The tracker is not the limit.** Boxes sit on the hot blob (median cover 1.00, centroid 1–3 px off) for every class
  but penguin crowds; recall is 85–90 % in every box-defect bucket and 83 % for clean boxes, which are the small far
  animals. Splits, fragments and cold tails cost nothing measurable. 40 % of false-positive tracks are phantoms
  (nothing ≥ 1 K in any frame) and 17 % of those are mis-called. A detector of our own is not worth building on this.
- **Remaining misses:** small far animals (12 px birds and rodents), single cameras (site 134 holds 181 of 841
  mustelids at 32 % recall; mustelid is 75 % elsewhere), data-starved classes (99 deer training pieces), rodent ↔
  hedgehog at 9–20 px, and one site-0 scene where "bird" tracks are called kiwi (label check pending).
- **Faint animals:** tracks with 0–2 K of contrast are 15 % of animals and score 80.7 % against 87–89 % above 2 K;
  on the fixed −2…+14 K input window they occupy 32 grey levels. A three-channel input (fixed ΔT, per-track
  contrast stretch, background-subtracted) is the untested fix.
- **Against the 2020 Auckland I3D report** (91.6 % accuracy, 13 classes, random split, each clip trimmed to its 45
  highest-mass frames, 1,500 hold-out clips): under their protocol on our unseen-camera test we score 86.2–87.1 %
  accuracy and tie on mean recall (83.5 vs 83.1). Their model and split are not released.

## Open threads

- ft3/ft4 of the kiwi-fix model, continuing while validation gains ≥ +0.005.
- Refresh the results tables with HDF5-tag labels and the insect fold, from the saved probabilities.
- Per-class decision biases in `fuse`, fitted on validation, once the final model is fixed.
- A fresh fine-tune with the three-channel input and scale-adaptive crops for large boxes.
- A clip- and visit-level species metric against Cacophony's own AI tags (in the ledger), using their visit rules.
- Use animal-ness inside tracker association (stage 3b).
