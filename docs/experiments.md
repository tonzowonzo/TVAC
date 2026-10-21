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

## Open threads

- Rebuild the ledger with the V-JEPA animal-ness gate (full-frame features for the 2,680 affected clips are being extracted).
- A clean animal-ness probe trained on full-frame features from training-split clips (extraction running).
- Use animal-ness inside tracker association (stage 3b).
- Resume B from epoch 2. It was still improving when paused.
