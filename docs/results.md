# Results

## TVAC v8 (2017–2026 Cacophony Archive, 18 Classes, 38,308 Tracks)

TVAC v8 trains directly on The Cacophony Project's expanded **288,281-clip** `.cptv` archive (**663,375** tracks:
`403,051` human-labelled + `170,675` unlabelled training tracks; `89,649` test tracks including all `38,890` tracks of
`test-tracks.json`). Every clip overlapping `test-tracks.json` or LILA's `cacophony-dev` / `cacophony-heldout` is
excluded from training at the clip level. Models use 19 classes (`V8_CLASSES`: Cacophony's 18 production classes plus
`insect`, folded into `false-positive` under 18-class and 16-class scoring) and the 76-feature zero-leakage physics
token (`V8_TOKEN_COLUMNS`, no GPS or YOLO features).

All v8 numbers below are **pure per-track** predictions with untuned Bayes training-prior rescaling (`τ = 1.0`, zero
test-set tuning and no clip pooling or ±5 min visit smoothing) over the **38,308** non-insect labelled tracks across
**140 camera units** (official clip-disjoint `test-tracks.json` split; `95.0%` acc on the 17 strictly unseen sites, `scripts/evaluate_v8.py --prior-tau 1.0`):

### Headline Comparison

| Model | Context | Params | 18-cls Macro P | 18-cls Macro R | **18-cls Macro F1** | **16-cls Macro F1** | **PF2050 Predators F1** | **Overall Acc** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cacophony Prod (CM ref, 39,117) | Per-track | Server | ≤76.8 | 75.7 | ≤71.5 | ≤73.1 | 76.9 | 88.0% |
| **TVAC `v8_L` (`ft3`, +8.3k rare)** | **Causal 5-min Visit (72K, `α=0.60`, default)** | 304M | **84.5** | 89.1 | **84.8** (+13.3) | **86.6** (+13.5) | **92.8** (+15.9) | **94.8%** (+6.8%) |
| **TVAC `v8.3` `convnext-tiny` ($T=32$)** | **Causal 5-min Visit (72K, `α=0.60`, default)** | **16.05M** | 84.3 | 85.2 | **82.7** (+11.2) | **84.3** (+11.2) | **92.2** (+15.3) | **94.6%** (+6.6%) |
| **TVAC `v8.3` `convnext-nano` ($T=32$)** | **Causal 5-min Visit (72K, `α=0.60`, default)** | **9.23M** | 83.9 | 84.6 | **82.1** (+10.6) | **83.7** (+10.6) | **92.0** (+15.1) | **94.5%** (+6.5%) |
| **TVAC `v8.3` `convnext-atto` ($T=16$)** | **Causal 5-min Visit (72K, `α=0.60`, default)** | **2.19M** | 80.6 | 81.8 | **79.0** (+7.5) | **80.9** (+7.8) | **90.5** (+13.6) | **93.7%** (+5.7%) |
| **TVAC `v8.3` `convnext-tiny` ($T=32$)** | Per-track | **15.98M** | 81.3 | 81.4 | **79.0** (+7.5) | **81.0** (+7.9) | **87.9** (+11.0) | **92.2%** (+4.2%) |
| **TVAC `v8.3` `convnext-nano` ($T=32$)** | Per-track | **9.16M** | 80.2 | 80.7 | **78.1** (+6.6) | **80.6** (+7.5) | **87.3** (+10.4) | **92.0%** (+4.0%) |
| **TVAC `v8.3` `convnext-atto` ($T=16$)** | Per-track | **2.12M** | 78.0 | 78.2 | **75.4** (+3.9) | **77.6** (+4.5) | **85.2** (+8.3) | **90.7%** (+2.7%) |
| **TVAC `v8.3` `v8_L` (`ft3`, +8.3k rare)** | **+ Cross-Track (70K)** | 304M | 83.7 | **89.4** | **84.6** (+13.1) | **86.5** (+13.4) | **91.6** (+14.7) | **94.1%** (+6.1%) |
| **TVAC `v8.3` `v8_L` (`ft3`, +8.3k rare)** | Per-track | 304M | 80.3 | 84.0 | **79.6** (+8.1) | **82.0** (+8.9) | **89.0** (+12.1) | **92.4%** (+4.4%) |
| **TVAC `v8.2` `v8_L` + 0.35·`nano`** | **+ Cross-Track (70K)** | 313M | 83.3 | 88.8 | **84.0** (+12.5) | **85.8** (+12.7) | **91.3** (+14.4) | **94.1%** (+6.1%) |
| **TVAC `v8.2` `v8_L` (`ft2`, `τ = 1.0`)** | **+ Cross-Track (70K)** | 304M | **84.4** | 87.2 | **83.7** (+12.2) | **85.8** (+12.7) | **91.3** (+14.4) | **94.0%** (+6.0%) |
| **TVAC `v8.2` `convnext-nano` ($T=32$)** | **+ Cross-Track (70K)** | **9.23M** | 84.2 | 85.2 | **82.8** (+11.3) | **84.7** (+11.6) | **90.0** (+13.1) | **93.4%** (+5.4%) |
| **TVAC `v8.2` `convnext-atto` (403k lbl)** | **+ Cross-Track (70K)** | **2.19M** | 81.7 | 81.8 | **79.3** (+7.8) | **81.1** (+8.0) | **87.6** (+10.7) | **92.4%** (+4.4%) |
| **TVAC `v8_L` (`ft2`, `τ = 1.0`)** | Per-track | 304M | 81.2 | 81.2 | **78.0** (+6.5) | **80.7** (+7.6) | **88.8** (+11.9) | **92.3%** (+4.3%) |
| **TVAC `v8_L` (`ft2`, `τ = 1.0`)** | **+ `clip_pool`** | 304M | 81.1 | **84.2** | **80.0** (+8.5) | **81.6** (+8.5) | **90.8** (+13.9) | **93.3%** (+5.3%) |
| **TVAC `v8_L` (`ft2`, `τ = 0.0` bal.)** | Per-track | 304M | 66.5 | **86.2** | 72.0 | — | 85.1 | 89.7% |
| **TVAC `v8_L` + 0.35·`nano` (`τ = 1.0`)** | Per-track | 313M | **85.7** | 79.8 | **79.0** (+7.5) | **81.3** (+8.2) | **89.7** (+12.8) | **92.8%** (+4.8%) |
| **TVAC `v8_L` + 0.35·`nano` (`τ = 1.0`)** | **+ `clip_pool`** | 313M | 83.7 | 83.7 | **81.0** (+9.5) | **82.6** (+9.5) | **91.2** (+14.3) | **93.7%** (+5.7%) |
| **TVAC `v8.1` `convnext-nano` ($T=32$)** | Per-track | **9.16M** | 80.3 | 78.1 | **76.2** (+4.7) | **78.0** (+4.9) | **86.5** (+9.6) | **91.6%** (+3.6%) |
| **TVAC `v8.1` `convnext-nano` ($T=32$)** | **+ `clip_pool`** | **9.16M** | 81.6 | 81.1 | **77.9** (+6.4) | **79.3** (+6.2) | **88.8** (+11.9) | **92.6%** (+4.6%) |
| **TVAC `v8.1` `convnext-atto` (403k lbl)** | Per-track | **2.12M** | 77.6 | 76.5 | **74.3** (+2.8) | **76.7** (+3.6) | **84.1** (+7.2) | **90.5%** (+2.5%) |
| **TVAC `v8.1` `convnext-atto` (403k lbl)** | **+ `clip_pool`** | **2.12M** | 79.2 | 79.4 | **76.7** (+5.2) | **78.1** (+5.0) | **86.7** (+9.8) | **91.7%** (+3.7%) |
| **TVAC `v8.1` `convnext-atto` (573k semi)** | Per-track | **2.12M** | 76.4 | 76.2 | **73.6** (+2.1) | **75.6** (+2.5) | **84.4** (+7.5) | **90.7%** (+2.7%) |
| **TVAC `v8.1` `convnext-atto` (573k semi)** | **+ `clip_pool`** | **2.12M** | 77.1 | 79.7 | **75.7** (+4.2) | **76.9** (+3.8) | **86.9** (+10.0) | **91.9%** (+3.9%) |

- **TVAC v8.3 `v8_L` (`ft3`, 6,000-step polish on clean `bw16` + 8,331 mined rare unlabelled tracks):** Lifts single-model
  `v8_L` per-track F1 by **+1.6** (`78.0 → 79.6`) and Cross-Track F1 to **84.6 18-cls / 86.5 16-cls / 91.6 PF2050 / 94.1%
  Acc** (surpassing the `v8.2` teacher+nano ensemble), driven by rare-species gains: `deer` **88.0** (+8.9, 91.7% recall),
  `weka` **53.6** (+5.5), `wallaby` **90.7** (+2.3, 95.1% recall), `cat` **92.5**, and `hedgehog` **82.9**.
- **TVAC v8.3 Standalone `ThermalCenterNet` (0.80M, 3.2 MB) + Pi (`convnext-atto`) E2E Benchmark (300 unseen official test clips):**
  Trained on `60,000` strictly non-test `.cptv` clips (`131,717` frames, `96,881` boxes; 15 epochs on H100 BF16 with FP32
  focal loss, `loss 2.02 → 0.368`). Scored end-to-end with zero `.txt` metadata into `convnext-atto` ONNX:

| Pipeline | Track R@30 | Mean IoU | Clip Macro F1 | **PF2050 F1** | Micro P | Micro R | **Micro F1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cacophony `.txt` tracks → `atto` | — | — | 87.9 | **82.9** | 84.0% | 89.0% | **86.4** |
| **v8.3 60k `ThermalCenterNet` (`stride=1`) → `atto`** | **96.0%** | **0.712** | 75.8 | **81.7** | 72.7% | 88.2% | **79.7** |
| v8.3 60k `ThermalCenterNet` (`stride=3`) → `atto` | 94.9% | 0.692 | 73.1 | 75.8 | 69.5% | 87.0% | 77.3 |

  *Takeaway:* `ThermalCenterNet` (`stride=1`) matches `.txt` boxes within **-1.2 PF2050 F1** (`81.7` vs `82.9`) and **-0.8% micro recall** (`88.2%` vs `89.0%`) with zero `.txt` metadata; extra low-threshold background proposals at `score_thresh=0.30` reduce precision (`84.0% → 72.7%`), so existing `.txt` boxes remain slightly stronger when available.
- **Zero-Python Rust Edge Runner (`rust/tvac-edge`) CPU Benchmark (5 real `.cptv` clips, 4 threads, Apple Silicon ARM64):**
  - `FP32 stride=3`: **360 ms cold-start** (vs `1,552 ms` Python, **4.3× faster**), **315 MB peak RSS** (vs `599 MB`, **~2× lower**), **705.8 ms/clip warm** (vs `802.1 ms` Python; non-NN glue `58.6 ms` vs `138.6 ms`, **2.4× faster**).
  - `FP32 stride=1`: **1,399 ms cold-start** (vs `2,132 ms` Python), **1,858.7 ms/clip warm** (vs `2,039.1 ms` Python).
  - Dynamic `QUInt8` shrinks ONNX footprint **3.6×** (`11.3 MB → 3.2 MB`) but is slower than FP32 on ARM64 CPU (`1,085.5 ms/clip` at `stride=3`).
- **TVAC v8.2 Clip-Level Cross-Track Attention (`tvac.fusion.cross_track`, 70.1K params / 276 KB, `< 0.1 ms`):** A
  shared 2-layer residual Transformer trained on 94,234 non-test multi-track clips (using only 19-class log-probs + 8
  clip-relative geometry/time/entropy features, zero site features) replaces hand-coded `clip_pool`, lifting `v8_L`
  to **83.7 18-cls F1 / 94.0% Acc / 91.3 PF2050 F1** (improving over Cacophony Prod on **17/18 classes**, led by
  `mustelid` **96.1**, `rodent` **95.5**, `cat` **92.0**, `possum` **90.8**, `kiwi` **93.1**, `wallaby` **88.4**,
  `deer` **79.1**, `weka` **48.1**). A self-only ablation (disabling neighbor attention) drops `v8_L` back to `79.0` F1 /
  `92.2%` Acc, confirming genuine cross-track reasoning.
- **Same-clip pooling (`clip_pool`, `b=1.0`, `trust=0.8`):** Pools balanced log-probabilities across animal tracks
  within the same clip *before* applying `τ = 1.0` (matching `v7`'s order), keeping high-confidence tracks (`≥ 0.8`)
  unchanged. Uses only single-clip context (no cross-clip visit smoothing).
- **Semi-supervised distillation ablation (`convnext-atto`, 403k labelled vs 573k labelled + unlabelled):** Under uniform
  shuffling, adding 171k unlabelled tracks (dominated by common classes: `bird`, `rodent`, `false-positive`, `possum`)
  improves Overall Accuracy (`90.5% → 90.7%`, `91.7% → 91.9%`) and PF2050 Predator F1 (`84.1 → 84.4`, `86.7 → 86.9`),
  while diluting rare-class exposure (`deer` drops `55.0 → 24.2`), reducing unweighted 18-class Macro F1 by `-0.75` to
  `-1.0` F1 (`74.3 → 73.6` per-track, `76.7 → 75.7` `clip_pool`).
- **CPTV `bit_width == 16` endianness fix (PR #115):** Auto-detecting little-endian `<i2` 16-bit delta frames emitted
  by late-2024/2025 TC2 camera firmware (`2,955` of `38,308` test tracks, 7.7%) lifts accuracy on those tracks from
  `80.3% → 93.4%` (`v8_L`) and `79.3% → 92.0%` (`convnext-atto`) with zero retraining (`+1.8` to `+2.2` 18-class F1
  overall).
- **Measured latencies:**
  - `convnext-atto` (2.12M, $T=16$): **0.42 ms/track** Apple MPS (`bs=64`), **9.5 ms/track** 4-thread ONNX CPU FP32 (`8.6 MB`, 105 tracks/s; `2.4 MB` INT8).
  - `convnext-nano` (9.16M, $T=32$): **2.15 ms/track** Apple MPS (`bs=64`, 464 tracks/s), **52.8 ms/track** 4-thread ONNX CPU FP32 (`~35 MB`, 18.9 tracks/s; `10.0 MB` INT8).
  - `convnext-tiny` (15.98M, $T=32$): **3.38 ms/track** Apple MPS (`bs=16`, 295 tracks/s), **55.6 ms/track** 4-thread ONNX CPU FP32 (`64.1 MB`, 18.0 tracks/s; `17.8 MB` INT8).

### Per-Class 18-Class Breakdown (`τ = 1.0`, 38,308 Tracks)

| Class | N | Prod F1 | **`v8_L` F1** | Δ vs Prod | **`nano` F1** | Δ vs Prod | **`atto` F1** | Δ vs Prod |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wallaby` | 41 | 47.3 | **82.3** | **+35.0** | **82.9** | **+35.6** | **73.4** | **+26.1** |
| `hedgehog` | 508 | 62.0 | **80.8** | **+18.8** | **81.4** | **+19.4** | **75.0** | **+13.0** |
| `mustelid` | 2,649 | 77.3 | **94.6** | **+17.3** | **92.3** | **+15.0** | **91.0** | **+13.7** |
| `sheep` | 52 | 50.6 | **66.0** | **+15.4** | **56.2** | **+5.6** | 43.2 | -7.4 |
| `dog` | 143 | 70.1 | **82.8** | **+12.7** | **76.1** | **+6.0** | **72.9** | **+2.8** |
| `cat` | 1,050 | 75.0 | **87.6** | **+12.6** | **82.0** | **+7.0** | **79.8** | **+4.8** |
| `vehicle` | 407 | 75.4 | **81.7** | **+6.3** | **79.5** | **+4.1** | **79.9** | **+4.5** |
| `possum` | 1,622 | 81.7 | **87.3** | **+5.6** | **82.8** | **+1.1** | **82.6** | **+0.9** |
| `rodent` | 8,352 | 88.6 | **93.9** | **+5.3** | **93.7** | **+5.1** | **92.1** | **+3.5** |
| `leporidae` | 2,454 | 85.1 | **90.3** | **+5.2** | **88.0** | **+2.9** | **85.7** | **+0.6** |
| `human` | 2,102 | 89.1 | **93.9** | **+4.8** | **92.3** | **+3.2** | **90.8** | **+1.7** |
| `bird` | 8,230 | 88.4 | **91.4** | **+3.0** | **91.5** | **+3.1** | **90.3** | **+1.9** |
| `kiwi` | 722 | 86.9 | **89.5** | **+2.6** | **90.7** | **+3.8** | **89.7** | **+2.8** |
| `penguin` | 52 | 23.0 | **25.4** | **+2.4** | **27.4** | **+4.4** | **28.2** | **+5.2** |
| `false-positive` | 9,341 | 97.8 | 96.7 | -1.1 | 96.8 | -1.0 | 96.9 | -0.9 |
| `weka` | 69 | 36.4 | 34.8 | -1.6 | **42.9** | **+6.5** | 31.5 | -4.9 |
| `chicken` | 490 | 83.2 | 80.8 | -2.4 | 82.9 | -0.3 | 80.4 | -2.8 |
| `deer` | 24 | 70.1 | 43.8 | -26.3 | 32.3 | -37.8 | 55.0 | -15.1 |

**Error-analysis notes:**
- **Single-camera `penguin` label noise (`site 2014`):** `v8_L` catches **50/52 (96.2% recall)** of true penguins; **286
  of 292 (98.0%)** false-positive penguin calls originate from a single camera (`site 2014`), where upright
  penguin-shaped coastal birds are tagged generically as `bird`. Across the other 139 cameras, `v8_L` makes only 6
  false penguin calls out of ~38,000 tracks (>99.98% specificity).
- **`deer`:** Rarest class (`363` training tracks, `24` test tracks); 12 of 24 test deer are predicted as `sheep`.

---

## Metrics and splits (LILA v2–v7)

All scores are **mean per-class recall** (balanced accuracy) over tracks, in percent, after fusion and pooling.
Intervals are 95% site-bootstrap intervals: test sites are resampled with replacement, 300 times.

| split | definition | test tracks | why |
|---|---|---|---|
| **Cacophony** | LILA's official `new-zealand-wildlife-thermal-imaging-splits.json` | 30,110 at 62 sites | the split Cacophony's published table reports on (their evaluator's track filters differ and are not all known) |
| **ours** | site-disjoint: half the sites held out, seed 42 | 77,884 at 233 sites | measures generalisation to new camera sites |

**Labels** are Cacophony's own human tags from the raw HDF5 files (`scripts/build_tracks.py --hdf5-labels`). LILA's
metadata JSON collapses hierarchical tags ("bird/kiwi" becomes "bird"), which turned 1,475 kiwi tracks into bird, 308
of them in the official test (kiwi test tracks: 23 by the metadata, 331 by the HDF5 tags). That is the only label that
moves; 23 of 201,998 tracks have no HDF5 label and are left out.

On the Cacophony split the 16-class mean leaves out the 457 insect test tracks, as Cacophony's published table does,
and an insect call on any other track is scored as false-positive (`metrics.fold_insect`): their table has no insect
class, and to a camera user an insect call is not a false alarm.

The Cacophony split is **not** site-disjoint by location id: 79% of its test tracks are at locations that also appear in
its training set, almost all of them "location 0", LILA's no-location bucket. Background fingerprints of every clip
([experiments.md](experiments.md), section 9) match only ~5% of those test clips to a training camera, so in practice
the split is mostly unseen cameras. The site bootstrap treats location 0 as one site, which makes intervals on this
split coarse; [Intervals on the Cacophony split](#intervals-on-the-cacophony-split) shows them with location 0 split
into camera batches as well. Our split holds out whole sites, which is closer to how a new camera would be used. Three
sites are excluded from our split's evaluation: 321, 654 and location 0. Wallaby occurs only there, and v2 trained or
validated on the official-train wallaby tracks at all three, so their test tracks are not unseen. Because location 0 is
LILA's no-location bucket (25,708 of the 112,163 tracks in our test half), our split contains no unlocated cameras,
while 77% of the Cacophony split's test tracks are at location 0: the two splits differ in camera population, not only
in site overlap, and in class set (insect in, wallaby out), so v2's lower score on ours (73.6 vs 76.2) is not by itself
a measure of how much harder unseen sites are.

Post-processing settings (fusion weight, pooling strengths, prior correction τ, and `trust`, the own confidence at or
above which a track keeps its own call instead of the pooled one) are tuned on validation tracks only, on 17-class
recall against the HDF5 tags without the insect fold. Validation is not site-disjoint from training: rare classes are
sampled by clip, so 45% of v2's validation tracks and 16% of B's sit at sites that also supply training tracks, and
about half of what v2's settings for our split were tuned on comes from seen sites; the prior correction uses the labels
each model was trained on. A split-half check (tune on one half of the validation sites, score the other) showed that 17
per-class offsets overfit, so a single prior-correction knob ("A1") is used. Clip pooling and visit smoothing use the
other tracks in the same clip and clips within ±5 minutes at the same location id (at location 0 that is every unlocated
camera), among the test tracks of the split being scored; for v2 and B, tracks without an HDF5 label take part in
pooling but are not scored (kiwi-fix's predictions cover labelled tracks only, which leaves 7 tracks out of its
pooling). Cacophony's published numbers are per track, so this context is an advantage they did not use.

**Dev and held-out halves.** From v6 on, checkpoints and post-processing are chosen on one half of the Cacophony split
(dev) and scores are reported on the other (held-out). Clips are linked when their background fingerprints correlate
at 0.93 or more, when they share a named site, or when they are location-less and start within 5 minutes of each
other, and each linked group goes to one half, balancing labelled tracks per class, Lepton 3.5 tracks and location-0
tracks (`scripts/make_dev_split.py`). Three location-0 cameras studied on the whole test set beforehand were put in
dev. At named sites the halves share no site. At location 0 they are not camera-disjoint: fingerprints split one
camera into many groups ([Intervals](#intervals-on-the-cacophony-split)), and 58 of the 76 location-0 clip-id batches
have tracks in both halves, so dev-tuned choices have seen some held-out cameras. Classes that sit at one or two
cameras could not be balanced: dev has 7 of the 130 penguin tracks and 62 of the 453 vehicle tracks. Held-out has
15,034 labelled tracks: 8,575 Lepton 3.5 and 6,459 Lepton 3, 3,083 of them at 44 named sites. It is not untouched by
earlier work either: several of v6's choices were made with their effect on the whole test set known, among them the
physics features its token leaves out ([experiments.md](experiments.md), section 8), the three-channel input (from
the faint-animal error analysis, section 9 there), and the insect fold and confidence gate
([How the headline numbers moved](#how-the-headline-numbers-moved)).

## Models

| model | trained on | valid on |
|---|---|---|
| **v2** | tracks in the training part of *both* splits (both-train), plus official-train wallaby tracks; metadata labels | both splits |
| **B** | Cacophony's training split (171,771 tracks, 29,546 of them held out for validation); metadata labels | Cacophony split only, because its training data includes sites from our test half |
| **kiwi-fix** | B's training split and recipe, on the HDF5 tags | Cacophony split only |
| **v6** | Cacophony's whole training split, B's validation tracks included; HDF5 tags | Cacophony split only |
| **v7** | same split and recipe as v6, with a 32 px minimum crop window and foveated 1,216-token pooling; single seed `s0` | Cacophony split only |

v2, B and kiwi-fix are V-JEPA 2.1 ViT-B with the top 8 of 12 blocks fine-tuned, a full-token attentive head,
17 classes and
label smoothing 0.1. v2 and B are fused with a physics LightGBM model (validation picks a physics weight of 0.1 for v2
and 0 for B); kiwi-fix uses V-JEPA alone. B was paused after 2 fine-tuning epochs, although validation mean recall was
still climbing (0.816 → 0.827). kiwi-fix ran four fine-tuning epochs; its validation mean recall was 0.852 (ft2), 0.860
(ft3) and 0.859 (ft4), so the +0.005 rule keeps ft3, which is the kiwi-fix model below.

v6 is a different recipe: three-channel inputs (fixed-scale ΔT, ΔT stretched per track, and warmth above the clip's
background), all 12 blocks and the patch embedding fine-tuned with layer-wise LR decay 0.85, a logit-adjusted loss
with uniform label smoothing 0.1, and the track's physics features as one more head token (`physics.TOKEN_COLUMNS`, 71
features) instead of the LightGBM fusion. It trained a linear probe and then two fine-tuning epochs on one cosine
schedule, with no validation set; mean recall on the dev half was 78.6 (lp1), 85.4 (ft1) and 85.8 (ft2), so ft2 is the
v6 model, and its post-processing is tuned on dev. "v3" below is the same recipe with B's 29,546 validation tracks
held out and a 79-feature token (before the tracker and temperature features were dropped); its ft1 was chosen on
validation, and its post-processing is re-tuned on dev here so that it compares with v6 like for like.

v7 keeps v6's training split, loss, 71-feature physics token and 1+2-epoch cosine schedule, and makes two changes
aimed at small and distant tracks: `prepare.py --min-window 32` zooms 1.5× closer on small boxes instead of stopping at
48 px, and `--pool foveated` leaves the centre 6×6 patch tokens unpooled (1,216 video tokens across 16 tubelets
instead of 784), fine-tuned with `--keep-tokens 0.5` in `ft1` and `1.0` in `ft2` under `--compile`. The single seed `s0`
(`runs/v7_s0`) scored 85.6 mean recall on `cacophony-dev` under `evaluate.py`'s default settings (`w=1, clip_beta=2,
visit_beta=1, tau=0.4, trust=0.8, demote=0.8`; `87.1` with `--no-demote`), and Stage 2's additional seeds (`s1`, `s2`)
for the 3-seed ensemble in [v7_plan.md](v7_plan.md) remain to be run.

v2 and B trained on the metadata labels, where 1,167 of the 1,519 kiwi tracks in Cacophony's training split are tagged
bird, so on the HDF5 tags they are scored on kiwi they were mostly taught to call bird. The history table below gives
their numbers on both label sets. kiwi-fix's predictions come from the research comparison script (validation views cut
from track crops rather than tube centres) and its checkpoint is not published; `tests/test_parity.py` pins the v2 and B
numbers only.

## Cacophony split (16 classes)

| | mean recall |
|---|---|
| Cacophony published | 71.1 |
| Cacophony best case | 75.5 |
| Cacophony server-v1.2, run here | 61.4 |
| Cacophony server-v1.2, run here, argmax | 70.2 |
| TVAC v2 | 76.2 |
| TVAC B | 81.6 |
| **TVAC kiwi-fix** | **82.6** |

B vs v2: +5.4 [+0.3, +8.2]; kiwi-fix vs B: +1.0 [−2.2, +1.7] (location 0 as one site; split into camera batches, +5.4
[+2.6, +11.2] and +1.0 [−1.2, +3.8], see [Intervals](#intervals-on-the-cacophony-split)). A fourth kiwi-fix epoch (flat
on validation) scores 82.9 (+0.3 [−1.8, +1.1] over ft3, location 0 as one site). "Best case" is Cacophony's recall over
only the tracks it did not mark unidentified (each recall divided by its non-abstained fraction). The server-v1.2 rows
are Cacophony's current model run through their own pipeline on these tracks; "argmax" ignores their per-class
thresholds. They include the 42% of tracks from older Lepton 3 cameras, which that model was not built for; on the
Lepton 3.5 tracks it scores 75.0 (83.8 argmax) against kiwi-fix's 80.4 (see [Cacophony's current model on these
tracks](#cacophonys-current-model-on-these-tracks)).

| class | n | Cacophony | Cacophony best | server-v1.2 here (thresholded) | v2 | B | kiwi-fix |
|---|---:|---:|---:|---:|---:|---:|---:|
| bird | 4,748 | 82 | 88.2 | **87.1** | 83.6 | 80.7 | 83.1 |
| cat | 948 | 64 | 68.1 | 41.6 | 70.6 | 84.3 | **85.0** |
| deer | 75 | 31 | 36.0 | **45.3** | 8.0 | 44.0 | 34.7 |
| dog | 212 | 47 | 52.8 | 48.6 | 82.1 | **87.7** | 86.8 |
| false-positive | 7,272 | 97 | 98.0 | **97.3** | 81.9 | 90.4 | 91.5 |
| hedgehog | 1,902 | 74 | 78.7 | 53.4 | 88.5 | **88.9** | 87.7 |
| human | 1,487 | 74 | 78.7 | 74.7 | 95.2 | **95.7** | 95.6 |
| kiwi | 331 | 78 | 82.1 | 74.6 | 55.6 | 81.6 | **97.3** |
| leporidae | 2,864 | 80 | 85.1 | 89.5 | 84.6 | 94.1 | **94.4** |
| mustelid | 841 | 58 | 63.0 | 26.3 | 57.0 | 68.0 | **68.3** |
| penguin | 130 | 86 | 89.6 | 87.7 | 96.2 | **97.7** | **97.7** |
| possum | 2,850 | 77 | 82.8 | 80.1 | **93.9** | 91.4 | 91.8 |
| rodent | 4,902 | **87** | 89.7 | 61.2 | 84.8 | 83.8 | 85.3 |
| sheep | 123 | 30 | 35.7 | 22.8 | **43.1** | 31.7 | 32.5 |
| vehicle | 453 | 84 | 87.5 | 76.6 | **98.0** | 95.1 | 97.8 |
| wallaby | 515 | 88 | 91.7 | 15.1 | **96.5** | 90.3 | 92.4 |

kiwi-fix beats Cacophony's published recall on 14 of 16 classes, B on 13, v2 on 11. Against server-v1.2 run on these
tracks, kiwi-fix is ahead on 13 classes and behind on bird, deer and false-positive. Deer (75 tracks), sheep (123)
and penguin (130) are small and sit at few cameras, so their per-class numbers are noisy.

## Held-out half of the Cacophony split

Mean recall on the 15,034 labelled held-out tracks: over the 16 classes above for all tracks, and per sensor over the
14 classes with at least 10 held-out tracks on that sensor (Lepton 3.5 has 1 sheep and 8 vehicle tracks, which would
otherwise weigh 1/16 of the mean each; Lepton 3 has no deer or penguin). kiwi-fix's predictions are its published ones
(tuned on validation), restricted to these tracks; v3's and v6's post-processing is tuned on the dev half.
server-v1.2 is as in [Cacophony's current model](#cacophonys-current-model-on-these-tracks). Intervals resample
camera units (the 44 named sites, and the 69 location-0 batches of [Intervals](#intervals-on-the-cacophony-split)
that have held-out tracks), 300 times.

| | all (15,034 tracks) | Lepton 3.5 (8,575) | Lepton 3 (6,459) |
|---|---|---|---|
| kiwi-fix | 81.3 [78.8, 87.1] | 82.6 [79.3, 88.4] | 83.6 [79.3, 87.0] |
| v3 ft1 | 81.9 [79.0, 87.8] | 82.6 [80.1, 88.3] | 82.6 [77.6, 86.3] |
| v6 ft1 | **84.7** [82.6, 88.6] | 85.8 [82.6, 89.5] | 83.6 [79.9, 87.4] |
| v6 (ft2) | 83.8 [81.4, 88.8] | 84.1 [79.2, 87.3] | 85.5 [80.7, 89.0] |
| **v7** (ft2, recall, no demote) | 84.5 [82.5, 91.7] | 85.4 [81.8, 89.5] | **86.1** [82.5, 92.0] |
| **v7** (ft2, `--objective f1`) | 84.1 [81.7, 89.0] | 84.0 [79.7, 88.6] | **86.1** [82.2, 90.7] |
| server-v1.2 | 63.1 [56.8, 68.3] | 79.9 [74.1, 82.6] | 49.9 [46.0, 52.7] |
| server-v1.2, argmax | 71.6 [65.1, 76.4] | **86.9** [80.4, 88.9] | 58.5 [54.8, 61.4] |
| v6 − kiwi-fix | +2.4 [+0.3, +3.6] | +1.5 [−4.3, +3.5] | +1.8 [−0.2, +4.1] |
| v6 − v3 ft1 | +1.8 [−0.2, +3.6] | +1.5 [−5.0, +2.9] | +2.8 [+0.8, +4.8] |
| v6 − server-v1.2 | +20.7 [+15.3, +30.4] | +4.2 [+2.4, +7.7] | +35.6 [+30.4, +40.7] |
| v6 − server-v1.2 argmax | +12.2 [+6.9, +21.5] | −2.8 [−4.4, +3.2] | +26.9 [+21.1, +31.4] |

- **ft2 stays the v6 model.** ft1 is 0.9 higher on held-out ([−1.1, +1.5]) and 0.4 lower on dev; switching on
  held-out would select on the half that is reported.
- **v7 in the tables above uses `--no-demote`** so every row keeps the same protocol; with `evaluate.py`'s default
  dev-tuned rare-class demotion (`demote 0.8`, see Precision and F1 below), v7 reaches **85.0** `[82.7, 92.2]` overall
  (`84.2` `[81.6, 89.8]` Lepton 3.5, `87.8` `[83.7, 93.5]` Lepton 3).
- **v6 − kiwi-fix is not quite like for like**: v6's post-processing is tuned on dev, whose class mix is held-out's by
  construction, and kiwi-fix's on validation. Without post-processing the gap is +1.7 [+0.2, +2.8] (81.8 against
  80.0 for the models alone); v7 alone scores 83.4 recall (80.3 F1) on held-out without post-processing. v6 − v3 ft1 is like for like.
- **On the whole split**, v6 scores 85.0 and v7 scores 86.1 (86.3 with demotion), but that includes the dev tracks
  their post-processing was tuned on, so it is not set against the 82.6 above.
- **Where server-v1.2's argmax leads on Lepton 3.5.** The two Lepton 3.5 subsets hold different classes: every
  held-out Lepton 3.5 deer, dog, hedgehog, sheep, vehicle and wallaby track is at location 0, and every penguin at a
  named site. On the 9 classes with at least 10 Lepton 3.5 tracks in both, server-v1.2's argmax ties v6 at location 0
  (87.7 against 87.5; v7 87.2 without demotion, 88.1 with) and trails at named sites (85.6 against 91.2 for v6, 91.7
  for v7 without demotion and 92.0 with); at location 0 it is ahead on bird, rodent and
  cat, and at named sites it is not. Its overall Lepton 3.5 lead comes from location-0-only classes: deer (81.6
  against 36.8 for v6 and 44.7 for v7 on 38 tracks, about 3 points of the mean on its own), hedgehog (87.0 against 79.4
  for v6 and 79.0 for v7) and dog. TVAC's
  training split has 2,502 location-0 tracks, 92% of them wallaby; why server-v1.2 does better there is not known,
  and the contamination check [below](#cacophonys-current-model-on-these-tracks) was not split by location.
- **Deer and sheep remain weak:** v6 has 37 on both (38 and 54 held-out tracks); v7 moves deer to 45 and sits at 35
  (37 with demotion) on sheep.

**Precision and F1.** Mean recall does not count false calls: a model that calls many birds penguin loses bird
recall, but the false penguins cost nothing. Macro precision and F1 on the same classes and camera resamples, without
the insect tracks (left out of the 16-class table, so 14,739 tracks); a class never called has precision 0:

| precision / recall / F1 | all | Lepton 3.5 | Lepton 3 |
|---|---|---|---|
| kiwi-fix | 74.5 / 81.3 / 76.8 | 77.5 / 82.6 / 79.4 | 77.6 / 83.6 / 79.1 |
| **v6** (ft2, no demote) | 78.3 / 83.8 / 80.0 | 81.5 / 84.1 / 80.5 | 84.6 / 85.5 / 83.8 |
| **v7** (ft2, recall, no demote) | 76.7 / 84.5 / 78.9 | 77.5 / 85.4 / 79.4 | 85.0 / **86.1** / 84.5 |
| **v7** (ft2, `--objective f1`, no demote) | **85.2** / 84.1 / **83.9** | 85.9 / 84.0 / 83.5 | **89.2** / **86.1** / **86.6** |
| server-v1.2 | 84.9 / 63.1 / 69.0 | 93.4 / 79.9 / 85.7 | 69.9 / 49.9 / 52.7 |
| server-v1.2, argmax | 77.9 / 71.6 / 71.5 | 87.8 / 86.9 / **87.2** | 66.5 / 58.5 / 56.0 |

From unrounded scores, v6 − server-v1.2's argmax in F1 is +8.5 [+2.1, +23.1] on all tracks, −6.7 [−8.9, +3.1] on
Lepton 3.5 and +27.8 [+22.0, +31.1] on Lepton 3; v6 − kiwi-fix is +3.1 [−0.1, +4.8], +1.0 [−1.8, +4.3] and +4.7
[+0.7, +5.9]. On Lepton 3.5 the F1 gap to server-v1.2 is larger than the recall gap, though not established. A false
call into a class the column does not average goes uncharged: on Lepton 3.5 (sheep, vehicle) v6 makes 54 such calls
and server-v1.2's argmax 70; on Lepton 3 (deer, penguin), 24 and 1.

v6 over-calls three rare classes: wallaby (precision 53: 477 calls for 257 tracks), penguin (57: 212 for 123) and kiwi
(68: 236 for 165). Its logit-adjusted loss and the prior correction aim at mean recall, which rewards calling rare
classes; server-v1.2's thresholds go the other way, trading recall for precision. Deer (42) and sheep (37) have the
lowest precision but are not over-called (33 calls for 38 deer, 54 for 54 sheep): they are confused with each other.
On v6, tuning the post-processing for F1 moved precision and recall without raising F1 ([experiments.md](experiments.md),
section 8), whereas on v7 it adds +1.9 macro-F1 (below, and section 12). These numbers come from `precision_f1.py` in the thermalmap workspace (`runs/v6`); `evaluate.py` prints
the same macro precision and F1 for its splits (78.3 and 80.0 for v6 on the held-out half).

The wrong wallaby and penguin calls are unsure ones: their median own probability is about 0.6, against 0.9 and above
for the right ones. `evaluate.py` therefore now also tunes `demote`, a confidence under which a wallaby or penguin call
the track itself puts below it takes the track's next choice, for macro F1 on the tuning set after the recall-tuned
settings (`--no-demote` keeps the published protocol). On v6 ft2 the dev half picks 0.8, which changes 1.6% of
held-out calls: precision 78.3 → 80.6 (+2.3 [−0.1, +2.8]), recall 83.8 → 83.9 (+0.2 [−0.8, +1.1]), F1 80.0 → 81.8
(+1.9 [+0.4, +2.5]); by `evaluate.py`'s per-class scores, wallaby precision 54 → 72 and penguin 58 → 84 with their
recall at 94 and 98 (the over-call figures above are `precision_f1.py`'s, over classes with at least ten tracks).
Per sensor the F1 gain is +1.6 [−0.6, +2.0] on Lepton 3.5 and +1.0 [+0.5, +2.5] on Lepton 3. Two caveats. The
threshold is the only part tuned on dev: the demoted set comes from the held-out over-call analysis above, and kiwi
was left out of it by choice (its recall matters more than its precision; demoting it too would have cost 11 points
of kiwi recall), so the interval covers the threshold, not that choice. And with the threshold at or above the gate
(`trust` 0.8), a wallaby or penguin call survives only when the track's own probability for it is at least 0.8, so
pooling and the prior correction can no longer produce those two classes. On **v7 (`ft2`)**, dev also picks
`demote 0.8` (its headline numbers: **80.1 P / 85.0 R / 82.0 F1** overall, **80.3 / 84.2 / 81.8** on Lepton 3.5 and
**86.0 / 87.8 / 86.2** on Lepton 3), lifting wallaby precision from 58 to 84 (93 recall) and penguin precision from 36
to 74 (97 recall):

| with `demote 0.8` (P / R / F1) | all | Lepton 3.5 | Lepton 3 |
|---|---|---|---|
| v6 (ft2) | 80.6 / 83.9 / 81.8 | — / — / 82.1 | — / — / 84.8 |
| **v7** (ft2, recall, `demote 0.8`) | 80.1 / **85.0** / 82.0 | 80.3 / 84.2 / 81.8 | 86.0 / **87.8** / 86.2 |
| **v7** (ft2, `--objective f1`, no demote) | **85.2** / 84.1 / **83.9** | **85.9** / 84.0 / **83.5** | **89.2** / 86.1 / **86.6** |

Allowing negative `τ` in `evaluate.py --objective f1` (`τ ∈ [-1.5, 1.5]`) resolves the macro-F1 over-calling gap on
logit-adjusted models without class-specific demotion: on `v7`, `cacophony-dev` picks `τ = −1.0, trust = 0.8,
demote = 0.0`, which leaves confident tracks (`own ≥ 0.8`) alone while restoring the training class prior (`logp +
log prior`) on uncertain tracks. Against recall-tuned `v7` (`demote 0.8`), `--objective f1` adds **+1.9 [+0.4, +4.8]**
macro-F1 overall (`−0.9 [−4.8, +0.3]` recall), `+2.8 [+0.4, +6.1]` clip F1 (`80.6 → 83.4`, `98.3%` empty reported
empty) and `+3.7 [+1.3, +7.3]` visit F1 (`81.0 → 84.7`), raising kiwi precision from 73 to 88 (`96` recall), deer from
25 to 76 (`42` recall) and false-positive to `96.8 P / 96.6 R` (`1.00×`). A global species-report abstain threshold at
posterior confidence `< 0.80` on top of `--objective f1` marks `6.0%` of Lepton 3.5 tracks unidentified and lifts
Lepton 3.5 track precision to `89.7` at `79.9` recall (matching `server-v1.2` deployed's `79.9` recall, `93.4` precision;
[experiments.md](experiments.md), section 12). The `--no-demote` tables above keep the pre-demotion
protocol (`test_parity` pins v2 and B so). A per-camera re-estimation of the class mix (Saerens EM over a camera's own
probabilities) was tried alongside and is not shipped: tuned on dev it picked a strength that cost 3.1 points of
Lepton 3.5 recall for no established F1 gain.

**Named sites.** This table gives F1 as well, since a species reporter needs precision as well as recall, on the
held-out tracks at the 44 named sites (2,592 Lepton 3.5, 491 Lepton 3). Their class mix differs from location 0's
(above), so they are a subset, not a cleaner test. F1 is per class, averaged over the classes with at least 10 tracks
in the column (10 classes, 5 on Lepton 3; false-positive included), and clip F1 is as in
[Clip and visit level](#clip-and-visit-level) (false-positive excluded). Intervals resample the 44 sites, 400 times.

| F1 | both sensors | Lepton 3.5 | Lepton 3 | clips, Lepton 3.5 | clips, Lepton 3 |
|---|---:|---:|---:|---:|---:|
| kiwi-fix | 86.2 | 89.7 | 80.2 | 92.0 | 80.6 |
| v3 ft1 | 86.1 | 88.5 | 82.5 | 89.1 | 80.2 |
| v6 ft1 | 88.3 | 90.2 | 89.0 | 90.6 | 85.2 |
| v6 (ft2) | 88.8 | 90.4 | 88.9 | 91.5 | 88.6 |
| v7 (ft2, recall, no demote) | 88.6 | 90.9 | 90.6 | 90.7 | **92.3** |
| v7 (ft2, recall, demote 0.8) | 88.7 | 91.2 | **90.7** | 91.4 | 84.0 |
| **v7** (ft2, `--objective f1`, no demote) | **91.4** | **92.1** | 88.5 | **92.6** | 88.8 |
| server-v1.2 | 78.5 | 85.2 | 55.4 | 88.2 | 43.8 |
| server-v1.2, argmax | 77.6 | 85.0 | 60.5 | 87.1 | 47.9 |

v6 − server-v1.2: +10.3 [+6.3, +25.6] over both sensors and +5.1 [−0.4, +9.7] on Lepton 3.5 (against its argmax,
+11.1 [+7.2, +25.6] and +5.3 [+0.2, +10.8]). Most of the both-sensor gap is Lepton 3, which server-v1.2 is not built
for ([below](#cacophonys-current-model-on-these-tracks)); on Lepton 3.5 the gap is not established. v6 − kiwi-fix:
+2.6 [−0.3, +5.8] and +0.7 [−2.5, +3.5]. v6 − v3 ft1: +2.7 [+1.1, +6.3] and +1.8 [about 0, +4.3]. The upper ends
are wide because a resample that misses the sites with a rare class averages over fewer classes. At named Lepton 3.5
sites TVAC's models also match or beat server-v1.2 at clip level, unlike over the whole split; those sites have no
held-out deer or sheep, the classes with TVAC's lowest clip precision, so this does not locate the whole-split gap.

The v6 numbers come from `heldout_ci.py`, `named_sites_heldout.py`, `review_checks.py` and `l35_shared.py` in the
thermalmap workspace (`runs/v6`), applied to the predictions of `evaluate.py --tune-on dev --score-dev`; v6's
checkpoint is not published. v7's numbers come from `runs/v7_s0` (`evaluate.py --no-physics --tune-on dev --score-dev
--score-heldout`).

## Our split (unseen sites, 16 classes present: insect in, wallaby out)

v2: **73.6**.

| bird | cat | deer | dog | false-positive | hedgehog | human | insect | kiwi | leporidae | mustelid | penguin | possum | rodent | sheep | vehicle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 90 | 68 | 25 | 75 | 90 | 83 | 97 | 80 | 71 | 89 | 90 | 0 | 93 | 76 | 56 | 94 |

Penguin, deer and kiwi occur at very few sites, so at unseen sites the model has seen few or no examples of them in
that setting.

## Intervals on the Cacophony split

Location 0 holds 77% of the test tracks, so with it as one site its weight in a bootstrap resample swings between none
and most of the sample, and the intervals are lumpy. Its real cameras cannot be recovered exactly: background
fingerprints split one camera into many pieces across seasons and re-pointing, but clip ids run in time order per camera
(at named locations, test clips next to each other by id share a site 96% of the time). Cutting location 0 wherever
consecutive test clip ids jump by more than 3,000 gives 76 batches. On the 61 named test sites with scored tracks, where
the true site is known, batches built the same way give intervals 0–15% narrower than resampling the true sites (about
90% coverage at worst for a nominal 95%); groupings by fingerprint, alone or combined with clip ids, did worse. The
table uses the 76 batches; the last column widens each side of their interval by 1/0.85 as a check. With location 0 as
one site the intervals are not conservative either: four of the five are narrower than the split ones.

| | location 0 split (76 batches) | widened by 1/0.85 | location 0 as one site |
|---|---|---|---|
| v2 | 76.2 [69.0, 78.8] | [67.8, 79.2] | [71.2, 79.0] |
| B | 81.6 [75.9, 84.2] | [74.9, 84.7] | [75.5, 83.0] |
| kiwi-fix | 82.6 [78.6, 85.1] | [77.9, 85.6] | [74.9, 83.5] |
| B − v2 | +5.4 [+2.6, +11.2] | [+2.1, +12.2] | [+0.3, +8.2] |
| kiwi-fix − B | +1.0 [−1.2, +3.8] | [−1.6, +4.3] | [−2.2, +1.7] |

B is better than v2, and B and kiwi-fix are above Cacophony's published 71.1, under every grouping. kiwi-fix's gain over
B is not established, nor is v2's margin over 71.1 once location 0 is split. Two caveats: the published 71.1 is a fixed
number, so its own sampling error is left out (paired intervals against Cacophony's current model, run on these tracks,
are [below](#cacophonys-current-model-on-these-tracks)); and a resample that misses a rare class (deer, sheep and
penguin sit at few sites) averages over fewer than 16 classes.

## Clip and visit level

A camera user mostly asks what was seen, not how each track was labelled. On the same 30,110 test tracks, a clip's
truth is the set of classes among its tracks' tags other than false-positive and insect (so human and vehicle count),
and a system's answer is the set of such classes it called on them. A visit chains a camera's clips while each starts
within 10 minutes of the previous one's start, after Cacophony's visit rule (which counts from the previous recording's
end); location 0 is split into the 76 batches above. Recall, precision and F1 are per class over clips or visits, then
averaged over the 15 classes of Cacophony's table other than false-positive (F1 is the mean of per-class F1); on a
subset where a class never occurs, that class is left out of all three means. A class a system never calls scores 0
precision. "Empty" units have only false-positive or insect tracks.

| clips (20,021; 2,423 empty) | recall | precision | F1 | empty reported empty | class set exactly right |
|---|---:|---:|---:|---:|---:|
| v2 | 76.4 | 69.4 | 71.5 | 80.3% | 83.1% |
| B | 80.6 | 70.5 | 73.8 | 92.4% | 85.7% |
| kiwi-fix | 82.3 | 71.9 | 75.1 | 93.5% | 87.1% |
| Cacophony server-v1.2 | 62.2 | **81.7** | 66.7 | **97.4%** | 73.4% |
| server-v1.2, argmax | 70.7 | 72.1 | 67.2 | 94.2% | 76.5% |

| visits (9,833; 920 empty) | recall | precision | F1 | empty reported empty | class set exactly right |
|---|---:|---:|---:|---:|---:|
| v2 | 78.6 | 69.2 | 72.4 | 78.0% | 78.4% |
| B | 81.4 | 71.1 | 74.4 | 88.9% | 81.8% |
| kiwi-fix | 83.7 | 72.5 | 76.2 | 91.1% | 83.1% |
| Cacophony server-v1.2 | 66.4 | **78.3** | 67.6 | **94.8%** | 69.3% |
| server-v1.2, argmax | 74.7 | 67.4 | 66.2 | 89.1% | 68.5% |

These have no intervals yet; at track level kiwi-fix's gain over B is not established. Precision trails recall because
of the rare classes: for kiwi-fix, clip-level precision is 12% for deer, 29% for sheep, 36% for penguin and 60% for
kiwi, against 71% for dog and 80–97% for the other classes. The prior correction, which raises rare-class calls to
maximise mean recall, is the likely cause; a system that reports species to users would choose a different operating
point.

Cacophony's AI tags stored in the HDF5 files are not a usable reference here. The files do not record which model
produced them, but they look like the models that processed each clip over 2017–2023: of the 30,118 official test
tracks, 49.5% get a class, 38.6% are "unidentified" and 11.9% have no tag; they never name deer or dog and name penguin
and sheep 3 times each; and their track-level mean recall is 22.9 (43.2 on the tracks they tag), against 71.1 in
Cacophony's published table. The server-v1.2 rows are their current model, run on these clips (next section).

## Cacophony's current model on these tracks

Cacophony's current thermal classifier is AI-Model server-v1.2 (EfficientNetV2-B3 on 25-frame segments of 32-pixel
crops, 18 labels, trained in August 2026). It was run with their own code (classifier-pipeline tag v2.46.4) on all
20,023 official test clips, on CPU as their evaluator runs it. Their evaluator reads CPTV files; LILA ships HDF5, so a
small adapter serves each clip through their `RawDatabase` interface: frames and the background-subtracted channel
computed as their loader computes them (their running background, started from the clip's stored background frame when
the file has one, as the CPTV's first frame), and the HDF5 tracks and boxes. Segment selection, preprocessing, the
model, threshold scaling and the track decision are their functions, called with the arguments
`modelevaluate.evaluate_dir` uses. The adapter differs from their evaluator in four ways: it predicts track by track
rather than in one batch per clip, which gives the same outputs; it does not apply their tag-based track filter, so
every scored track gets a prediction; it does not apply their trap-clip filter (the HDF5 files carry no trap or event
fields); and it drops boxes that point past the last frame stored in the HDF5 file (582 tracks have one; the CPTV files
may hold those frames). As in their evaluator, a track whose confidence is below its label's threshold counts as no
prediction ("unidentified"); "argmax" ignores the thresholds. Their chicken and weka are scored as bird; a parent tag
("mammal", "all") counts as wrong. One clip has no HDF5 file; none of its tracks is scored. Intervals resample the
camera units above (300 resamples, as in the intervals table).

The test set mixes two sensors. 42% of the scored tracks come from Lepton 3 cameras: every test clip below id 600,000,
about half of those between 600,000 and 900,000, and a few later. Their raw frames average about 3,000 counts, against
about 28,500 (centi-kelvin) for the Lepton 3.5; Cacophony's loader tells them apart with the same cut at 10,000.
**server-v1.2 is not built for Lepton 3 input.** Cacophony's dataset builder skips every clip that is not Lepton 3.5,
and the model's absolute-temperature channel is normalised to a fixed 0–42 °C range in centi-kelvin, so Lepton 3's
raw counts become a constant. Their evaluator does not skip Lepton 3 clips, but its Lepton 3 numbers measure input
outside the model's design, and the all-clip numbers mix them in.

| mean recall | all (30,110 tracks) | Lepton 3.5 (17,586 tracks) | Lepton 3 (12,524 tracks; no penguin, 8 deer) |
|---|---|---|---|
| v2 | 76.2 [69.0, 78.8] | 74.1 [65.0, 78.1] | 73.2 [65.0, 79.0] |
| B | 81.6 [75.9, 84.2] | 78.9 [73.2, 83.0] | 81.7 [71.3, 86.6] |
| kiwi-fix | **82.6** [78.6, 85.1] | 80.4 [75.2, 84.7] | **82.0** [72.5, 86.1] |
| server-v1.2 | 61.4 [54.3, 67.3] | 75.0 [67.8, 80.2] | 47.6 [40.6, 51.2] |
| server-v1.2, argmax | 70.2 [63.4, 75.6] | **83.8** [76.6, 88.2] | 56.0 [48.6, 60.2] |
| kiwi-fix − server-v1.2 | +21.3 [+14.5, +28.4] | +5.3 [+2.5, +11.4] | +34.4 [+29.0, +39.5] |
| kiwi-fix − server-v1.2 argmax | +12.4 [+6.1, +19.5] | −3.4 [−5.7, +1.6] | +26.0 [+20.8, +30.5] |

The Lepton 3 column averages 15 classes (no test penguin is on a Lepton 3 camera), so the columns are not on quite the
same footing.

| clips: recall / precision / F1 | Lepton 3.5 (10,874 clips) | Lepton 3 (9,147 clips) |
|---|---|---|
| kiwi-fix | 79.6 / 66.4 / 70.7 | **81.6 / 75.3 / 76.9** |
| server-v1.2 | 79.1 / **86.6 / 81.9** | 47.5 / 65.8 / 47.1 |
| server-v1.2, argmax | **87.6** / 78.0 / 81.3 | 55.8 / 59.2 / 49.1 |

- **On Lepton 3.5, the sensor of every recent clip, server-v1.2 is the better species reporter.** At clip level it
  matches kiwi-fix's recall at 20 points higher precision. Its argmax has the higher track mean recall, though the gap
  is not established. Its thresholds trade about 9 points of track recall for that precision, and its Lepton 3.5
  errors are mostly abstentions ("unidentified"). TVAC's operating point (the prior correction) maximises mean recall,
  and its rare-class calls are where its precision goes (deer, sheep, penguin). The comparison is not symmetric:
  TVAC's predictions include clip pooling and visit smoothing, while server-v1.2 classifies each track on its own.
- **On Lepton 3 its errors are confusions**: rodents left unidentified or called possum, and hedgehogs, mustelids,
  cats and wallabies called possum. TVAC's models score about the same on both sensors.
- **The adapter is unlikely to explain the gap.** Starting the running background with or without the stored background
  frame moves server-v1.2 by at most 0.5 overall and 0.6 on Lepton 3.5 tracks, and the Lepton 3 drop has the code-level
  cause above. No clip below id 600,000 stored a background frame, so for those the adapter's input matches their
  loader's exactly.
- **What 71.1 covers is unknown.** It comes from an earlier Cacophony model and its own evaluation. If that evaluation
  also left out Lepton 3 clips, the like-for-like TVAC figure is kiwi-fix's 80.4 on Lepton 3.5 tracks, not 82.6. Their
  dataset builder (`classifier-pipeline`, `build.py`) splits train from validation by station by default ("some
  labels dont have many stations so best to just split by clip": vehicle, penguin and wallaby, and any label with few
  stations or under 100 tracks, are split by clip), while the test set is a fixed list of clip ids or every clip
  after a date, so test cameras are not held out by construction; the fingerprint check above, which matches about
  5% of their test clips to a training camera, is the measure of how much that matters.
- **server-v1.2 may have been trained on these test clips.** It was trained in 2026 on Cacophony's own recordings, and
  its metadata does not record the split. On a random 2,800 official-train Lepton 3.5 clips with id above 900,000 it
  scores 78.8 argmax mean recall, against 77.1 on the 7,760 Lepton 3.5 test clips of the same period (accuracy goes
  the other way, 85.6 against 90.3). A model trained on the train clips but not the test clips would usually show a
  clearer gap, but so might one that has not memorised its training clips, so the check is inconclusive. If they did
  train on the test clips, the Lepton 3.5 numbers flatter server-v1.2.

The headline, interval, clip-level and server-v1.2 numbers come from research scripts (`refresh_tables.py`,
`camera_ci.py`, `clip_metric.py`, `caco_eval.py`, `caco_score.py`, `caco_contam.py` in the thermalmap workspace) applied
to the predictions of the current protocol; only v2's and B's mean recalls are reproducible from TVAC
(`tests/test_parity.py`).

### Cacophony's other released models: pi-v1.1 and yolo-v1.0

Cacophony has since released pi-v1.1 (27 September 2026; the same EfficientNetV2-B3 recipe, quantised to TFLite for
the camera) and yolo-v1.0 (14 October 2026; an Ultralytics yolo26s-p2 detector with 13 coarse classes, used by their
tracker). Both were run on the official test clips: pi-v1.1 through the same adapter (with `ai-edge-litert`), the
detector on up to 16 evenly spaced frames per track with their preprocessing (border cropped, each frame scaled to its
own range, 320 px), a detection counting for a track when it overlaps the track's box by IoU ≥ 0.3 and the track's
class being the one with the largest summed confidence. Held-out half, mean recall (sensor columns over the classes
with at least ten held-out tracks on that sensor, as in the held-out section):

| held-out half, mean recall | all | Lepton 3.5 | Lepton 3 |
|---|---|---|---|
| pi-v1.1 (as deployed) | 70.5 [64.9, 72.9] | 78.2 [68.8, 80.0] | 65.8 [63.5, 69.8] |
| pi-v1.1, argmax | 75.0 [70.2, 77.4] | 82.1 [73.1, 83.9] | 70.5 [67.3, 74.3] |
| v6 − pi-v1.1 argmax | +8.8 [+6.0, +16.3] | +2.0 [+1.1, +8.6] | +14.9 [+10.5, +17.7] |

Pi-v1.1 holds up better than server-v1.2 on Lepton 3 (+12.0 [+8.4, +15.2] on their argmaxes) but trails it on Lepton
3.5 (−4.8 [−9.3, −3.4]), so v6 leads it on every sensor, Lepton 3.5 included (against pi-v1.1 as deployed, +5.9
[+5.1, +12.8] on Lepton 3.5). On the detector's coarse classes (its twelve animal and vehicle classes plus
false-positive: kiwi and penguin as bird, dog as canid, wallaby as macropod, deer and sheep as ungulate; its insect
class and our insect tags folded into false-positive; no matching detection as false-positive) yolo-v1.0 scores 62.2
on the held-out half (81.7 on Lepton 3.5, 49.6 on Lepton 3) against 90.2 for v7 (`89.7` without demotion; `86.9` on
Lepton 3.5, `90.6` on Lepton 3) and 88.7 for v6 mapped the same way (v6 vs yolo-v1.0: +26.5 [+18.1, +34.6]; Lepton
3.5 +5.5 [+1.5, +14.5]): a quarter of the tracks get no matching detection, and it almost never calls macropod (recall
9) or mustelid (11). It is a detector built for their tracker, scored here as a classifier only to complete the
comparison.

At clip level (species reported per clip, as in the clip table above, on the held-out half) the demotion of
low-confidence wallaby and penguin calls raises v6's clip F1 from 78.2 to 80.8 (+2.6 [+0.3, +2.9]), and raises v7's
from 76.6 to 80.6 (recall 85.3, precision 78.5; visit F1 81.0 with recall 86.8 and precision 78.0). On Lepton 3.5 the
v6 clip F1 with demotion is 80.5 (recall 82.0, precision 81.4; v7 71.8 with recall 85.0 and precision 68.3) against
87.2 for server-v1.2 as deployed (83.3 / 92.0; F1 −6.6 [−8.3, −0.8] for v6) and 86.4 for its argmax, and v6 ties
pi-v1.1 as deployed (80.2; its argmax 76.5). Server-v1.2 remains the better Lepton 3.5 species reporter at clip level;
on Lepton 3, v7 with demotion reaches 85.5 clip F1 (83.8 without) and v6 reaches 83.8 (83.4 without) against its 51.9.

## How the headline numbers moved

| | as first published | HDF5 tags (insect folded on the Cacophony split) | + confidence gate (current) |
|---|---:|---:|---:|
| v2, Cacophony split | 77.2 | 76.5 | 76.2 |
| v2, our split | 72.1 | 73.5 | 73.6 |
| B, Cacophony split | 81.7 | 81.6 | 81.6 |
| kiwi-fix (ft3), Cacophony split | — | 82.1 | 82.6 |

"As first published" uses the metadata labels, counts insect calls as errors and has no confidence gate;
`test_parity.py::test_v2_scores` and `test_b_scores` reproduce it, and `test_refreshed_scores` the current v2 and B
numbers. On the Cacophony split the HDF5 tags add 308 test kiwi, and kiwi recall falls from 70 to 54 for v2 and from 91
to 82 for B; the insect fold adds about 0.3. On our split the HDF5 tags raise v2's kiwi recall from 49 to 68 (71 with
the gate). Tuned on validation, the gate is 0.7 for v2, 0.8 for kiwi-fix and stays off for B; it moves the mean by −0.2
to +0.5.

Two of these conventions were adopted with their test effect already known: the insect fold (+0.3, a scoring
convention that raises B and kiwi-fix alike) and the gate (kiwi-fix 82.1 → 82.6; its strength is tuned on
validation). Per-site prior adaptation was likewise dropped after it lowered the Cacophony split (−3.0,
[experiments.md](experiments.md)). The gate supplies about half of kiwi-fix's margin over B: without it the margin is
+0.5 [−2.0, +1.6] (location 0 as one site).

## Where the remaining errors are

- **False-positive (91.5 vs Cacophony's 97).** Tim reviewed 71 confidently wrong false-positive tracks: 45% were
  partial tracks (the tracker lost or drifted off the animal), 34% were false-positive tracks with an animal elsewhere
  in the frame, 20% had the box really on an animal (the label is wrong), and 1 was a genuine model error on noise.
  These were hand-picked confident errors, not a random sample, but they point to tracking and labelling convention
  rather than the model being fooled. See [labels.md](labels.md).
- **Rodent** (85.3 vs 87) is most often called hedgehog, at 9–20 px. **Deer** and **sheep** have few training tracks
  (130 and 426 in Cacophony's training split) and none from the test cameras. [experiments.md](experiments.md), section
  9, has the error analysis.

## Corrections

**Pooling false-positive index.** The research pipeline's pooling step skipped tracks predicted as class 8, which was
false-positive in an earlier 11-class list but is kiwi in the 17-class list. As first reported, with the stale index:
v2 76.8 on the Cacophony split and 72.7 on ours, B 81.7. `tests/test_parity.py` reproduces both versions from the
saved model probabilities.

**Kiwi tags.** The first published tables used the LILA metadata labels, which hide kiwi as bird (above). The kiwi
row then had 23 test tracks instead of 331.

**Track matching.** `hdf5.match_track` used to keep the longest HDF5 track centred on a metadata track's first point;
in 32 of 201,998 tracks a longer false-positive track passing through the same spot won over the track itself. It now
prefers the track that starts there. The published numbers come from saved predictions and are unaffected; scoring
on labels from the fixed matcher left every refreshed number unchanged, and the physics golden tracks do not move.
