# Results

## Metrics and splits

All scores are **mean per-class recall** (balanced accuracy) over tracks, in percent, after fusion and pooling.
Intervals are 95% site-bootstrap intervals: test sites are resampled with replacement, 300 times.

| split | definition | test tracks | why |
|---|---|---|---|
| **Cacophony** | LILA's official `new-zealand-wildlife-thermal-imaging-splits.json` | 30,117 at 63 sites | comparable with Cacophony's published numbers |
| **ours** | site-disjoint: half the sites held out, seed 42 | 77,891 at 233 sites | measures generalisation to new camera sites |

The Cacophony split is **not** site-disjoint: 79% of its test tracks come from locations that also appear in its
training set. Our split is harder and closer to how a new camera would be used. The 3 wallaby sites are excluded
from our split's evaluation, because wallaby only occurs at those sites.

Post-processing settings (fusion weight, pooling strengths, prior correction τ) are tuned on validation sites only.
A split-half check (tune on one half of the validation sites, score the other) showed that 17 per-class offsets
overfit, so a single prior-correction knob ("A1") is used.

## Models

| model | trained on | valid on |
|---|---|---|
| **v2** | tracks in the training part of *both* splits (both-train), plus official-train wallaby tracks | both splits |
| **B** | all of Cacophony's training split (171,771 tracks) | Cacophony split only, because its training data includes sites from our test half |

Both models are V-JEPA 2.1 ViT-B with the top 8 of 12 blocks fine-tuned, a full-token attentive head, 17 classes and
label smoothing 0.1. Their outputs are fused with a physics LightGBM model (validation picks a physics weight of
0.1 for v2 and 0 for B), then clip pooling and visit smoothing are applied. B was paused after 2 fine-tuning epochs to
free the GPU, although validation was still climbing (0.816 → 0.827) and the one-epoch-at-a-time rule says continue.

## Cacophony split (16 classes)

| | mean recall |
|---|---|
| Cacophony published | 71.1 |
| Cacophony best case | 75.5 |
| TVAC v2 | 76.8 |
| **TVAC B** | **81.7** |

B vs v2: +4.8 [+1.5, +9.5]. "Best case" is Cacophony's recall over only the tracks it did not mark unidentified
(each recall divided by its non-abstained fraction).

The 16-class mean leaves out the 457 insect test tracks, but a prediction of insect on any other track counts as an
error. Clip pooling and visit smoothing use the other tracks in the same clip and visits within ±5 minutes at the same
camera. Cacophony's published numbers are per track, so this context is an advantage they did not use.

| class | n | Cacophony | Cacophony best | v2 | B |
|---|---:|---:|---:|---:|---:|
| bird | 5,058 | **82** | 88.2 | 78.1 | 75.4 |
| cat | 948 | 64 | 68.1 | 71.4 | **84.3** |
| deer | 75 | 31 | 36.0 | 10.7 | **44.0** |
| dog | 212 | 47 | 52.8 | 85.4 | **87.3** |
| false-positive | 7,273 | **97** | 98.0 | 82.0 | 82.3 |
| hedgehog | 1,902 | 74 | 78.7 | 88.5 | **89.2** |
| human | 1,487 | 74 | 78.7 | 95.2 | **96.5** |
| kiwi | 23 | 78 | 82.1 | 65.2 | **91.3** |
| leporidae | 2,864 | 80 | 85.1 | 84.2 | **94.5** |
| mustelid | 841 | 58 | 63.0 | 56.5 | **66.3** |
| penguin | 130 | 86 | 89.6 | 95.4 | **98.5** |
| possum | 2,853 | 77 | 82.8 | **93.9** | 91.7 |
| rodent | 4,903 | **87** | 89.7 | 83.9 | 83.7 |
| sheep | 123 | 30 | 35.7 | **43.9** | 33.3 |
| vehicle | 453 | 84 | 87.5 | **98.0** | 97.1 |
| wallaby | 515 | 88 | 91.7 | **96.9** | 91.1 |

Deer (75 tracks), kiwi (23) and sheep (123) are small, so their per-class numbers are noisy.

## Our split (unseen sites, 16 classes present: insect in, wallaby out)

v2: **72.7** (fixed post-processing 68.6; A1 gain +4.2 [+3.3, +5.2]).

| bird | cat | deer | dog | false-positive | hedgehog | human | insect | kiwi | leporidae | mustelid | penguin | possum | rodent | sheep | vehicle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 86 | 69 | 29 | 77 | 89 | 84 | 97 | 82 | 54 | 88 | 90 | 0 | 93 | 76 | 58 | 94 |

Penguin, deer and kiwi occur at very few sites, so at unseen sites the model has seen few or no examples of them in
that setting.

## Where the remaining errors are

- **False-positive (82 vs Cacophony's 97).** Tim reviewed 71 confidently wrong false-positive tracks: 45% were
  partial tracks (the tracker lost or drifted off the animal), 34% were false-positive tracks with an animal elsewhere
  in the frame, 20% had the box really on an animal (the label is wrong), and 1 was a genuine model error on noise.
  These were hand-picked confident errors, not a random sample, but they point to tracking and labelling convention
  rather than the model being fooled. See [labels.md](labels.md).
- **Bird and rodent** lose 3–7 points to Cacophony. These are the two largest classes after false-positive.
- **Clip level:** mean clip recall is 78.2 on the Cacophony split and 78.3 on ours (v2).
