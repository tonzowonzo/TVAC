# Results

## Metrics and splits

All scores are **mean per-class recall** (balanced accuracy) over tracks, in percent, after fusion and pooling.
Intervals are 95% site-bootstrap intervals: test sites are resampled with replacement, 300 times.

| split | definition | test tracks | why |
|---|---|---|---|
| **Cacophony** | LILA's official `new-zealand-wildlife-thermal-imaging-splits.json` | 30,117 at 63 sites | comparable with Cacophony's published numbers |
| **ours** | site-disjoint: half the sites held out, seed 42 | 77,891 at 233 sites | measures generalisation to new camera sites |

The Cacophony split is **not** site-disjoint by location id: 79% of its test tracks are at locations that also
appear in its training set, almost all of them "location 0", LILA's no-location bucket. Background fingerprints of
every clip ([experiments.md](experiments.md), section 9) match only ~5% of those test clips to a training camera, so
in practice the split is mostly unseen cameras; but the site bootstrap treats location 0 as one site, so intervals
on this split are coarse. Our split is harder and closer to how a new camera would be used. The 3 wallaby sites are excluded
from our split's evaluation, because wallaby only occurs at those sites.

Post-processing settings (fusion weight, pooling strengths, prior correction τ, and `trust`, the own confidence at or
above which a track keeps its own call instead of the pooled one) are tuned on validation sites only. A split-half check
(tune on one half of the validation sites, score the other) showed that 17 per-class offsets overfit, so a single
prior-correction knob ("A1") is used. The published numbers below were produced with the gate off.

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
| TVAC v2 | 77.2 |
| **TVAC B** | **81.7** |

B vs v2: +4.5 [+1.1, +9.0]. "Best case" is Cacophony's recall over only the tracks it did not mark unidentified
(each recall divided by its non-abstained fraction).

The 16-class mean leaves out the 457 insect test tracks, as Cacophony's published table does, and `evaluate.py` scores
an insect call on any other track as false-positive (`metrics.fold_insect`): Cacophony's published table has no insect
class, and to a camera user an insect call is not a false alarm. The fold is applied to the output label, not the
probabilities. **All numbers in this file and the README predate it** and count insect calls as errors. On B, scored
with the HDF5 tags, the fold lifts false-positive recall by 4.5 points (328 tracks) and the mean by 0.3; v2 moves by a
similar, unmeasured amount, so the B vs v2 interval is also pre-fold. Post-processing is still tuned on the unfolded
17-class validation recall. Clip pooling and visit smoothing use the other tracks in the same clip and visits within
±5 minutes at the same camera. Cacophony's published numbers are per track, so this context is an advantage they did not use.

| class | n | Cacophony | Cacophony best | v2 | B |
|---|---:|---:|---:|---:|---:|
| bird | 5,058 | **82** | 88.2 | 80.4 | 76.3 |
| cat | 948 | 64 | 68.1 | 70.6 | **84.3** |
| deer | 75 | 31 | 36.0 | 10.7 | **44.0** |
| dog | 212 | 47 | 52.8 | 83.5 | **87.7** |
| false-positive | 7,273 | **97** | 98.0 | 84.7 | 86.1 |
| hedgehog | 1,902 | 74 | 78.7 | 88.1 | **88.9** |
| human | 1,487 | 74 | 78.7 | 94.6 | **95.7** |
| kiwi | 23 | 78 | 82.1 | 69.6 | **91.3** |
| leporidae | 2,864 | 80 | 85.1 | 84.0 | **94.1** |
| mustelid | 841 | 58 | 63.0 | 57.2 | **68.0** |
| penguin | 130 | 86 | 89.6 | 96.2 | **97.7** |
| possum | 2,853 | 77 | 82.8 | **94.6** | 91.4 |
| rodent | 4,903 | **87** | 89.7 | 85.4 | 83.8 |
| sheep | 123 | 30 | 35.7 | **41.5** | 31.7 |
| vehicle | 453 | 84 | 87.5 | **97.8** | 95.1 |
| wallaby | 515 | 88 | 91.7 | **96.5** | 90.3 |

Deer (75 tracks), kiwi (23) and sheep (123) are small, so their per-class numbers are noisy.

## Our split (unseen sites, 16 classes present: insect in, wallaby out)

v2: **72.1** (fixed post-processing 68.8; A1 gain +3.3 [+2.5, +4.2]).

| bird | cat | deer | dog | false-positive | hedgehog | human | insect | kiwi | leporidae | mustelid | penguin | possum | rodent | sheep | vehicle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 88 | 68 | 29 | 75 | 92 | 83 | 96 | 79 | 49 | 89 | 90 | 0 | 94 | 76 | 53 | 94 |

Penguin, deer and kiwi occur at very few sites, so at unseen sites the model has seen few or no examples of them in
that setting.

## Where the remaining errors are

- **False-positive (86 vs Cacophony's 97).** Tim reviewed 71 confidently wrong false-positive tracks: 45% were
  partial tracks (the tracker lost or drifted off the animal), 34% were false-positive tracks with an animal elsewhere
  in the frame, 20% had the box really on an animal (the label is wrong), and 1 was a genuine model error on noise.
  These were hand-picked confident errors, not a random sample, but they point to tracking and labelling convention
  rather than the model being fooled. See [labels.md](labels.md).
- **Bird and rodent** lose 3–6 points to Cacophony. These are the two largest classes after false-positive.

## Correction: pooling false-positive index

The research pipeline's pooling step skipped tracks predicted as class 8, which was false-positive in an earlier
11-class list but is kiwi in the 17-class list. The numbers above use the correct index. As first reported, with the
stale index: v2 76.8 on the Cacophony split and 72.7 on ours, B 81.7. `tests/test_parity.py` reproduces both versions
from the saved model probabilities. The changes (+0.4 and −0.6) are well within the site-bootstrap intervals.
