# Results

## Metrics and splits

All scores are **mean per-class recall** (balanced accuracy) over tracks, in percent, after fusion and pooling.
Intervals are 95% site-bootstrap intervals: test sites are resampled with replacement, 300 times.

| split | definition | test tracks | why |
|---|---|---|---|
| **Cacophony** | LILA's official `new-zealand-wildlife-thermal-imaging-splits.json` | 30,110 at 63 sites | comparable with Cacophony's published numbers |
| **ours** | site-disjoint: half the sites held out, seed 42 | 77,884 at 233 sites | measures generalisation to new camera sites |

**Labels** are Cacophony's own human tags from the raw HDF5 files (`scripts/build_tracks.py --hdf5-labels`). LILA's
metadata JSON collapses hierarchical tags ("bird/kiwi" becomes "bird"), which turned 1,475 kiwi tracks into bird, 308
of them in the official test (kiwi test tracks: 23 by the metadata, 331 by the HDF5 tags). That is the only label that
moves; 23 of 201,998 tracks have no HDF5 label and are left out.

On the Cacophony split the 16-class mean leaves out the 457 insect test tracks, as Cacophony's published table does,
and an insect call on any other track is scored as false-positive (`metrics.fold_insect`): their table has no insect
class, and to a camera user an insect call is not a false alarm.

The Cacophony split is **not** site-disjoint by location id: 79% of its test tracks are at locations that also
appear in its training set, almost all of them "location 0", LILA's no-location bucket. Background fingerprints of
every clip ([experiments.md](experiments.md), section 9) match only ~5% of those test clips to a training camera, so
in practice the split is mostly unseen cameras; but the site bootstrap treats location 0 as one site, so intervals
on this split are coarse. Our split is harder and closer to how a new camera would be used. The 3 wallaby sites are
excluded from our split's evaluation, because wallaby only occurs at those sites.

Post-processing settings (fusion weight, pooling strengths, prior correction τ, and `trust`, the own confidence at or
above which a track keeps its own call instead of the pooled one) are tuned on validation sites only, on 17-class
recall against the HDF5 tags without the insect fold; the prior correction uses the labels each model was trained on.
A split-half check (tune on one half of the validation sites, score the other) showed that 17 per-class offsets
overfit, so a single prior-correction knob ("A1") is used. Clip pooling and visit smoothing use the other tracks in the
same clip and visits within ±5 minutes at the same camera, among the test tracks of the split being scored; tracks
without an HDF5 label take part in pooling but are not scored. Cacophony's published numbers are per track, so this
context is an advantage they did not use.

## Models

| model | trained on | valid on |
|---|---|---|
| **v2** | tracks in the training part of *both* splits (both-train), plus official-train wallaby tracks; metadata labels | both splits |
| **B** | all of Cacophony's training split (171,771 tracks); metadata labels | Cacophony split only, because its training data includes sites from our test half |
| **kiwi-fix** | B's training split and recipe, on the HDF5 tags | Cacophony split only |

All three are V-JEPA 2.1 ViT-B with the top 8 of 12 blocks fine-tuned, a full-token attentive head, 17 classes and
label smoothing 0.1. v2 and B are fused with a physics LightGBM model (validation picks a physics weight of 0.1 for v2
and 0 for B); kiwi-fix uses V-JEPA alone. B was paused after 2 fine-tuning epochs, although validation mean recall was
still climbing (0.816 → 0.827). kiwi-fix ran four fine-tuning epochs; its validation mean recall was 0.852 (ft2), 0.860
(ft3) and 0.859 (ft4), so the +0.005 rule keeps ft3, which is the kiwi-fix model below.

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
| TVAC v2 | 76.2 |
| TVAC B | 81.6 |
| **TVAC kiwi-fix** | **82.6** |

B vs v2: +5.4 [+0.3, +8.2]; kiwi-fix vs B: +1.0 [−2.2, +1.7]. A fourth kiwi-fix epoch (flat on validation) scores
82.9 (+0.3 [−1.8, +1.1] over ft3). "Best case" is Cacophony's recall over only the tracks it did not mark
unidentified (each recall divided by its non-abstained fraction).

| class | n | Cacophony | Cacophony best | v2 | B | kiwi-fix |
|---|---:|---:|---:|---:|---:|---:|
| bird | 4,748 | 82 | 88.2 | **83.6** | 80.7 | 83.1 |
| cat | 948 | 64 | 68.1 | 70.6 | 84.3 | **85.0** |
| deer | 75 | 31 | 36.0 | 8.0 | **44.0** | 34.7 |
| dog | 212 | 47 | 52.8 | 82.1 | **87.7** | 86.8 |
| false-positive | 7,272 | **97** | 98.0 | 81.9 | 90.4 | 91.5 |
| hedgehog | 1,902 | 74 | 78.7 | 88.5 | **88.9** | 87.7 |
| human | 1,487 | 74 | 78.7 | 95.2 | **95.7** | 95.6 |
| kiwi | 331 | 78 | 82.1 | 55.6 | 81.6 | **97.3** |
| leporidae | 2,864 | 80 | 85.1 | 84.6 | 94.1 | **94.4** |
| mustelid | 841 | 58 | 63.0 | 57.0 | 68.0 | **68.3** |
| penguin | 130 | 86 | 89.6 | 96.2 | **97.7** | **97.7** |
| possum | 2,850 | 77 | 82.8 | **93.9** | 91.4 | 91.8 |
| rodent | 4,902 | **87** | 89.7 | 84.8 | 83.8 | 85.3 |
| sheep | 123 | 30 | 35.7 | **43.1** | 31.7 | 32.5 |
| vehicle | 453 | 84 | 87.5 | **98.0** | 95.1 | 97.8 |
| wallaby | 515 | 88 | 91.7 | **96.5** | 90.3 | 92.4 |

kiwi-fix beats Cacophony's published recall on 14 of 16 classes, B on 13, v2 on 11. Deer (75 tracks), sheep (123)
and penguin (130) are small and sit at few cameras, so their per-class numbers are noisy.

## Our split (unseen sites, 16 classes present: insect in, wallaby out)

v2: **73.6**.

| bird | cat | deer | dog | false-positive | hedgehog | human | insect | kiwi | leporidae | mustelid | penguin | possum | rodent | sheep | vehicle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 90 | 68 | 25 | 75 | 90 | 83 | 97 | 80 | 71 | 89 | 90 | 0 | 93 | 76 | 56 | 94 |

Penguin, deer and kiwi occur at very few sites, so at unseen sites the model has seen few or no examples of them in
that setting.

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
to 82 for B; the insect fold adds about 0.3. On our split the HDF5 tags raise v2's kiwi recall from 49 to 71. Tuned on
validation, the gate is 0.7 for v2, 0.8 for kiwi-fix and stays off for B; it moves the mean by −0.2 to +0.5.

## Where the remaining errors are

- **False-positive (91.5 vs Cacophony's 97).** Tim reviewed 71 confidently wrong false-positive tracks: 45% were
  partial tracks (the tracker lost or drifted off the animal), 34% were false-positive tracks with an animal elsewhere
  in the frame, 20% had the box really on an animal (the label is wrong), and 1 was a genuine model error on noise.
  These were hand-picked confident errors, not a random sample, but they point to tracking and labelling convention
  rather than the model being fooled. See [labels.md](labels.md).
- **Rodent** (85.3 vs 87) is most often called hedgehog, at 9–20 px. **Deer** and **sheep** have few training tracks
  (130 and 426 in Cacophony's training split) and none from the test cameras. [experiments.md](experiments.md), section 9,
  has the error analysis.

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
