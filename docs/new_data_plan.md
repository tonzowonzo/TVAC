# New Cacophony data: plan

Status: **draft**, written before any new data has been seen. Fix it (merge) before the data arrives; later changes
go in [Amendments](#amendments) with a date and a reason, made before the result they could affect has been seen.
What the data will contain is not known yet, so the first section is what to ask for and the rest states its
assumptions.

## Ask Cacophony for

- **Per clip:** device id and station or location id (77% of the current test tracks have no location, which is what
  makes its intervals coarse), recording start time in UTC, sensor and camera model, the tracker version that made
  the tracks, and whether the clip is already in the LILA release (its LILA clip id if so).
- **Per track:** boxes per frame, the raw human tags with their hierarchy ("bird/kiwi") and confidence, and any AI
  tag with the model that produced it.
- **Format:** HDF5 as on LILA, or CPTV. TVAC reads LILA's HDF5 and MP4s only; CPTV needs a reader.
- **Selection:** how the clips were chosen (every tagged clip after a date, some projects, a model's output). A
  selection that used a classifier biases the class mix and the difficulty.
- **Their models:** whether server-v1.2 and pi-v1.1 were trained on these clips, and on LILA's official test clips
  ([experiments.md](experiments.md), open threads).
- **Licence:** whether labels and predictions derived from the clips can be published.

## Splits, fixed before looking

The LILA splits stay as they are: the dev half for choices, the held-out half for reporting, so new models compare
with the published tables.

The new clips are cut once, by camera, before any model sees them:

| part | share of cameras | use |
|---|---|---|
| new-train | 70% | training |
| new-dev | 10% | choosing checkpoints, recipes and post-processing |
| new-test | 20% | reporting only, scored at the milestones below and logged each time |

- A camera is a device id (or station id if that is all there is). Clips with neither are batched by clip id as in
  `tvac.evaluation.cameras`, and a batch is one camera.
- Whole cameras go to one part. Assignment balances labelled tracks per class and per sensor, as
  `scripts/make_dev_split.py` does for the dev half; classes at fewer than three cameras cannot be balanced and are
  reported apart.
- A new camera that is also a LILA held-out or dev camera (same device or station id, or a background fingerprint
  correlating at 0.93 or more with one) goes to new-test or new-dev, never new-train.
- A clip that is already in LILA is dropped.

Unlike the held-out half ([results.md](results.md), "Dev and held-out halves"), new-test starts untouched: no error
analysis, input choice or scoring convention is made on it.

## Checks before training on it

1. Clip-id and start-time overlap with LILA: none left after dropping duplicates.
2. Background fingerprints of new-train against LILA's held-out half and new-test: report the matched share, against
   the 1.8% floor of [experiments.md](experiments.md) section 9.
3. Label mapping: every raw tag maps through `classes.track_class`; list the unmapped ones instead of dropping them.
4. Class and sensor counts per part.
5. Tracker version and sensor mix against LILA's (the old tracker records mass 0; Lepton 3 frames are raw counts).

## First comparisons

All scored with `evaluate.py` on its current protocol and compared with `scripts/compare.py` (paired camera
bootstrap), per sensor as well as overall.

1. **Drift:** v6 as it is on new-test. No decision rests on it.
2. **More data:** v6's recipe on LILA train plus new-train, against v6, on the LILA held-out half and on new-test.
3. **Their model:** server-v1.2 (and pi-v1.1) on new-test, thresholded and argmax, if their training set excludes it.

**Bar for adopting the retrained model:** mean recall on the LILA held-out half not below v6's by more than 1.0
(interval included), and on new-test above v6's with the lower end of the paired interval above 0.

## Pipeline gaps to close first

- **Reader** for the delivered format into the track table's columns (`clip`, `track`, `site`, `label`,
  `label_hdf5`), with device ids kept.
- **Physics features without MP4s.** The blob features are computed from LILA's MP4s (8-bit, contrast-stretched per
  frame). New clips will not have them: either render the same videos from the raw frames or accept missing blob
  features in the physics token (it masks missing values, but the model has rarely seen them missing).
- **Split files** for the three new parts under `tvac/data/split_files/`, and the script that makes them.
- **Training time.** A fine-tuning epoch is about 4.3 h per 172k tracks on a 3090; `--keep-tokens`
  ([reproduce.md](reproduce.md)) may cut it if it holds accuracy.
- **Scoring:** camera-unit intervals, `compare.py` and clip/visit scores exist; the frozen camera batches cover
  LILA's official test split only, so new-test needs its own units.

## Amendments
