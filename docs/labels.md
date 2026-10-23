# Labels: from Cacophony's tracks to our training labels

Every label we train or score on can be traced back to a human tag on a Cacophony track. Each row of
`runs/labels/ledger.parquet` records which track a label came from, what we did to that track, which rule assigned
the label, the evidence, a plain-English reason, and the code commit.

## Pipeline

```
Cacophony HDF5 track (human_tags)                       data/hdf/<clip>.hdf5
  │  1. map tag → class with Cacophony's own get_mappings      runs/caco_regroup.json
  ▼
original label  ∈ {17 modelled classes} ∪ {excluded}
  │  2. label-free REPAIR of the track geometry                 tvac/labels/repair.py
  │       split at a heat change-point · merge fragments · flag cold / footprint / duplicate
  ▼
repaired piece(s)
  │  3. TRANSFER a label onto each piece                        tvac/labels/transfer.py
  ▼
new label + rule + evidence + reason                            runs/labels/ledger.parquet
```

**Modelled classes (17):** Cacophony's 16 (bird, cat, deer, dog, false-positive, hedgehog, human, kiwi, leporidae,
mustelid, penguin, possum, rodent, sheep, vehicle, wallaby) plus insect. Sub-labels follow Cacophony's own mapping
(rat/mouse → rodent, stoat/ferret/weasel → mustelid, rabbit/hare → leporidae, kiwi variants → kiwi, small birds → bird).

**excluded:** unidentified, other, poor tracking, untagged, rare species we don't model (black swan, duck, pukeko,
quail, lizard, goat, pig, sea lion). These are kept in the ledger but never trained or scored on. Untagged HDF5 tracks
(not in the LILA metadata) have an empty `orig_meta_track_idx`.

## Step 2: repair (no labels used)

| operation | when | default threshold |
|---|---|---|
| **split** | the track's per-frame heat (box max ΔT above frame median) has one step change: the means differ by ≥ `SPLIT_DROP_K` K, significance ≥ `SPLIT_STAT`, each side ≥ `MIN_SEG` frames, the hotter side ≥ `COLD_K` | 0.7 K, 2.0, 5 frames, 1.0 K |
| **merge** | piece B starts within `MERGE_GAP` frames after A ends, within `MERGE_PX` of A's extrapolated position, size ratio ≤ e^`MERGE_LOGAREA`, heat within `MERGE_HEAT_K`, both hot | 18 frames (2 s), 25 px, 1.0, 1.5 K |
| flag `cold` | median heat < `COLD_K` | 1.0 K |
| flag `footprint` | stationary (< 6 px range), cooling, median heat < 2 K | — |
| flag `duplicate` | a cold piece sitting on a hot piece (≤ `NEAR_PX`) for ≥ 50% of its frames | 6 px |

The thresholds are the r1 setting, chosen over r0 because it splits more cold tails off tracks that are really on an
animal, with no loss of coverage. Both settings were evaluated on 2,000 test clips.

## Step 3: transfer rules

A piece **overlaps** an original track when, on a frame both share, their boxes have IoU ≥ 0.3 or centres within 5 px,
for ≥ 50% of the piece's frames.

| rule | condition | new label |
|---|---|---|
| `animal` | overlaps human-labelled animal track(s) of one species | that species |
| `conflict` | overlaps animal tracks of different species | excluded |
| `clip-animal` | overlaps only false-positive tracks, piece is **hot** (median ≥ 1.0 K) and the clip's human label names exactly one species | that species |
| `fp` | overlaps only false-positive tracks, and is cold or the clip names no animal | false-positive |
| `fp-but-hot` | overlaps only false-positive tracks, is hot, and the clip names several species | excluded |
| `new-fp` | overlaps nothing, the clip names no animal, piece is cold (or its heat is unknown) | false-positive |
| `other` | overlaps an excluded-tag track | excluded |
| `unmatched` | anything else, e.g. overlaps nothing while the clip names an animal | excluded |

`changed = True` only when a modelled label actually moves (e.g. false-positive → possum). Moving excluded tags to
"excluded" is not a change.

## Validation

**Sanity tests (3,000 test clips):** identity (original tracks in): 3,563 / 3,563 animal tracks keep
their species. Fragment (each animal track halved): 7,126 / 7,126 halves keep the species. Empty tail (box left where an
animal track ended): 2,600 excluded, 64 (2.4%) wrongly an animal (warm footprints or a second animal).

**Repair (2,000 test clips, r1):** 99.8% of animal frames still covered by a piece with the same species; 0 of 121
merges join two different labelled species.

**Against Tim's gallery votes on confidently-wrong false positives** (71 cards plus 8 reference cards; one "box on the animal" track could not be matched):

| Tim's vote | → false-positive | → animal |
|---|---|---|
| genuine false positive (6) | 6 | 0 |
| FP, animal elsewhere in frame (27) | 25 | 2 |
| box on the animal (14) | 4 | 9 (several split off a cold tail) |
| partial / tracking failure (32) | 16 | 16 |

On these cards, when the tools turn an original false-positive into an animal they are right 93% of the time. The
cards were hand-picked model errors, not a random sample, and the blind review below shows heat-only flips are much
less reliable in general.

## Known limitations

- **Heat-only splitting rarely cuts partial tracks:** 3 of 32 in Tim's votes. In those tracks the tracker usually
  drifts onto another warm object, so the heat doesn't drop. Stage 3a tests full-frame V-JEPA appearance for this.
- **`HOT_K` = 1.0 K (the same value as repair's `COLD_K`) is a judgement call.** Pieces just above it (1.0–1.5 K) in single-species clips become that species.
  The ledger keeps `heat_K`, so a stricter cut can be applied later without re-running anything.
- **`clip-animal` relies on single-species clips.** In multi-species clips the piece stays excluded rather than guessing.
- These are label decisions, not ground truth. Model scores are still reported against the original Cacophony labels
  for comparability with their published numbers.

## Files

| file | contents |
|---|---|
| `runs/labels/ledger.parquet` | one row per repaired piece, all clips (schema in `tvac/labels/ledger.py`) |
| `runs/labels/ledger_params.json` | every threshold used plus the code commit |
| `runs/labels/transition_matrix.csv` | original label × new label counts |
| `runs/caco_regroup.json` | Cacophony's tag → class mapping, generated from their `get_mappings` |
| `runs/labels/fp_votes_tim.txt` | Tim's 71+8 gallery votes used for validation |
| `runs/ledger_v2/ledger.parquet` | ledger v2 (research run), with `rules_version`, `hot_K` and `animalness` columns; `ledger_params.json` records the code commit and the animal-ness file's hash |
| `runs/ledger_v2/animalness.parquet` | animal probability per (clip, track, tubelet) |
| `runs/stage3a/vjepa_check_*.json` | the blind 40-card review: card key and Tim's votes |

## Ledger v1 summary (full run, all clips)

280,489 repaired pieces from 121,159 clips. **7,309 pieces (2.6%) change modelled label.**
Repair operations: 191,388 unchanged, 80,638 pieces cut out of a longer track, 8,463 merged pieces.
Rules used: animal 164,257, fp 65,225, other 44,283, clip-animal 6,301, unmatched 279, fp-but-hot 144.

| most common changes | pieces |
|---|---|
| false-positive → bird | 2,592 |
| false-positive → human | 1,112 |
| false-positive → rodent | 596 |
| false-positive → possum | 486 |
| false-positive → vehicle | 357 |
| false-positive → leporidae | 337 |
| false-positive → excluded | 210 |
| rodent → excluded | 191 |
| false-positive → cat | 174 |
| false-positive → penguin | 134 |

Almost every change is a Cacophony **false-positive** track becoming an animal through the `clip-animal` rule (hot, in a
single-species clip). The largest group is false-positive → bird. Heat is the only evidence for these switches so far.

## Second piece of evidence: full-frame V-JEPA animal-ness

V-JEPA 2.1 is run on whole frames (384×288, 16-frame windows) and its patch tokens are pooled inside each track's box,
giving an appearance vector per tubelet (2 frames). A logistic-regression probe, cross-validated by site on 5,060
test clips, scores each tubelet as animal or false-positive.

| check | AUC |
|---|---|
| animal vs false-positive, per tubelet | 0.985 |
| animal vs false-positive, per track (mean probability) | 0.990 |
| Tim's "box on the animal" vs genuine / animal-elsewhere false positives | 0.97 |
| Tim's partial tracks vs other false-positive votes (best signal) | 0.75 (heat: 0.83) |
| re-linking fragments of the same animal | 0.70 (48 px crop features: 0.63) |

Partial tracks flicker between animal and not, so there is no clean cut point, and the tokens carry some context from
around the box, so a false-positive track next to an animal can look animal-like.

As an extra rule, a `clip-animal` flip is rejected when mean animal-ness is below 0.5, and a cold `fp` piece in a
single-species clip is rescued when it is at least 0.8. On those test clips this rejects 161 of the heat-only flips and
rescues 10. Against the gallery votes it is slightly better than heat alone, but it breaks 2 votes through context
leakage.

**Blind review (40 cards, shuffled, no model output shown):**

| group | on the animal | partly | not on an animal |
|---|---|---|---|
| heat says animal, V-JEPA rejects (30) | 1 | 5 | 24 |
| both say animal (6) | 4 | 2 | 0 |
| cold piece V-JEPA would rescue (4) | 0 | 3 | 1 |

Where they disagree, V-JEPA is right: 24 of 30 heat-only flips were not on an animal. The rejection rule therefore
went into ledger v2 (below) and the rescue rule did not. The thresholds and probe in this section were fitted on test
clips; ledger v2 uses a probe trained on training-split clips only. Neither model v2 nor B was trained on ledger
labels; both use the original Cacophony labels.

## Ledger v2

`tvac.labels.transfer.RULES_V2`, built with `scripts/build_ledger.py --rules v2`. v1 stays reproducible
(`RULES_V1`, golden test against the published ledger).

| change from v1 | why | effect |
|---|---|---|
| a `clip-animal` flip needs full-frame animal-ness ≥ 0.5 (`clip-animal-rejected` below, `clip-animal-unverified` when no score) | heat alone was wrong on 24 of 30 blind cards | 5,326 flips rejected, 851 kept |
| no flip to insect (`fp-no-heat-evidence`) | insects sit at ambient temperature; heat is no evidence | 125 pieces stay false-positive |
| a cold piece cut off a longer animal track is excluded (`animal-cold`); whole tracks and insects keep their label | the empty end of a track is not the animal | 5,933 pieces excluded |
| cover counts frames matched by any track of a class | merged fragments of one animal fell below 0.5 cover | 227 merged pieces now labelled |
| reasons quote the heat the rules used (`hot_K`); a merged piece's original label is its longest source; "split" ignores boxes past the clip | v1 reasons could disagree with the rule | — |

**Animal-ness probe:** linear probe on full-frame V-JEPA 2.1 features (2,969,930 tubelets from 17,309 clips), trained
only on clips in the training part of both splits. Those clips are scored out-of-fold by site; all other clips by the
probe fitted on all of them. Tubelet AUC animal vs false-positive: 0.959 (training clips, out-of-fold), 0.970 (all
other clips). Features were extracted for the clips of every v1 `clip-animal` flip; one candidate exists only under the
v2 rules and stays unverified (excluded). The published features came from the research extractor, which
`scripts/extract_fullframe.py` reproduces (cosine ≥ 0.999 per tubelet on the checked clips; the test requires > 0.99).

**Tried and dropped:** blocking a flip while that species is already tracked by another piece at the same time. On
Tim's reviewed pieces it rejected real animals (all 5 blind cards voted "on the animal", 10 gallery pieces with the box
on the animal: second individuals and duplicate tracks). It remains available as `Rules.block_tracked_species`.

**Against Tim's reviewed pieces** (share labelled an animal). The v2 rule choices, including dropping the species
block, were made on these same 119 pieces, so this table is not an independent test:

| Tim's vote | v1 | v2 |
|---|---|---|
| blind: on the animal (5) | 100% | 80% |
| blind: partly (10) | 70% | 10% |
| blind: not on an animal (25) | 96% | 4% |
| gallery: box on the animal (14) | 79% | 64% |
| gallery: partial track (32) | 59% | 31% |
| gallery: animal elsewhere in the frame (27) | 11% | 0% |
| gallery: genuine false positive (6) | 0% | 0% |

**Summary (all clips):** 280,489 pieces from 121,159 clips (24 clips unreadable); 7,165 change modelled label.
False-positive → animal: 6,294 in v1, 869 in v2 (850 V-JEPA-verified flips, 19 false-positive pieces that overlap a
human-labelled animal track, 13 of them merged false-positive + animal fragments; v1 has 19 such pieces too).
Compared with v1, per-class animal labels fall by 1.6–10.9% over all clips (bird −10.3%, vehicle −10.9%), mostly
cut-off cold tails and rejected flips; within Cacophony's training split by 0.7–11.7%, and within the training part of
both splits by up to 16.8% (vehicle) and 15.0% (bird). Compared with Cacophony's original labels, per-class counts
change by −4.4% to +9.9% and false-positive loses 1,021 pieces.
