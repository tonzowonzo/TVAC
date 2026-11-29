# Reproducing the results

Everything runs from the repository root after `uv sync`. Commands assume the
data under `data/` and write to `runs/`. Long steps should run detached (e.g.
`systemd-run --user` or `tmux`), not in a foreground shell.

## 1. Data (≈ 600 GB)

1. Download the LILA dataset zip and the split zip from the
   [dataset page](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/)
   and unpack them as:
   ```
   data/full/new-zealand-wildlife-thermal-imaging.json
   data/full/individual-metadata/<clip>_metadata.json
   data/full/videos/<clip>.mp4, <clip>_filtered.mp4
   data/splits_official/new-zealand-wildlife-thermal-imaging-splits.json
   ```
2. Fetch the raw HDF5 clips (resumable, 16 parallel downloads):
   ```bash
   scripts/download_hdf5.sh data 16
   ```
   It exits 1 if any clip failed (listed in `data/hdf/failed.txt`; re-run to
   retry) and 2 if the metadata is missing.
3. Check: `TVAC_DATA=data uv run pytest tests/test_splits.py` rebuilds the
   track table and checks it against the published counts (201,998 tracks).

## 2. Tracks and inputs

```bash
uv run python scripts/build_tracks.py --data data --out runs/b/tracks.parquet --hdf5-labels
uv run python scripts/prepare.py --data data --run runs/b --pool official-train
```

`--hdf5-labels` adds `label_hdf5`, Cacophony's own tags from the HDF5 files
(LILA's metadata collapses "bird/kiwi" to "bird"); `train.py` and
`evaluate.py` use it with `--labels hdf5`. The default, `--labels metadata`,
is what v2 and B trained on. `--tag-file labels/hdf5_tags.csv.gz` adds the
same column from the shipped tag file, without reading the HDF5 files
([labels/README.md](../labels/README.md)).

`--pool` picks the training pool: `official-train` for model B (Cacophony's
whole training split) or `both-train` for v2 (training part of both splits).
Each model needs its own run directory: for v2, run `build_tracks.py` with
`--out runs/v2/tracks.parquet` and `prepare.py --run runs/v2 --pool
both-train`. `prepare.py` writes 48 px inference crops for every track
(≈ 15 GB per run directory), 64 px × 96-frame training tubes for the pool
(≈ 67 GB for B) and the physics features. It is CPU-bound, takes hours,
starts from scratch each time, and lists clips it could not read in
`prepare_errors.tsv`; it exits non-zero if more than 1% of clips failed
(`--max-error-frac`).

**Without the HDF5 files.** `prepare.py --inputs v3 --source mp4` cuts the
crops and tubes from the LILA MP4s (`tvac.data.mp4`): each frame's gain is
re-aligned, since every MP4 frame is stretched to 0–255 on its own, and boxes
come from the blob at each track point. The 8 physics features that need the
HDF5 files are NaN, which the physics token treats as missing, and so is `t`,
since LILA's metadata has no clip times; visit smoothing is then off.
`evaluate.py` records the source and refuses `--params-from` a run made from
the other one. The `label_hdf5` column comes from the shipped tag file
(`build_tracks.py --tag-file labels/hdf5_tags.csv.gz`).

## 3. Fine-tuning, one epoch at a time

```bash
uv run python scripts/train.py --run runs/b --val frozen-b --phase lp1
uv run python scripts/train.py --run runs/b --val frozen-b --phase ft1
uv run python scripts/train.py --run runs/b --val frozen-b --phase ft2
```

Each call prints `val_mean_recall`. `--physics-token` (on every phase) gives the head the track's physics features as one more token, so the physics model needs no separate fusion; it needs `physics.parquet` with the features, leaves out the recording month (it identifies cameras and seasons), the clip's count of human-tagged tracks (a labelling artefact), the tracker's mass and box sizes (they change with the tracker version: the old tracker records no mass) and the absolute and ambient temperatures (they stand in for place and season), and the model is evaluated with `evaluate.py --no-physics`. kiwi-fix is B's recipe on the HDF5 tags,
with `--labels hdf5` on every phase (`train.py --run runs/b --val frozen-b
--labels hdf5 --phase lp1`, and so on); pool tracks without an HDF5 label are
then left out (kiwi-fix's own table kept their metadata labels instead), and a
phase refuses labels that differ from its predecessor's. Run `ft3` and `ft4` only while it rises
by at least 0.005; the cosine schedule ends after `ft4`. Runs are seeded
(`--seed`) but not bit-reproducible. Every phase writes a resumable
`<phase>.partial.pt` every 500 steps (`--save-every`): re-running the same
command after an interruption continues from it, over the batches the
interrupted run had not reached (with fresh augmentation draws). A file
written under other flags, another seed or split, or before the previous
phase's checkpoint (lp1: the tubes or tracks) was rewritten is refused;
delete it to start the phase afresh. `--val frozen-b` / `frozen-v2` reuse the published
validation sets; `balanced` makes a new one. The V-JEPA 2.1 checkpoint
downloads on first use. `--size large` (on every phase) fine-tunes ViT-L
instead of ViT-B (a 5 GB checkpoint, 24 blocks); `predict.py` reads the size
from the run. On an RTX 3090 a fine-tuning epoch takes about 86 min
per 81k training tracks.

## 4. Test predictions and scores

```bash
uv run python scripts/predict.py --run runs/b --checkpoint ft2 --split both
uv run python scripts/evaluate.py --run runs/b --checkpoint ft2
```

`evaluate.py` fits the physics LightGBM, tunes fusion, pooling, the prior
knob and the confidence gate (`trust`) on validation only for mean recall,
then, with those fixed, `demote` (wallaby and penguin calls below that
confidence move to the track's next class) for macro F1, and prints mean
per-class recall on Cacophony's test split next to their published 71.1 (75.5
best case), with macro precision and F1 (a class never called has precision 0;
on the Cacophony split insect tracks are left out, as in the 16-class mean)
and each class's recall and precision; `<checkpoint>_scores.json` keeps them as
`scores`, `macro_precision` and `macro_f1`. Each mean recall has a 95% interval (`intervals`) from resampling camera
units 300 times: named sites, and location 0 cut into batches of consecutive clip ids (`tvac.evaluation.cameras`; the
Cacophony split's 76 batches are frozen in `split_files/official_test_camera_batches.csv.gz`). The batches stand in
for location 0's cameras and make the interval up to 15% too narrow, and a resample that misses a rare class averages
over fewer classes ([results.md](results.md#intervals-on-the-cacophony-split)). To compare two runs, use the paired
interval of `scripts/compare.py <run a>/<checkpoint>_preds.parquet <run b>/<checkpoint>_preds.parquet`, which
resamples the same units for both, on the labelled tracks both scored (`--resamples` for more than 300; `--clips`
also pairs clip-level scores, and visit-level ones when both files carry start times `t`). Each split
also gets clip-level scores, and visit-level ones when every clip has a start time (`clip_scores`, `visit_scores`):
the set of classes other than false-positive and insect called on a clip's or visit's labelled tracks against the set
among their labels, as recall, precision and F1 per class averaged over the classes that occur, the share of empty
clips reported empty, and the share whose class set is exactly right (`tvac.evaluation.clips`;
[results.md](results.md#clip-and-visit-level)). `evaluate.py` tunes and scores on the label
column chosen with `--labels`
(default: the labels the model trained on, which `train.py` records; unlabelled
validation tracks are left out of tuning, unlabelled test tracks take part in
pooling but are not scored), corrects the prior with the training labels, and
on the
Cacophony split it counts an insect call as false-positive
(`metrics.fold_insect`); `--no-trust` keeps the gate off.
`--physics-model tuned` fits the physics LightGBM with smaller trees on
`physics.SIDE_COLUMNS`, without the recording month (it identifies cameras)
and the clip's count of human-tagged tracks; the published tables used
`published`. `--score-dev` and `--score-heldout` also score the Cacophony split's two halves (split by camera group)
(`splits.official_test_dev_clips`, built by `scripts/make_dev_split.py`): `cacophony-dev`, for choosing
checkpoints, recipes and post-processing, and `cacophony-heldout`, for reporting once those are fixed.
Differences under about 3 points on a half are within camera-bootstrap noise. `--tune-on dev` tunes fusion and post-processing on the dev half instead of
validation (then the whole and dev scores include the tuning tracks; report held-out, or pass `--no-score-heldout`
during dev-only screening). `--objective f1` (default: `recall`) tunes fusion, pooling and `τ ∈ [-1.5, 1.5]` for
macro-F1 instead of mean recall, allowing negative `τ` to restore the training class prior on uncertain tracks
(recommended with `--no-demote` on v7). Clip pooling and
visit smoothing see only the test tracks of the split being scored, so
`<checkpoint>_preds.parquet` has a `split` column ("cacophony", "ours",
"cacophony-dev", "cacophony-heldout") and a track appears once per split
scored; filter on `split` before counting. The numbers in
[results.md](results.md) use Cacophony's HDF5 tags (`--labels hdf5` for v2 and
B, which trained on the metadata labels); its "as first published"
column used the metadata labels, no fold and no gate, and
`tests/test_parity.py` reproduces both. Pass `--our-split` for a
model trained on the `both-train` pool to also score unseen sites (it
refuses for B, which trained on those sites).

A final model can train on the whole pool, validation tracks included, with
`train.py --val none`, either selected on the dev half (section 5) or as
follows. Nothing is selected on such a run: run exactly the
phases the validated run kept (its last phase that passed the +0.005 rule)
and score with `evaluate.py --params-from <validated run>/<checkpoint>_scores.json`,
which reuses that run's fusion weight, pooling strengths, prior knob τ and
gate instead of tuning; the prior itself is recomputed from the final run's
training labels (its whole pool). It refuses a donor scored with other labels,
another physics setting or another checkpoint, and `--no-trust` when the
donor's gate is on.

Known difference, kept from the published recipe: validation views are the
centre of the 64 px training tube, while test crops are cut at 48 px. Near
the frame edge the two are clamped differently (by up to 8 px), and for tracks
with more than 96 usable boxes the frames picked differ too; only 10% of test
tracks get identical inputs. Scoring test with tube-style views instead lowers
B by 0.8 and kiwi-fix by 1.4 (with its validation re-framed as well), also on
the tracks where only the window differs ([experiments.md](experiments.md),
section 8), so the direct crops are kept.

The published scores can be checked without retraining from the saved
probabilities: `TVAC_RUNS=<runs> uv run pytest tests/test_parity.py`.

## 5. v6: chosen on dev, reported on held-out

```bash
uv run python scripts/build_tracks.py --data data --out runs/v6/tracks.parquet --hdf5-labels
uv run python scripts/prepare.py --data data --run runs/v6 --pool official-train --inputs v3 \
    --crop-rows official-test
for phase in lp1 ft1 ft2; do
  uv run python scripts/train.py --run runs/v6 --phase $phase --val none --labels hdf5 --inputs v3 \
      --loss logit-adjusted --trainable-blocks 12 --layer-decay 0.85 --train-stem --planned-epochs 2 \
      --physics-token
  uv run python scripts/predict.py --run runs/v6 --checkpoint $phase --split official
  uv run python scripts/evaluate.py --run runs/v6 --checkpoint $phase --no-physics --tune-on dev --score-dev
done
```

`--val none` trains on B's validation tracks too, so no phase reports a validation score: the fine-tuning checkpoint
with the higher `cacophony-dev` score is the model (ft2 in the v6 run), and its `cacophony-heldout` score is the one
reported. `--planned-epochs 2` fixes the cosine schedule at ft1, so the run cannot be extended past ft2 without
starting the fine-tune again. v3 is the same recipe with `--val frozen-b` on every phase, on the code before the
token left out the tracker and temperature features. On an RTX 3090 the linear probe takes about 70 minutes and each
fine-tuning epoch over the whole training split about 4.3 hours.

Where memory is short (Apple's MPS swaps at the default 16 tracks per forward pass when fine-tuning), pass a smaller
`--batch-size` and a larger `--accumulate`, e.g. `--batch-size 4 --accumulate 8`. Every phase of a run must keep the
same product (32 tracks per optimiser step in the published runs). With `--loss logit-adjusted` the split between the
two can differ between phases. With `--loss weighted` the class weights are averaged per forward pass, so another
batch size is another recipe, and every phase must keep the batch size too.

`--keep-tokens F` (fine-tuning phases, V-JEPA 2.1 only) shows the encoder a random fraction F of each track's pooled
cells in every training step, which is faster; validation and `predict.py` always use all of them, so a phase's
validation score is on more tokens than it trained on. Phases may differ in it, so a run can drop tokens in ft1 and
train ft2 on all of them; each phase records the fractions so far, and `evaluate.py` lists them in its conventions
and refuses `--params-from` a run with others. TVAC v7 uses `--keep-tokens 0.5` in `ft1` and `1.0` in `ft2`.

`--compile` on `train.py` and `predict.py` wraps the encoder and head with `torch.compile` for faster GPU throughput
without changing checkpoint weights or conventions.

## 6. Label ledger

```bash
uv run python scripts/build_ledger.py --data data --rules v1 --out runs/labels/v1
```

reproduces the published v1 ledger. Ledger v2 also needs full-frame animal-ness (see [labels.md](labels.md)):

```bash
uv run python scripts/extract_fullframe.py --data data --out runs/fullframe --clips clip_ids.txt
uv run python scripts/score_animalness.py --data data --features runs/fullframe \
    --out runs/fullframe/animalness.parquet
uv run python scripts/build_ledger.py --data data --rules v2 \
    --animalness runs/fullframe/animalness.parquet --out runs/labels/v2
```

`clip_ids.txt` must list every clip with a candidate false-positive → animal flip (the v1 ledger's `clip-animal`
clips cover all but one v2 candidate) plus enough training-split clips to train the probe; the published run used
17,309 clips (≈ 4 h on an RTX 3090). Pieces without features get no flips (`clip-animal-unverified`). The paths
above are suggestions; the published research artefacts are listed in [labels.md](labels.md).

## 7. LeVJEPA pretraining (experiment)

Stage 0 of [levjepa_plan.md](levjepa_plan.md). The LeVJEPA model code is the pinned submodule `third_party/levjepa`
(only its MIT `model.py` and `loss.py` are loaded).

```bash
uv run python scripts/pretrain_levjepa.py --run runs/v6 --out runs/levjepa_a
uv run python scripts/pretrain_levjepa.py --run runs/v6 --out runs/levjepa_b --keep 0.25 --local-scale 0.1 0.5
```

It pretrains on the run's v3 training tubes without labels and refuses official-test tubes. `step_<N>.pt` holds the
EMA encoder every `--save-every` steps; `pretrain.log` has the loss and, every `--eval-every` steps, the held-out
tubes' loss and readout spread (falling towards 0 means collapse). Re-running with the same flags resumes from
`last.pt`; other flags are refused there.

To fine-tune from a snapshot, add `--backbone levjepa --backbone-checkpoint runs/levjepa_a/step_<N>.pt` to every
phase of the v6 command line (the checkpoint sets the encoder size; `--size` stays V-JEPA 2.1's). The encoder's tokens
are averaged over frame pairs, so the head sees the same 784 tokens as with V-JEPA 2.1. `predict.py` recognises the
encoder from the checkpoint, and `evaluate.py` records it and refuses `--params-from` a run with the other one.

## 8. TVAC v7

Pre-registered in [v7_plan.md](v7_plan.md); single-seed `v7_s0` is published in [results.md](results.md) (Stage 2's 3-seed ensemble remains to be run). Three additions to the v6 pipeline:

- `prepare.py --inputs v3 --min-window W` (at least 16; default 48) lowers the minimum v3 crop side in frame pixels
  so small or distant animals occupy more of the 224 px input (`min_window` is recorded in `crop_rows.json`).
- `train.py --pool foveated` keeps the centre 6×6 patches of each tubelet unpooled and 2×2-pools only the outer
  2-cell border (1,216 tokens across 16 tubelets instead of 784 under `--pool grid`). Every phase of a run must use
  the same `--pool` (and `--no-decay-1d`, if set); `predict.py` infers the pooling layout from the head's positional
  embeddings, and `evaluate.py` records both settings and refuses `--params-from` a run that differs in either.
- `scripts/ensemble.py --runs <run 0> <run 1> ... --checkpoint <phase> --out <ens run>` averages two or more runs'
  `<phase>_{val,test}_probs.npz` in log-probability space (renormalised geometric mean) and symlinks the shared
  track and feature files so `evaluate.py` and `compare.py` score the ensemble directly.

End-to-end scripts for running v7 on a rented GPU node with anonymous LILA downloads and optional S3/R2 artefact sync are in [cloud_run.md](cloud_run.md).
