# TVAC v9 Plan: Thermal-Native SSL, Cross-Region Few-Shot & Open-Set OOD

Follow-on roadmap after `v8.3` (V-JEPA 2.1 ViT-L teacher + distilled
`convnext-tiny/nano/atto` students + `CausalVisitTransformer`) and `v8.4`
(zero-retraining OOD detection in `tvac.ood`).

## Motivation

`v8.3` reaches `94.8%` accuracy / `92.8` Predator Free 2050 F1 (`84.7` 18-class
macro F1) on New Zealand cameras, and `convnext-tiny` (16M) distills to within
`0.6` macro F1 of the 304M teacher on per-track scoring. Further gains on NZ
supervised benchmarks are approaching label-noise and 160×120 resolution limits.

`v9` therefore shifts focus to three capabilities that unlock global
conservation deployments (e.g. Australia, UK/Scotland, predator-free islands):

1. **Thermal-native self-supervised pre-training (`v9_SSL`)** — learn general
   nocturnal wildlife motion/silhouette representations directly from unlabeled
   LWIR video, avoiding both RGB-to-thermal domain gap and supervised neural
   collapse.
2. **Cross-region few-shot adaptation (`tvac finetune`)** — let an overseas or
   sanctuary team adapt TVAC to a new local fauna list from 50–200 labeled
   tracks per species in minutes on a single GPU (or Apple Silicon).
3. **First-class Open-Set / OOD ("unknown animal") detection** — flag novel
   species, biosecurity incursions, and sensor anomalies instead of forcing
   confident wrong softmax guesses.

---

## Pillar 1 — Thermal-Native SSL (`v9_SSL`)

- **Data:** 5M+ unlabeled thermal track tubes across Cacophony's full historical
  archive (NZ, Orkney/UK, Australia) including the `unidentified` and `animal`
  tracks currently excluded from supervised training.
- **Objective:** V-JEPA / DINO-style predictive masked video pre-training on
  radiometric 3-channel track tubes (no supervised class bottleneck).
- **Why it matters for both transfer and OOD:** Supervised cross-entropy and
  knowledge distillation intentionally discard visual/gait cues not needed to
  separate the 19 NZ classes (neural collapse), causing near-OOD animals like
  `fox` (vs `dog/cat`), `wombat` (vs `possum`), and `otter` (vs `mustelid`) to
  collapse into existing NZ clusters. SSL preserves full shape, gait, and
  thermal-profile structure.
- **Estimated compute:** ~\$200–\$300 on rented A100/H100 (deferred until
  budgeted; validate recipe first on a 500k-track pilot).

---

## Pillar 2 — Cross-Region Few-Shot Kit (`tvac finetune`)

- **Goal:** Given a new region's `.cptv` + `.txt` tracks (e.g. Australian
  `fox`, `wombat`, `kangaroo`, `bandicoot` or UK `otter`, `badger`, `fox`,
  `squirrel`), fine-tune a `convnext-tiny` or `v9_SSL` backbone with:
  - Frozen or low-LR backbone + Cosine/MLP head + 76-feature physics fusion.
  - Class-balanced sampling and LoRA / last-stage unfreezing for 20–200
    tracks/species.
  - Automatic `.onnx` + `model.json` + OOD statistics export for drop-in use in
    `classifier-pipeline` and `tvac-edge`.

---

## Pillar 3 — Open-Set / OOD Detection

Building on the zero-retraining `tvac.ood` module shipped in `v8.4`
(Mahalanobis + L2 Cosine k-NN):

1. **Uncollapsed SSL Embeddings + Joint `[emb, α·physics]` `CosineKNNOOD`:**
   - Local ablation on 125 real NZ/AU/UK OOD tracks showed naive Outlier
     Exposure on human-tagged `unidentified` tracks backfired (`0.589` vs
     `0.769` AUROC) because most `unidentified` tracks are blurry/distant NZ
     animals rather than novel species. Instead, combine `v9_SSL` uncollapsed
     representations with non-parametric Joint `CosineKNNOOD` (and only use
     verified non-NZ/OOD species if doing OE).
2. **Cosine / Hyperspherical Prototype Head:**
   - Replace the unbounded final `nn.Linear` layer with L2-normalized cosine
     prototypes (or a Dirichlet/evidential head) to prevent unbounded feature
     norms from producing confident wrong predictions (e.g. `cow → sheep 88%`).
3. **Separate Physics-Only OOD Branch:**
   - 48×48 crop resizing erases absolute animal scale (`kangaroo` vs `wallaby`,
     `cow` vs `sheep`). Maintaining a dedicated density/distance model on raw
     physical size, thermal mass, and gait speed prevents the visual backbone
     from discarding scale anomalies.
4. **Region-Aware Biosecurity Mode:**
   - Combine global OOD distance with a site-specific expected-species prior so
     predator-free islands or overseas deployments can alert on *both* globally
     novel species (`wombat`, `sealion`) and locally unexpected incursions
     (`stoat` on a sanctuary island).

---

## Pillar 4 — Intentional Per-Track Corruption for `CausalVisitTransformer`

- Analysis of `v8.4a` showed that `ft2`-trained Visit Transformer weights
  outperformed clean `ft3` weights largely because the historical 2025 `bw16`
  endianness bug injected uncertain/noisy per-track logits into otherwise clean
  5-minute visits (`H = 1.358` vs `1.262`), acting as accidental per-track
  regularization.
- In `v9`, reproduce this intentionally in `scripts/train_visit_cross_track.py`
  via **random per-track logit corruption / masking** (corrupting 15–25% of
  individual tracks within a visit rather than adding uniform noise to all
  tracks in a batch), plus **visit-level OOD pooling** across the 5-minute
  window.
---

## Pillar 5 — Classifier Robustness & Taxonomy Refinement

- **Keep `.txt` + 5-Frame Temporal `ThermalCenterNet` as the detector baseline:**
  - `v8.4` eliminated single-frame flicker and brief dropouts via enclosing-box
    containment NMS, ByteTrack stage-2 low-score recovery, handoff stitching, and
    5-frame temporal `ThermalCenterNet` (`in_channels=7`).
  - Controlled 4090 testing (`N = 1,000` animal + pure-FP clips) confirmed that
    training 5-frame Temporal `ThermalCenterNet` directly on Cacophony `.txt`
    tracks + 1:1 pure-FP clips already reaches `98.2%` R@0.3, `99.4%`
    CenterHit, and `-70%` FP tracks (`57%` of pure-FP clips completely killed)
    at ~0.5 ms/frame — leaving minimal headroom in localization.
- **Tracker-invariant physics & box-jitter augmentation:** Add per-feature
  Gaussian noise (`N(0, 0.15)` on standardized physics), per-feature dropout
  (`p = 0.10`), and box-jittered extraction (`±15%` box scale, `±2 px` centroid
  jitter) during `v9` classifier training so models stay invariant to tracker
  differences rather than overfitting to `.txt` blob-tracker motion quirks.
- **Fine-grained `mouse` vs. `rat` split:** Local camera-disjoint 5-fold CV
  (42 cameras, 535 tracks) showed frozen `convnext-tiny` embeddings + physics
  already separate `mouse` from `rat` at `0.864` AUROC despite never being
  trained on the split — promote `mouse` and `rat` to separate classes in `v9`
  (alongside `stoat`/`ferret` where data permits).

---

## Parked / Disproven Directions (Do Not Re-Run)

Recorded here so future iterations do not re-spend GPU budget on dead ends:

1. **V-JEPA 2.1 Teacher Tracker → CenterNet Distillation (`v8.5`, rejected):**
   - Full 34,258-clip Stage 1 + Stage 2 run (`runs_v8_5_tracker/` on R2) failed
     both visually and quantitatively: coarse `16×16` ViT-L patch tokens merged
     nearby multi-animal targets (`1546742`), `2.2%` of teacher boxes
     (`41k / 1.88M`) blew up `> 100 px` causing full-screen flashes
     (`1108613`), and hard-thresholded (`0/1`) pseudo-labels turned faint
     animals into hard negatives (`71–82%` R@0.3 vs. `95.8%`).
2. **SAM 3.1 PVS Offline Mask-Refiner → CenterNet Distillation (tested & parked):**
   - Controlled 4090 A/B (`N = 100, 200, 500, 1000`, `runs_sam31_eval_2k/` on
     R2) showed zero-shot SAM 3.1 PVS (`+2 px` pad, connected-component split)
     eliminated every V-JEPA failure mode (zero recall cliff, zero full-screen
     flashes, clean multi-bird separation, and better whole-body silhouettes on
     daytime thermal crossover like kākāpō `3158374`).
   - However, at `N = 1,000` it was a dead heat with training CenterNet directly
     on `.txt` + pure-FP clips (`97.2%` vs. `98.2%` R@0.3; `98.5%` vs. `99.4%`
     CenterHit; `62` vs. `55` FP tracks). Classical `.txt` background
     subtraction + YOLO assist already saturates 160×120 localization, so
     full-archive SAM 3.1 pseudo-labeling is parked unless a downstream species
     classification check on `poor tracking` / `part` clips shows a clear gain.
3. **Outlier Exposure on `unidentified` tracks (disproven in `v8.4`):**
   - Naive OE on human-tagged `unidentified` tracks degraded OOD AUROC from
     `0.769` to `0.589` because most `unidentified` tracks are blurry/distant
     in-distribution NZ animals rather than novel species.
