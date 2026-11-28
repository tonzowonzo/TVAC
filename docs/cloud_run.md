# Running TVAC v7 on a rented cloud GPU

This guide runs the TVAC `v7` workflow ([v7_plan.md](v7_plan.md)), renders all
figures and showcase animations on the GPU (`scripts/make_figures.py`), pushes
and verifies checkpoints + figures in Cloudflare R2 (`scripts/r2_sync.sh`), and
automatically stops GPU billing on exit.

It uses **personal accounts only** — zero work GCP credentials or `gcloud` CLI
setup. LILA downloads directly over anonymous public HTTPS.

## 1. Accounts to create

1. **GPU rental:** [RunPod](https://www.runpod.io/) (or
   [Vast.ai](https://vast.ai/)). Choose a fresh Ubuntu PyTorch 2.x pod with
   fast **local NVMe** storage mounted at `/workspace`.
2. **Object storage:**
   [Cloudflare R2](https://www.cloudflare.com/developer-platform/products/r2/).
   Zero egress fees, ~\$0.015/GB-month, and S3-compatible with `rclone` via API
   keys alone. Holds the saved checkpoints, predictions, scores, and rendered
   `figures/` (`~12–15 GB`), plus the future ~700 GB Cacophony data when ready.

In Cloudflare R2: create a bucket (e.g. `tvac`) and an S3 API token with
**Object Read & Write** permission on that bucket. You will copy four values
into `.env.cloud` on the pod: `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`,
`R2_SECRET_ACCESS_KEY`, and `R2_BUCKET`.

## 2. Pod sizing & approximate costs

- **Round 1, single model (`--stage single`, recommended first run on LILA):**
  - **GPU:** **1× RTX 4090 (24 GB)** with **≥16 vCPUs**, **≥64 GB RAM**,
    **40 GB Container Disk**, and a **1200 GB Volume Disk** mounted at
    `/workspace`.
  - **Wall time:** ~2–3 h download + `prepare.py`, ~4 h training + eval +
    figure rendering (**~6–7 h total**).
  - **Round 1 GPU + pod disk cost:** **~\$4 – \$6** once the pod is
    stopped/terminated after completion.
- **Full 3-seed ensemble later (`--stage all`):** **1×–2× RTX 4090**, ~11–15 h
  total (**~\$10 – \$18**).
- **Keeping storage for ~3 months until the +700 GB Cacophony data arrives:**
  - Leaving a **1.2 TB Volume Disk parked on a stopped RunPod pod** costs
    **~\$82/month** (\$0.07/GB-month first TB + \$0.05/GB-month above 1 TB).
  - Instead, **terminate the pod** once models + `figures/` are verified in
    Cloudflare R2: holding those saved artefacts (~15 GB) in R2 costs
    **~\$0.25/month** (<\$1 over 3 months), and LILA re-downloads over HTTPS in
    ~30 minutes next time.
- **Round 2 (LILA + ~700 GB new Cacophony data):**
  - **GPU:** 2×–3× RTX 4090, **2.5 TB Volume Disk**, ≥128 GB RAM (~**\$25–\$45**
    all-in compute). Storing 700 GB in Cloudflare R2 across a few months costs
    **~\$10.50/month** with zero egress fees.

## 3. Step-by-step Round 1 workflow (LILA `v7`)

1. **Create your pod on RunPod:**
   - Pick **Secure Cloud** → **1× RTX 4090** → **RunPod PyTorch 2.4+**
     template.
   - Click **Edit Template**: set **Container Disk (Temporary)** = `40 GB` and
     **Volume Disk (Persistent)** = `1200 GB` mounted at `/workspace`
     (do *not* put the 1.2 TB on Container Disk — RunPod wipes Container Disk on
     stop). Network Volume can stay empty.
2. **SSH into the pod** and clone + bootstrap in `/workspace`:
   ```bash
   cd /workspace
   git clone --recurse-submodules git@github.com:tonzowonzo/TVAC.git
   cd TVAC
   scripts/bootstrap_cloud.sh --cache-root /workspace
   ```
3. **Configure Cloudflare R2 keys on the pod** (git-ignored by `.env.*`):
   ```bash
   cat > .env.cloud <<'EOF'
   R2_ACCOUNT_ID=your_cloudflare_account_id
   R2_ACCESS_KEY_ID=your_r2_access_key_id
   R2_SECRET_ACCESS_KEY=your_r2_secret_access_key
   R2_BUCKET=tvac
   EOF
   chmod 600 .env.cloud
   ```
4. **Launch inside `tmux`** so disconnects never interrupt training:
   ```bash
   tmux new -s tvac

   # Single-model run: downloads LILA, prepares v3 --min-window 32 inputs,
   # trains 1 v7 model, scores cacophony-dev + cacophony-heldout, renders all
   # figures & showcase WebPs, verifies the upload in R2, then stops the pod:
   scripts/run_cloud_v7.sh --download --stage single --sync-r2 --stop-pod
   ```
   *(If you later want the full 3-seed ensemble, pass `--stage all` on a
   2× RTX 4090 pod, or `--terminate-pod` instead of `--stop-pod` to delete the
   pod automatically once `r2_sync.sh verify-run` passes; on any failure,
   `--terminate-pod` falls back to `--stop-pod` so local files aren't lost.)*

## 4. What gets rendered and backed up before shutdown

At the end of Stage 1 (`runs/v7_s0/figures/`) and Stage 2
(`runs/v7_ens/figures/`), `scripts/make_figures.py` writes:

- `scoreboard_precision_recall_f1.{webp,png}` (macro P / mean R / macro F1 with
  95% camera-unit CIs, overall + Lepton 3.5 + Lepton 3)
- `per_class_all.{webp,png}` and `per_class_lepton35.{webp,png}`
- `confusion_matrix.{webp,png}` and `training_loss.{webp,png}`
- `metrics_breakdown.json` and `summary_tables.md`
- `showcase/*_{input,attn,vsim,clip}.webp` + `*_still.webp` + `manifest.json`
  (GPU-rendered head attention and encoder similarity animations)

`scripts/r2_sync.sh push-runs` uploads checkpoints, probs, predictions, scores,
logs, and `figures/` (skipping `tubes.npy` and `crops.npy`), and
`scripts/r2_sync.sh verify-run` checks every expected file on R2 before the
shutdown trap runs. Pull everything onto your laptop afterwards with:

```bash
scripts/r2_sync.sh pull-runs runs
```

## 5. Round 2 preview (LILA + ~700 GB new Cacophony data)

1. Stage the new Cacophony dump into R2 once (never stored on your work
   laptop or GCP):
   ```bash
   scripts/r2_sync.sh push-data /path/to/new_cacophony cacophony-new
   ```
2. On a **2.5 TB NVMe** GPU pod, pull both datasets:
   ```bash
   scripts/download_lila.sh --data data --jobs 64
   scripts/r2_sync.sh pull-data cacophony-new data/new_cacophony
   ```
3. Once the reader and camera-disjoint `new-{train,dev,test}` split files from
   [new_data_plan.md](new_data_plan.md) are in place, re-run `run_cloud_v7.sh`
   on the combined dataset.
