#!/bin/bash
# Resumable, multi-GPU-aware orchestrator for TVAC v7 training (docs/v7_plan.md).
#
# Stages:
#   single Prepare v7_s0, train/predict 1 model (seed 0), score both
#          cacophony-dev and cacophony-heldout, render held-out figures (default).
#   1      Prepare v7_s0 (or reuse v6 tracks/physics), optional v6 baseline,
#          train/predict seed 0, score + compare strictly on cacophony-dev.
#   2      Symlink v7_s0 inputs into v7_s1 and v7_s2, train seeds 1 & 2 (in
#          parallel on 2+ GPUs), ensemble into v7_ens, score cacophony-heldout.
#   all    Run Stage 1 followed by Stage 2 (3-seed ensemble).
#
# Usage: scripts/run_cloud_v7.sh [OPTIONS]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DATA="data"
RUNS="runs"
STAGE="single"
POOL="foveated"
OBJECTIVE="f1"
MULTILAYER=0
MIN_WINDOW=32
POOL_SPLIT="official-train"
PREP_WORKERS=16
TRAIN_WORKERS=10
DOWNLOAD=0
PULL_R2=0
SYNC_R2=0
R2_PREFIX="runs"
WITH_V6_BASELINE=0
STOP_POD=0
TERMINATE_POD=0
R2_VERIFIED=0

usage() {
  cat <<'EOF'
Usage: scripts/run_cloud_v7.sh [OPTIONS]

Run TVAC v7 Stage 1 (single-seed dev check) and/or Stage 2 (3-seed ensemble)
resumably on a rented GPU machine, generating figures and optional R2 backups.

Options:
  --data DIR               Data directory (default: data)
  --runs DIR               Runs output directory (default: runs)
  --stage {single,1,2,all} Stage to run (default: single)
  --pool {foveated,grid}   Token pooling layout (default: foveated)
  --objective {f1,recall}  evaluate.py tuning objective (default: f1, with --no-demote)
  --multilayer             Enable V-JEPA 2.1 multi-layer [6, 9, 12] readout
  --min-window INT         prepare.py --min-window (default: 32)
  --pool-split SPLIT       official-train or both-train (default: official-train)
  --prep-workers INT       Workers for build_tracks/prepare (default: 16)
  --train-workers INT      DataLoader workers per seed (default: 10)
  --download               Download LILA dataset first via download_lila.sh
  --pull-r2                Pull existing runs/ from R2 at startup
  --sync-r2                Push runs/ (models + figures, no memmaps) & verify on R2
  --r2-prefix PREFIX       Remote R2 prefix for pull/push/verify (default: runs)
  --with-v6-baseline       Train 1-seed v6 baseline in <runs>/v6 if missing
  --stop-pod               Stop RunPod pod on exit (success or failure)
  --terminate-pod          Remove RunPod pod after R2 verification succeeds;
                           falls back to --stop-pod on failure (needs --sync-r2)
  -h, --help               Show this help message and exit
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --data)
      [ "$#" -ge 2 ] || { echo "error: --data needs a path" >&2; exit 2; }
      DATA="$2"
      shift 2
      ;;
    --runs)
      [ "$#" -ge 2 ] || { echo "error: --runs needs a path" >&2; exit 2; }
      RUNS="$2"
      shift 2
      ;;
    --stage)
      [ "$#" -ge 2 ] || { echo "error: --stage needs a value" >&2; exit 2; }
      STAGE="$2"
      shift 2
      ;;
    --pool)
      [ "$#" -ge 2 ] || { echo "error: --pool needs a value" >&2; exit 2; }
      POOL="$2"
      shift 2
      ;;
    --objective)
      [ "$#" -ge 2 ] || { echo "error: --objective needs a value" >&2; exit 2; }
      OBJECTIVE="$2"
      shift 2
      ;;
    --multilayer)
      MULTILAYER=1
      shift
      ;;
    --min-window)
      [ "$#" -ge 2 ] || { echo "error: --min-window needs an int" >&2; exit 2; }
      MIN_WINDOW="$2"
      shift 2
      ;;
    --pool-split)
      [ "$#" -ge 2 ] || { echo "error: --pool-split needs a value" >&2; exit 2; }
      POOL_SPLIT="$2"
      shift 2
      ;;
    --prep-workers)
      [ "$#" -ge 2 ] || { echo "error: --prep-workers needs an int" >&2; exit 2; }
      PREP_WORKERS="$2"
      shift 2
      ;;
    --train-workers)
      [ "$#" -ge 2 ] || { echo "error: --train-workers needs an int" >&2; exit 2; }
      TRAIN_WORKERS="$2"
      shift 2
      ;;
    --download)
      DOWNLOAD=1
      shift
      ;;
    --pull-r2)
      PULL_R2=1
      shift
      ;;
    --sync-r2)
      SYNC_R2=1
      shift
      ;;
    --r2-prefix)
      [ "$#" -ge 2 ] || { echo "error: --r2-prefix needs a prefix" >&2; exit 2; }
      R2_PREFIX="$2"
      shift 2
      ;;
    --with-v6-baseline)
      WITH_V6_BASELINE=1
      shift
      ;;
    --stop-pod)
      STOP_POD=1
      shift
      ;;
    --terminate-pod)
      TERMINATE_POD=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$STAGE" in
  single|1|2|all) ;;
  *) echo "error: --stage must be single, 1, 2, or all" >&2; exit 2 ;;
esac
case "$POOL" in
  foveated|grid) ;;
  *) echo "error: --pool must be foveated or grid" >&2; exit 2 ;;
esac
case "$OBJECTIVE" in
  f1|recall) ;;
  *) echo "error: --objective must be f1 or recall" >&2; exit 2 ;;
esac
case "$POOL_SPLIT" in
  official-train|both-train) ;;
  *) echo "error: --pool-split must be official-train or both-train" >&2; exit 2 ;;
esac
if [ "$TERMINATE_POD" -eq 1 ] && [ "$SYNC_R2" -ne 1 ]; then
  echo "error: --terminate-pod requires --sync-r2 so models and figures are backed up before pod deletion" >&2
  exit 2
fi

cd "$REPO_ROOT"

PARENT_DIR="$(cd "$REPO_ROOT/.." && pwd)"
if [ -w "$PARENT_DIR" ]; then
  CACHE_ROOT="${CACHE_ROOT:-$PARENT_DIR}"
else
  CACHE_ROOT="${CACHE_ROOT:-$DATA}"
fi

mkdir -p "$DATA/.tmp" "$CACHE_ROOT/.cache/torch" "$CACHE_ROOT/.cache/inductor" \
  "$CACHE_ROOT/.cache/uv" "$RUNS"
export TMPDIR="${TMPDIR:-$DATA/.tmp}"
export TORCH_HOME="${TORCH_HOME:-$CACHE_ROOT/.cache/torch}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/.cache/inductor}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$CACHE_ROOT/.cache/uv}"

if [ -z "${RUNPOD_POD_ID:-}" ] && [ -f /etc/rp_environment ]; then
  RUNPOD_POD_ID="$(sed -n "s/^export RUNPOD_POD_ID=//p; s/^RUNPOD_POD_ID=//p" /etc/rp_environment | tail -n 1 | tr -d "\"'")"
  export RUNPOD_POD_ID
fi

runpod_rest_key() {
  if [ -n "${RUNPOD_REST_API_KEY:-}" ]; then
    printf '%s' "$RUNPOD_REST_API_KEY"
  elif [ -f /root/.runpod_key ]; then
    tr -d '\r\n ' < /root/.runpod_key
  fi
}

stop_pod() {
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    echo "warning: --stop-pod requested, but \$RUNPOD_POD_ID is unavailable; stop the instance in your dashboard" >&2
    return
  fi
  echo "Stopping RunPod pod $RUNPOD_POD_ID..."
  if command -v runpodctl >/dev/null 2>&1 \
     && env -u RUNPOD_API_KEY runpodctl stop pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then
    return
  fi
  local rest_key
  rest_key="$(runpod_rest_key)"
  if [ -n "$rest_key" ] && command -v curl >/dev/null 2>&1; then
    local code
    # Try REST API v2 /stop first, then /action {"action":"stop"}.
    code="$(curl -sS -o /tmp/rp_stop.out -w '%{http_code}' -X POST \
      -H "Authorization: Bearer $rest_key" \
      "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/stop" || echo 000)"
    if [ "$code" -ge 200 ] && [ "$code" -lt 300 ]; then
      return
    fi
    echo "warning: REST v2 /stop returned HTTP $code ($(cat /tmp/rp_stop.out 2>/dev/null || true)); trying /action..." >&2
    code="$(curl -sS -o /tmp/rp_stop.out -w '%{http_code}' -X POST \
      -H "Authorization: Bearer $rest_key" \
      -H "Content-Type: application/json" \
      -d '{"action":"stop"}' \
      "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" || echo 000)"
    if [ "$code" -ge 200 ] && [ "$code" -lt 300 ]; then
      return
    fi
    echo "error: REST v2 /action stop returned HTTP $code ($(cat /tmp/rp_stop.out 2>/dev/null || true)); stop pod manually!" >&2
  else
    echo "warning: could not stop pod $RUNPOD_POD_ID via runpodctl or REST API v2; stop it manually" >&2
  fi
}

terminate_pod() {
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    echo "warning: --terminate-pod requested, but \$RUNPOD_POD_ID is unavailable; delete the instance manually" >&2
    return
  fi
  echo "Removing RunPod pod $RUNPOD_POD_ID (R2 backup verified)..."
  if command -v runpodctl >/dev/null 2>&1 \
     && env -u RUNPOD_API_KEY runpodctl remove pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then
    return
  fi
  local rest_key
  rest_key="$(runpod_rest_key)"
  if [ -n "$rest_key" ] && command -v curl >/dev/null 2>&1; then
    local code
    code="$(curl -sS -o /tmp/rp_del.out -w '%{http_code}' -X DELETE \
      -H "Authorization: Bearer $rest_key" \
      "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" || echo 000)"
    if [ "$code" -ge 200 ] && [ "$code" -lt 300 ]; then
      return
    fi
    echo "warning: REST v2 DELETE returned HTTP $code ($(cat /tmp/rp_del.out 2>/dev/null || true)); falling back to stop..." >&2
  fi
  stop_pod
}

cleanup() {
  local rc=$?
  trap - EXIT
  if [ "$rc" -ne 0 ] && [ "$SYNC_R2" -eq 1 ]; then
    echo "Run failed (exit $rc); pushing partial artefacts to R2 before shutdown..." >&2
    "$SCRIPT_DIR/r2_sync.sh" push-runs "$RUNS" "$R2_PREFIX" || true
  fi
  if [ "$rc" -eq 0 ] && [ "$TERMINATE_POD" -eq 1 ] && [ "$R2_VERIFIED" -eq 1 ]; then
    terminate_pod
  elif [ "$STOP_POD" -eq 1 ] || [ "$TERMINATE_POD" -eq 1 ]; then
    if [ "$TERMINATE_POD" -eq 1 ]; then
      echo "warning: keeping disk intact because R2 verification did not complete; stopping GPU pod instead" >&2
    fi
    stop_pod
  fi
  exit "$rc"
}

if [ "$SYNC_R2" -eq 1 ] || [ "$STOP_POD" -eq 1 ] || [ "$TERMINATE_POD" -eq 1 ]; then
  trap cleanup EXIT
fi

link_shared_inputs() {
  local src_dir="$1"
  local dst_dir="$2"
  local src_abs
  src_abs="$(cd "$src_dir" && pwd)"
  mkdir -p "$dst_dir"
  for f in tracks.parquet physics.parquet crops.npy crop_rows.json \
      matched.npy tubes.npy tube_len.npy tube_rows.npy; do
    if [ -e "$src_abs/$f" ]; then
      ln -sf "$src_abs/$f" "$dst_dir/$f"
    fi
  done
}

run_seed() {
  local run_dir="$1"
  local seed="$2"
  local pool_kind="$3"
  local device_arg=()
  if [ "$#" -ge 4 ] && [ -n "$4" ]; then
    device_arg=(--device "$4")
  fi

  local common=(
    --run "$run_dir"
    --seed "$seed"
    --val none
    --labels hdf5
    --inputs v3
    --loss logit-adjusted
    --trainable-blocks 12
    --layer-decay 0.85
    --train-stem
    --planned-epochs 2
    --physics-token
    --pool "$pool_kind"
    --workers "$TRAIN_WORKERS"
    --compile
  )
  if [ "$MULTILAYER" -eq 1 ]; then
    common+=(--multilayer)
  fi

  if [ -f "$run_dir/lp1.pt" ] && [ -f "$run_dir/lp1_val_probs.npz" ]; then
    echo "[$run_dir] lp1 already finished; skipping"
  else
    uv run python scripts/train.py "${common[@]}" \
      ${device_arg[@]+"${device_arg[@]}"} --phase lp1
  fi

  if [ -f "$run_dir/ft1.pt" ] && [ -f "$run_dir/ft1_val_probs.npz" ]; then
    echo "[$run_dir] ft1 already finished; skipping"
  else
    uv run python scripts/train.py "${common[@]}" \
      ${device_arg[@]+"${device_arg[@]}"} --phase ft1 --keep-tokens 0.5
  fi

  if [ -f "$run_dir/ft2.pt" ] && [ -f "$run_dir/ft2_val_probs.npz" ]; then
    echo "[$run_dir] ft2 already finished; skipping"
  else
    uv run python scripts/train.py "${common[@]}" \
      ${device_arg[@]+"${device_arg[@]}"} --phase ft2 --keep-tokens 1.0
  fi

  if [ -f "$run_dir/ft2_test_probs.npz" ]; then
    echo "[$run_dir] ft2_test_probs.npz already exists; skipping predict.py"
  else
    uv run python scripts/predict.py --run "$run_dir" --checkpoint ft2 \
      --split official --compile ${device_arg[@]+"${device_arg[@]}"}
  fi
}

is_prepared() {
  local d="$1"
  [ -f "$d/crop_rows.json" ] && [ -f "$d/crops.npy" ] \
    && [ -f "$d/matched.npy" ] && [ -f "$d/tubes.npy" ] \
    && [ -f "$d/tube_len.npy" ] && [ -f "$d/tube_rows.npy" ] \
    && [ -f "$d/physics.parquet" ]
}

if [ "$PULL_R2" -eq 1 ]; then
  echo "Pulling saved runs from R2 ($R2_PREFIX) into $RUNS..."
  "$SCRIPT_DIR/r2_sync.sh" pull-runs "$RUNS" "$R2_PREFIX"
fi

if [ "$DOWNLOAD" -eq 1 ]; then
  echo "Downloading LILA dataset into $DATA..."
  "$SCRIPT_DIR/download_lila.sh" --data "$DATA" --jobs "$PREP_WORKERS"
fi

if [ "$STAGE" = "single" ] || [ "$STAGE" = "1" ] || [ "$STAGE" = "all" ]; then
  S0="$RUNS/v7_s0"
  V6="$RUNS/v6"
  mkdir -p "$S0"

  if [ ! -e "$S0/tracks.parquet" ]; then
    if [ -e "$V6/tracks.parquet" ]; then
      ln -sf "$(cd "$V6" && pwd)/tracks.parquet" "$S0/tracks.parquet"
    else
      uv run python scripts/build_tracks.py --data "$DATA" \
        --out "$S0/tracks.parquet" --hdf5-labels --workers "$PREP_WORKERS"
    fi
  fi

  if ! is_prepared "$S0"; then
    if [ -f "$V6/physics.parquet" ]; then
      uv run python scripts/prepare.py --data "$DATA" --run "$S0" \
        --pool "$POOL_SPLIT" --inputs v3 --min-window "$MIN_WINDOW" \
        --crop-rows official-test --workers "$PREP_WORKERS" --no-physics
      cp "$V6/physics.parquet" "$S0/physics.parquet"
    else
      uv run python scripts/prepare.py --data "$DATA" --run "$S0" \
        --pool "$POOL_SPLIT" --inputs v3 --min-window "$MIN_WINDOW" \
        --crop-rows official-test --workers "$PREP_WORKERS"
    fi
  else
    echo "[$S0] inputs already prepared; skipping prepare.py"
  fi

  obj_args=(--objective "$OBJECTIVE")
  if [ "$OBJECTIVE" = "f1" ]; then
    obj_args+=(--no-demote)
  fi

  if [ "$WITH_V6_BASELINE" -eq 1 ] && [ ! -f "$V6/ft2_preds.parquet" ]; then
    echo "Running 1-seed v6 baseline in $V6..."
    mkdir -p "$V6"
    if [ ! -e "$V6/tracks.parquet" ]; then
      ln -sf "$(cd "$S0" && pwd)/tracks.parquet" "$V6/tracks.parquet"
    fi
    if ! is_prepared "$V6"; then
      uv run python scripts/prepare.py --data "$DATA" --run "$V6" \
        --pool "$POOL_SPLIT" --inputs v3 --crop-rows official-test \
        --workers "$PREP_WORKERS" --no-physics
      cp "$S0/physics.parquet" "$V6/physics.parquet"
    fi
    run_seed "$V6" 0 grid
    uv run python scripts/evaluate.py --run "$V6" --checkpoint ft2 \
      --no-physics --tune-on dev --score-dev --score-heldout "${obj_args[@]}"
  fi

  echo "=== Stage 1: training seed 0 ($S0) ==="
  run_seed "$S0" 0 "$POOL"
  eval_args=(
    --run "$S0"
    --checkpoint ft2
    --no-physics
    --tune-on dev
    --score-dev
    "${obj_args[@]}"
  )
  fig_split="cacophony-dev"
  fig_label="v7-s0"
  if [ "$STAGE" = "single" ]; then
    eval_args+=(--score-heldout)
    fig_split="cacophony-heldout"
    fig_label="v7"
  else
    eval_args+=(--no-score-heldout)
  fi
  uv run python scripts/evaluate.py "${eval_args[@]}"
  if [ -f "$V6/ft2_preds.parquet" ]; then
    uv run python scripts/compare.py \
      "$V6/ft2_preds.parquet" "$S0/ft2_preds.parquet" \
      --split "$fig_split" --clips
  fi

  fig1_args=(
    --run "$S0"
    --checkpoint ft2
    --split "$fig_split"
    --run-label "$fig_label"
    --data "$DATA"
  )
  if [ -f "$V6/ft2_preds.parquet" ]; then
    fig1_args+=(--baseline-preds "$V6/ft2_preds.parquet")
  fi
  uv run python scripts/make_figures.py "${fig1_args[@]}"

  if [ "$SYNC_R2" -eq 1 ]; then
    echo "Pushing and verifying Stage 1 models and figures on R2 ($R2_PREFIX)..."
    "$SCRIPT_DIR/r2_sync.sh" push-runs "$RUNS" "$R2_PREFIX"
    "$SCRIPT_DIR/r2_sync.sh" verify-run v7_s0 ft2 "$R2_PREFIX"
    if [ "$STAGE" = "single" ] || [ "$STAGE" = "1" ]; then
      R2_VERIFIED=1
    fi
  fi
fi

if [ "$STAGE" = "2" ] || [ "$STAGE" = "all" ]; then
  S0="$RUNS/v7_s0"
  S1="$RUNS/v7_s1"
  S2="$RUNS/v7_s2"
  ENS="$RUNS/v7_ens"
  V6="$RUNS/v6"

  if [ ! -f "$S0/ft2_test_probs.npz" ]; then
    echo "error: Stage 1 must finish first ($S0/ft2_test_probs.npz missing)" >&2
    exit 1
  fi

  echo "=== Stage 2: symlinking inputs and training seeds 1 & 2 ==="
  link_shared_inputs "$S0" "$S1"
  link_shared_inputs "$S0" "$S2"

  N_GPUS="$(uv run python -c "import torch; print(torch.cuda.device_count())")"
  if [ "$N_GPUS" -ge 2 ]; then
    echo "Detected $N_GPUS CUDA GPUs: running seeds 1 and 2 in parallel"
    run_seed "$S1" 1 "$POOL" "cuda:0" >"$S1/cloud.log" 2>&1 &
    pid1=$!
    run_seed "$S2" 2 "$POOL" "cuda:1" >"$S2/cloud.log" 2>&1 &
    pid2=$!
    rc1=0; wait "$pid1" || rc1=$?
    rc2=0; wait "$pid2" || rc2=$?
    if [ "$rc1" -ne 0 ] || [ "$rc2" -ne 0 ]; then
      echo "error: parallel Stage 2 failed (seed 1 rc=$rc1, seed 2 rc=$rc2)" >&2
      exit 1
    fi
  else
    echo "Detected $N_GPUS CUDA GPU(s): running seeds 1 and 2 sequentially"
    run_seed "$S1" 1 "$POOL"
    run_seed "$S2" 2 "$POOL"
  fi

  obj_args=(--objective "$OBJECTIVE")
  if [ "$OBJECTIVE" = "f1" ]; then
    obj_args+=(--no-demote)
  fi
  uv run python scripts/ensemble.py \
    --runs "$S0" "$S1" "$S2" --checkpoint ft2 --out "$ENS"
  uv run python scripts/evaluate.py --run "$ENS" --checkpoint ft2 \
    --no-physics --tune-on dev --score-dev --score-heldout "${obj_args[@]}"
  if [ -f "$V6/ft2_preds.parquet" ]; then
    uv run python scripts/compare.py \
      "$V6/ft2_preds.parquet" "$ENS/ft2_preds.parquet" \
      --split cacophony-heldout --clips
  fi

  fig2_args=(
    --run "$ENS"
    --checkpoint ft2
    --split cacophony-heldout
    --run-label v7
    --data "$DATA"
  )
  if [ -f "$V6/ft2_preds.parquet" ]; then
    fig2_args+=(--baseline-preds "$V6/ft2_preds.parquet")
  fi
  uv run python scripts/make_figures.py "${fig2_args[@]}"

  if [ "$SYNC_R2" -eq 1 ]; then
    echo "Pushing and verifying Stage 2 models, ensemble, and figures on R2 ($R2_PREFIX)..."
    "$SCRIPT_DIR/r2_sync.sh" push-runs "$RUNS" "$R2_PREFIX"
    "$SCRIPT_DIR/r2_sync.sh" verify-run v7_s0 ft2 --weights-only "$R2_PREFIX"
    "$SCRIPT_DIR/r2_sync.sh" verify-run v7_s1 ft2 --weights-only "$R2_PREFIX"
    "$SCRIPT_DIR/r2_sync.sh" verify-run v7_s2 ft2 --weights-only "$R2_PREFIX"
    "$SCRIPT_DIR/r2_sync.sh" verify-run v7_ens ft2 --ensemble "$R2_PREFIX"
    R2_VERIFIED=1
  fi
fi
