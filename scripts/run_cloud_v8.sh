#!/bin/bash
# Resumable, 2-stage Network-Volume-aware orchestrator for TVAC v8 (docs/v8_plan.md).
#
# Stages:
#   prep     Cheap high-CPU pod + 2 TB Network Volume: pull CPTV drop from
#            SFTP (or R2), audit leakage, and run scripts/prepare_cptv.py to
#            build tracks.parquet, physics.parquet, tubes.npy, and crops.npy.
#   train    1x H100 SXM (80 GB) pod: train flagship V-JEPA 2.1 ViT-L (304M,
#            24 blocks + stem, v7 single-layer foveated recipe), run predict.py,
#            and push + verify runs/v8_L on R2.
#   distill  1x H100/A100 pod: dump v8_L teacher logits once over ALL tracks
#            (labelled + unlabelled), distill convnext-atto (T=16, 2.12M Pi)
#            and convnext-nano (T=32, 9.15M server), and push to R2.
#   all      Run prep -> train -> distill in one shot.
#
# Usage: scripts/run_cloud_v8.sh [OPTIONS]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DATA="data/cacophony_2026"
RUNS="runs"
STAGE="train"
SFTP_HOST=""
SFTP_USER=""
SFTP_PORT="2040"
SFTP_KEY="${HOME}/.ssh/cacophony_sftp"
SFTP_REMOTE="files"
SFTP_TRANSFERS=16
PULL_R2_DATA=""
LILA_TRACKS=""
R2_PREFIX="runs_v8"
SYNC_R2=0
PREP_WORKERS=32
TRAIN_WORKERS=10
BATCH_SIZE=16
ACCUMULATE=2
DISTILL_EPOCHS=15
STOP_POD=0
TERMINATE_POD=0
R2_VERIFIED=0

usage() {
  cat <<'EOF'
Usage: scripts/run_cloud_v8.sh [OPTIONS]

Run TVAC v8 (CPTV drop prep -> ViT-L 304M teacher -> convnext-atto &
convnext-nano distillation) resumably on a RunPod pod + Network Volume.

Options:
  --stage {prep,train,distill,all}  Stage to run (default: train)
  --data DIR                        Local CPTV drop dir (default: data/cacophony_2026)
  --runs DIR                        Runs directory (default: runs)
  --sftp-host HOST                  Pull CPTV drop via SFTP in prep stage
  --sftp-user USER                  SFTP username (with --sftp-host)
  --sftp-port PORT                  SFTP port (default: 2040)
  --sftp-key PATH                   SFTP private key (default: ~/.ssh/cacophony_sftp)
  --sftp-remote PATH                Remote SFTP dir (default: files)
  --sftp-transfers N                Parallel SFTP transfers (default: 16)
  --pull-r2-data PREFIX             Alternatively pull CPTV drop from R2 prefix
  --lila-tracks PATH                Optional LILA tracks.parquet for leakage check
  --prep-workers INT                Workers for prepare_cptv.py (default: 32)
  --train-workers INT               DataLoader workers (default: 10)
  --batch-size INT                  Per-step micro-batch size (default: 16)
  --accumulate INT                  Gradient accumulation steps (default: 2)
  --distill-epochs INT              Distillation epochs (default: 15)
  --r2-prefix PREFIX                Remote R2 prefix (default: runs_v8)
  --sync-r2                         Push runs/ to R2 & verify checkpoints
  --stop-pod                        Stop RunPod pod on exit
  --terminate-pod                   Delete RunPod pod after R2 verification (needs --sync-r2)
  -h, --help                        Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --sftp-host) SFTP_HOST="$2"; shift 2 ;;
    --sftp-user) SFTP_USER="$2"; shift 2 ;;
    --sftp-port) SFTP_PORT="$2"; shift 2 ;;
    --sftp-key) SFTP_KEY="$2"; shift 2 ;;
    --sftp-remote) SFTP_REMOTE="$2"; shift 2 ;;
    --sftp-transfers) SFTP_TRANSFERS="$2"; shift 2 ;;
    --pull-r2-data) PULL_R2_DATA="$2"; shift 2 ;;
    --lila-tracks) LILA_TRACKS="$2"; shift 2 ;;
    --prep-workers) PREP_WORKERS="$2"; shift 2 ;;
    --train-workers) TRAIN_WORKERS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --accumulate) ACCUMULATE="$2"; shift 2 ;;
    --distill-epochs) DISTILL_EPOCHS="$2"; shift 2 ;;
    --r2-prefix) R2_PREFIX="$2"; shift 2 ;;
    --sync-r2) SYNC_R2=1; shift ;;
    --stop-pod) STOP_POD=1; shift ;;
    --terminate-pod) TERMINATE_POD=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$STAGE" in
  prep|train|distill|all) ;;
  *) echo "error: --stage must be prep, train, distill, or all" >&2; exit 2 ;;
esac

if [ "$TERMINATE_POD" -eq 1 ] && [ "$SYNC_R2" -ne 1 ]; then
  echo "error: --terminate-pod requires --sync-r2" >&2
  exit 2
fi

cd "$REPO_ROOT"

PARENT_DIR="$(cd "$REPO_ROOT/.." && pwd)"
CACHE_ROOT="${CACHE_ROOT:-$PARENT_DIR}"
mkdir -p "$DATA" "$RUNS" "$CACHE_ROOT/.cache/torch" \
  "$CACHE_ROOT/.cache/inductor" "$CACHE_ROOT/.cache/uv"
export TORCH_HOME="${TORCH_HOME:-$CACHE_ROOT/.cache/torch}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/.cache/inductor}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$CACHE_ROOT/.cache/uv}"

if [ -f /etc/rp_environment ]; then
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    RUNPOD_POD_ID="$(sed -n "s/^export RUNPOD_POD_ID=//p; s/^RUNPOD_POD_ID=//p" /etc/rp_environment | tail -n 1 | tr -d "\"'")"
    export RUNPOD_POD_ID
  fi
  if [ -z "${RUNPOD_API_KEY:-}" ]; then
    RUNPOD_API_KEY="$(sed -n "s/^export RUNPOD_API_KEY=//p; s/^RUNPOD_API_KEY=//p" /etc/rp_environment | tail -n 1 | tr -d "\"'")"
    export RUNPOD_API_KEY
  fi
fi

runpod_rest_key() {
  if [ -n "${RUNPOD_REST_API_KEY:-}" ]; then
    printf '%s' "$RUNPOD_REST_API_KEY"
  elif [ -f /root/.runpod_key ]; then
    tr -d '\r\n ' < /root/.runpod_key
  elif [ -n "${RUNPOD_API_KEY:-}" ]; then
    printf '%s' "$RUNPOD_API_KEY"
  fi
}

stop_pod() {
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    echo "warning: --stop-pod requested, but \$RUNPOD_POD_ID is unavailable" >&2
    return
  fi
  echo "Stopping RunPod pod $RUNPOD_POD_ID..."
  if command -v runpodctl >/dev/null 2>&1; then
    if runpodctl stop pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then
      return
    fi
    if [ -f /root/.runpod/config.toml ] \
       && env -u RUNPOD_API_KEY runpodctl stop pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then
      return
    fi
  fi
  local rest_key
  rest_key="$(runpod_rest_key)"
  if [ -n "$rest_key" ] && command -v curl >/dev/null 2>&1; then
    local code
    code="$(curl -sS -o /tmp/rp_stop.out -w '%{http_code}' -X POST \
      -H "Authorization: Bearer $rest_key" \
      "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" || echo 000)"
    if [ "$code" -ge 200 ] && [ "$code" -lt 300 ]; then
      return
    fi
    code="$(curl -sS -o /tmp/rp_stop.out -w '%{http_code}' -X POST \
      -H "Authorization: Bearer $rest_key" \
      "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/stop" || echo 000)"
    if [ "$code" -ge 200 ] && [ "$code" -lt 300 ]; then
      return
    fi
    echo "error: RunPod stop failed (HTTP $code); stop pod manually!" >&2
  fi
}

terminate_pod() {
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    echo "warning: --terminate-pod requested, but \$RUNPOD_POD_ID is unavailable" >&2
    return
  fi
  echo "Removing RunPod pod $RUNPOD_POD_ID (R2 backup verified)..."
  if command -v runpodctl >/dev/null 2>&1; then
    if runpodctl remove pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then
      return
    fi
    if [ -f /root/.runpod/config.toml ] \
       && env -u RUNPOD_API_KEY runpodctl remove pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then
      return
    fi
  fi
  local rest_key
  rest_key="$(runpod_rest_key)"
  if [ -n "$rest_key" ] && command -v curl >/dev/null 2>&1; then
    local code
    code="$(curl -sS -o /tmp/rp_del.out -w '%{http_code}' -X DELETE \
      -H "Authorization: Bearer $rest_key" \
      "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" || echo 000)"
    if [ "$code" -ge 200 ] && [ "$code" -lt 300 ]; then
      return
    fi
    code="$(curl -sS -o /tmp/rp_del.out -w '%{http_code}' -X DELETE \
      -H "Authorization: Bearer $rest_key" \
      "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" || echo 000)"
    if [ "$code" -ge 200 ] && [ "$code" -lt 300 ]; then
      return
    fi
    echo "warning: RunPod DELETE returned HTTP $code; falling back to stop..." >&2
  fi
  stop_pod
}

cleanup() {
  local rc=$?
  trap - EXIT
  if [ "$rc" -ne 0 ] && [ "$SYNC_R2" -eq 1 ]; then
    echo "Run failed (exit $rc); pushing partial artefacts to R2..." >&2
    "$SCRIPT_DIR/r2_sync.sh" push-runs "$RUNS" "$R2_PREFIX" || true
  fi
  if [ "$rc" -eq 0 ] && [ "$TERMINATE_POD" -eq 1 ] && [ "$R2_VERIFIED" -eq 1 ]; then
    terminate_pod
  elif [ "$STOP_POD" -eq 1 ] || [ "$TERMINATE_POD" -eq 1 ]; then
    stop_pod
  fi
  exit "$rc"
}

if [ "$SYNC_R2" -eq 1 ] || [ "$STOP_POD" -eq 1 ] || [ "$TERMINATE_POD" -eq 1 ]; then
  trap cleanup EXIT
fi

V8L="$RUNS/v8_L"
TEACHER="$RUNS/v8_teacher"
ATTO="$RUNS/v8_student_convnext_atto"
NANO="$RUNS/v8_student_convnext_nano"

if [ "$STAGE" = "prep" ] || [ "$STAGE" = "all" ]; then
  echo "=== Stage prep: fetching CPTV drop & preparing $V8L ==="
  if [ -n "$SFTP_HOST" ] && [ -n "$SFTP_USER" ]; then
    RCLONE_CONFIG_CAC_TYPE=sftp \
    RCLONE_CONFIG_CAC_HOST="$SFTP_HOST" \
    RCLONE_CONFIG_CAC_PORT="$SFTP_PORT" \
    RCLONE_CONFIG_CAC_USER="$SFTP_USER" \
    RCLONE_CONFIG_CAC_KEY_FILE="$SFTP_KEY" \
    rclone copy --config /dev/null --transfers "$SFTP_TRANSFERS" \
      --checkers "$SFTP_TRANSFERS" --stats 30s --stats-one-line \
      "cac:${SFTP_REMOTE}" "$DATA"
  elif [ -n "$PULL_R2_DATA" ]; then
    "$SCRIPT_DIR/r2_sync.sh" pull-data "$PULL_R2_DATA" "$DATA"
  fi

  prep_args=(
    --cptv-dir "$DATA"
    --run "$V8L"
    --min-window 32
    --crop-rows official-test
    --workers "$PREP_WORKERS"
  )
  if [ -f "$DATA/test-tracks.json" ]; then
    prep_args+=(--test-tracks "$DATA/test-tracks.json")
  fi
  if [ -n "$LILA_TRACKS" ] && [ -f "$LILA_TRACKS" ]; then
    prep_args+=(--lila-tracks "$LILA_TRACKS")
  fi
  uv run python scripts/prepare_cptv.py "${prep_args[@]}"
  if [ "$SYNC_R2" -eq 1 ]; then
    "$SCRIPT_DIR/r2_sync.sh" push-runs "$RUNS" "$R2_PREFIX"
    R2_VERIFIED=1
  fi
fi

if [ "$STAGE" = "train" ] || [ "$STAGE" = "all" ]; then
  echo "=== Stage train: V-JEPA 2.1 ViT-L (304M, 24 blocks, v7 single-layer) ==="
  common=(
    --run "$V8L"
    --size large
    --seed 0
    --val none
    --labels hdf5
    --inputs v3
    --loss logit-adjusted
    --trainable-blocks 24
    --layer-decay 0.85
    --train-stem
    --planned-epochs 2
    --physics-token
    --pool foveated
    --batch-size "$BATCH_SIZE"
    --accumulate "$ACCUMULATE"
    --workers "$TRAIN_WORKERS"
    --compile
  )
  if [ ! -f "$V8L/lp1.pt" ]; then
    uv run python scripts/train.py "${common[@]}" --phase lp1
    if [ "$SYNC_R2" -eq 1 ]; then
      "$SCRIPT_DIR/r2_sync.sh" push-runs "$RUNS" "$R2_PREFIX"
    fi
  fi
  if [ ! -f "$V8L/ft1.pt" ]; then
    uv run python scripts/train.py "${common[@]}" --phase ft1 --keep-tokens 0.5
    if [ "$SYNC_R2" -eq 1 ]; then
      "$SCRIPT_DIR/r2_sync.sh" push-runs "$RUNS" "$R2_PREFIX"
    fi
  fi
  if [ ! -f "$V8L/ft2.pt" ]; then
    # Keep 95% of tokens in ft2 to avoid an H100 PyTorch 2.8 FlashAttention
    # bfloat16 backward NaN at full seq_len=3136 while preserving full speed.
    uv run python scripts/train.py "${common[@]}" \
      --phase ft2 --keep-tokens 0.95 --save-every 2000
  fi
  if [ ! -f "$V8L/ft2_test_probs.npz" ]; then
    uv run python scripts/predict.py --run "$V8L" --checkpoint ft2 \
      --split official --compile
  fi
  if [ "$SYNC_R2" -eq 1 ]; then
    "$SCRIPT_DIR/r2_sync.sh" push-runs "$RUNS" "$R2_PREFIX"
    "$SCRIPT_DIR/r2_sync.sh" verify-run v8_L ft2 --weights-only "$R2_PREFIX"
    R2_VERIFIED=1
  fi
fi

if [ "$STAGE" = "distill" ] || [ "$STAGE" = "all" ]; then
  echo "=== Stage distill: caching v8_L teacher logits & distilling Pi + Server students ==="
  if [ ! -f "$TEACHER/teacher_logits.npz" ]; then
    uv run python scripts/dump_teacher_logits.py \
      --runs "$V8L" --checkpoint ft2 --out "$TEACHER" --batch-size 128
  fi
  if [ ! -f "$ATTO/student.pt" ]; then
    uv run python scripts/distill.py \
      --run "$V8L" --teacher "$TEACHER/teacher_logits.npz" \
      --out "$ATTO" --arch convnext-atto --frames 16 \
      --epochs "$DISTILL_EPOCHS" --batch-size 128 --workers "$TRAIN_WORKERS"
  fi
  if [ ! -f "$NANO/student.pt" ]; then
    uv run python scripts/distill.py \
      --run "$V8L" --teacher "$TEACHER/teacher_logits.npz" \
      --out "$NANO" --arch convnext-nano --frames 32 \
      --epochs "$DISTILL_EPOCHS" --batch-size 128 --workers "$TRAIN_WORKERS"
  fi
  if [ "$SYNC_R2" -eq 1 ]; then
    "$SCRIPT_DIR/r2_sync.sh" push-runs "$RUNS" "$R2_PREFIX"
    "$SCRIPT_DIR/r2_sync.sh" verify-run v8_L ft2 --weights-only "$R2_PREFIX"
    R2_VERIFIED=1
  fi
fi
