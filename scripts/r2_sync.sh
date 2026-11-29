#!/bin/bash
# Syncs TVAC artefacts and datasets with a personal Cloudflare R2 bucket (or any
# S3-compatible bucket) using rclone configured purely via environment variables.
# Does not touch ~/.config/rclone/rclone.conf or any GCP/AWS CLI config.
#
# Usage:
#   scripts/r2_sync.sh check
#   scripts/r2_sync.sh push-runs [local_runs] [remote_prefix]
#   scripts/r2_sync.sh pull-runs [local_runs] [remote_prefix]
#   scripts/r2_sync.sh verify-run <run_name> <checkpoint> [--weights-only|--ensemble] [remote_prefix]
#   scripts/r2_sync.sh push-data <local_dir> <remote_prefix>
#   scripts/r2_sync.sh pull-data <remote_prefix> <local_dir>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/r2_sync.sh <subcommand> [args]

Sync runs or dataset archives with a personal Cloudflare R2 (S3-compatible)
bucket via ephemeral rclone environment variables (--config /dev/null).

Subcommands:
  check
      Verify R2 read and write credentials without syncing runs.
  push-runs [local_runs] [remote_prefix]
      Upload checkpoints, predictions, probs, scores, logs, and parquet tables
      while skipping huge regenerable memmaps (tubes.npy, crops.npy).
      Defaults: local_runs=runs, remote_prefix=runs
  pull-runs [local_runs] [remote_prefix]
      Download saved run artefacts from R2 into local_runs.
      Defaults: local_runs=runs, remote_prefix=runs
  verify-run <run_name> <checkpoint> [--weights-only|--ensemble] [remote_prefix]
      Confirm that expected checkpoints, predictions, scores, and figures
      exist on R2 (used as a safety gate before pod termination).
  push-data <local_dir> <remote_prefix>
      Upload raw dataset files (e.g. new Cacophony clips) to R2.
  pull-data <remote_prefix> <local_dir>
      Download raw dataset files from R2 onto local NVMe.

Environment (or in .env.cloud / $R2_ENV_FILE):
  R2_ACCOUNT_ID          Cloudflare account ID (used if R2_ENDPOINT is unset)
  R2_ENDPOINT            Optional custom S3 endpoint URL
  R2_ACCESS_KEY_ID       R2 S3 API access key ID
  R2_SECRET_ACCESS_KEY   R2 S3 API secret access key
  R2_BUCKET              Bucket name
EOF
}

if [ "$#" -lt 1 ]; then
  usage >&2
  exit 2
fi

case "$1" in
  -h|--help)
    usage
    exit 0
    ;;
esac

CMD="$1"
shift

case "$CMD" in
  check|push-runs|pull-runs|verify-run|push-data|pull-data) ;;
  *)
    echo "error: unknown subcommand: $CMD" >&2
    usage >&2
    exit 2
    ;;
esac

ENV_FILE="${R2_ENV_FILE:-$REPO_ROOT/.env.cloud}"
if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

if ! command -v rclone >/dev/null 2>&1; then
  echo "error: rclone not found; install rclone (e.g. apt install rclone)" >&2
  exit 1
fi

missing=()
[ -n "${R2_ACCESS_KEY_ID:-}" ] || missing+=("R2_ACCESS_KEY_ID")
[ -n "${R2_SECRET_ACCESS_KEY:-}" ] || missing+=("R2_SECRET_ACCESS_KEY")
[ -n "${R2_BUCKET:-}" ] || missing+=("R2_BUCKET")
if [ -z "${R2_ENDPOINT:-}" ] && [ -z "${R2_ACCOUNT_ID:-}" ]; then
  missing+=("R2_ACCOUNT_ID or R2_ENDPOINT")
fi
if [ "${#missing[@]}" -gt 0 ]; then
  echo "error: missing required R2 settings: ${missing[*]}" >&2
  echo "hint: set them in the environment or in $ENV_FILE" >&2
  exit 1
fi

if [ -z "${R2_ENDPOINT:-}" ]; then
  R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
fi

export RCLONE_CONFIG_R2_TYPE=s3
export RCLONE_CONFIG_R2_PROVIDER=Cloudflare
export RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID"
export RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
export RCLONE_CONFIG_R2_ENDPOINT="$R2_ENDPOINT"
export RCLONE_CONFIG_R2_ACL=private
export RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true

case "$CMD" in
  check)
    probe=".r2_check_$$"
    rclone lsf --config /dev/null --max-depth 1 "r2:${R2_BUCKET}" >/dev/null
    printf 'ok\n' | rclone rcat --config /dev/null "r2:${R2_BUCKET}/${probe}"
    rclone deletefile --config /dev/null "r2:${R2_BUCKET}/${probe}"
    echo "verified R2 read/write on r2:${R2_BUCKET}"
    ;;
  push-runs)
    LOCAL_RUNS="${1:-runs}"
    REMOTE_PREFIX="${2:-runs}"
    REMOTE_PREFIX="${REMOTE_PREFIX#/}"
    [ -d "$LOCAL_RUNS" ] || {
      echo "error: local runs directory not found: $LOCAL_RUNS" >&2
      exit 1
    }
    exec rclone copy \
      --config /dev/null \
      --copy-links \
      --exclude "tubes.npy" \
      --exclude "crops.npy" \
      --exclude "*.tmp" \
      --exclude "*.part" \
      --transfers 16 \
      "$LOCAL_RUNS" "r2:${R2_BUCKET}/${REMOTE_PREFIX}"
    ;;
  pull-runs)
    LOCAL_RUNS="${1:-runs}"
    REMOTE_PREFIX="${2:-runs}"
    REMOTE_PREFIX="${REMOTE_PREFIX#/}"
    mkdir -p "$LOCAL_RUNS"
    exec rclone copy \
      --config /dev/null \
      --transfers 16 \
      "r2:${R2_BUCKET}/${REMOTE_PREFIX}" "$LOCAL_RUNS"
    ;;
  verify-run)
    if [ "$#" -lt 2 ]; then
      echo "error: verify-run requires <run_name> <checkpoint> [--weights-only|--ensemble] [remote_prefix]" >&2
      exit 2
    fi
    RUN_NAME="$1"
    CKPT="$2"
    shift 2
    MODE="single"
    REMOTE_PREFIX="runs"
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --weights-only)
          MODE="weights"
          shift
          ;;
        --ensemble)
          MODE="ensemble"
          shift
          ;;
        -*)
          echo "error: unknown flag for verify-run: $1" >&2
          exit 2
          ;;
        *)
          REMOTE_PREFIX="${1#/}"
          shift
          ;;
      esac
    done
    TARGET="r2:${R2_BUCKET}/${REMOTE_PREFIX}/${RUN_NAME}"
    REMOTE_FILES="$(rclone lsf --config /dev/null --files-only --recursive "$TARGET")"
    req=(
      "${CKPT}_val_probs.npz"
      "${CKPT}_test_probs.npz"
    )
    if [ "$MODE" != "ensemble" ]; then
      req+=("${CKPT}.pt")
    fi
    if [ "$MODE" != "weights" ]; then
      req+=(
        "${CKPT}_preds.parquet"
        "${CKPT}_scores.json"
        "figures/metrics_breakdown.json"
        "figures/scoreboard_precision_recall_f1.webp"
      )
    fi
    missing_files=()
    for f in "${req[@]}"; do
      if ! printf '%s\n' "$REMOTE_FILES" | grep -Fxq "$f"; then
        missing_files+=("$f")
      fi
    done
    if [ "${#missing_files[@]}" -gt 0 ]; then
      echo "error: $TARGET is missing uploaded files: ${missing_files[*]}" >&2
      exit 1
    fi
    echo "verified $TARGET ($MODE): ${#req[@]} required files present"
    ;;
  push-data)
    if [ "$#" -ne 2 ]; then
      echo "error: push-data requires <local_dir> <remote_prefix>" >&2
      exit 2
    fi
    LOCAL_DIR="$1"
    REMOTE_PREFIX="${2#/}"
    [ -d "$LOCAL_DIR" ] || {
      echo "error: local data directory not found: $LOCAL_DIR" >&2
      exit 1
    }
    exec rclone copy \
      --config /dev/null \
      --transfers 32 \
      --s3-upload-concurrency 16 \
      --s3-chunk-size 64M \
      "$LOCAL_DIR" "r2:${R2_BUCKET}/${REMOTE_PREFIX}"
    ;;
  pull-data)
    if [ "$#" -ne 2 ]; then
      echo "error: pull-data requires <remote_prefix> <local_dir>" >&2
      exit 2
    fi
    REMOTE_PREFIX="${1#/}"
    LOCAL_DIR="$2"
    mkdir -p "$LOCAL_DIR"
    exec rclone copy \
      --config /dev/null \
      --transfers 32 \
      "r2:${R2_BUCKET}/${REMOTE_PREFIX}" "$LOCAL_DIR"
    ;;
esac
