#!/bin/bash
# Stream a Cacophony SFTP dataset drop directly into Cloudflare R2 via rclone
# (zero local scratch disk) or peek at a few sample files locally first.
#
# Usage:
#   scripts/sftp_to_r2.sh peek --host HOST --user USER [--key PATH] \
#       [--port 22] [--remote-path /] [--out /tmp/cacophony_peek] [--count 3]
#   scripts/sftp_to_r2.sh sync --host HOST --user USER [--key PATH] \
#       [--port 22] [--remote-path /] [--dest cacophony_2026] [--transfers 16]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/sftp_to_r2.sh <peek|sync> [OPTIONS]

Subcommands:
  peek   List top-level SFTP directory structure, report total size/count,
         and copy a few sample files locally for Phase 0 schema inspection.
  sync   Stream the remote SFTP directory straight into Cloudflare R2
         (r2:<bucket>/<dest>) using ephemeral rclone env vars (zero local disk).

Options:
  --host HOST          SFTP server hostname or IP (required)
  --user USER          SFTP username (required)
  --key PATH           SSH private key (default: ~/.ssh/cacophony_sftp)
  --port PORT          SFTP port (default: 22)
  --remote-path PATH   Remote directory on SFTP server (default: .)
  --out DIR            Local directory for peek samples (default: /tmp/cacophony_peek)
  --count N            Number of sample files to download in peek (default: 3)
  --dest PREFIX        Destination prefix in R2 bucket (default: cacophony_2026)
  --transfers N        Parallel rclone transfers for sync (default: 16)
  -h, --help           Show this help message and exit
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
  peek|sync) ;;
  *)
    echo "error: unknown subcommand: $CMD (expected peek or sync)" >&2
    usage >&2
    exit 2
    ;;
esac

HOST=""
USER_NAME=""
KEY_FILE="${HOME}/.ssh/cacophony_sftp"
PORT="22"
REMOTE_PATH="."
OUT_DIR="/tmp/cacophony_peek"
COUNT=3
DEST="cacophony_2026"
TRANSFERS=16

while [ "$#" -gt 0 ]; do
  case "$1" in
    --host)
      [ "$#" -ge 2 ] || { echo "error: --host needs a value" >&2; exit 2; }
      HOST="$2"
      shift 2
      ;;
    --user)
      [ "$#" -ge 2 ] || { echo "error: --user needs a value" >&2; exit 2; }
      USER_NAME="$2"
      shift 2
      ;;
    --key)
      [ "$#" -ge 2 ] || { echo "error: --key needs a path" >&2; exit 2; }
      KEY_FILE="$2"
      shift 2
      ;;
    --port)
      [ "$#" -ge 2 ] || { echo "error: --port needs a value" >&2; exit 2; }
      PORT="$2"
      shift 2
      ;;
    --remote-path)
      [ "$#" -ge 2 ] || { echo "error: --remote-path needs a path" >&2; exit 2; }
      REMOTE_PATH="$2"
      shift 2
      ;;
    --out)
      [ "$#" -ge 2 ] || { echo "error: --out needs a path" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --count)
      [ "$#" -ge 2 ] || { echo "error: --count needs an int" >&2; exit 2; }
      COUNT="$2"
      shift 2
      ;;
    --dest)
      [ "$#" -ge 2 ] || { echo "error: --dest needs a prefix" >&2; exit 2; }
      DEST="${2#/}"
      shift 2
      ;;
    --transfers)
      [ "$#" -ge 2 ] || { echo "error: --transfers needs an int" >&2; exit 2; }
      TRANSFERS="$2"
      shift 2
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

[ -n "$HOST" ] || { echo "error: --host is required" >&2; exit 2; }
[ -n "$USER_NAME" ] || { echo "error: --user is required" >&2; exit 2; }
[ -f "$KEY_FILE" ] || { echo "error: SSH key not found: $KEY_FILE" >&2; exit 1; }

if ! command -v rclone >/dev/null 2>&1; then
  echo "error: rclone not found; install rclone (>= 1.59)" >&2
  exit 1
fi

export RCLONE_CONFIG_SRC_TYPE=sftp
export RCLONE_CONFIG_SRC_HOST="$HOST"
export RCLONE_CONFIG_SRC_USER="$USER_NAME"
export RCLONE_CONFIG_SRC_PORT="$PORT"
export RCLONE_CONFIG_SRC_KEY_FILE="$KEY_FILE"

SRC_REMOTE="src:${REMOTE_PATH}"

if [ "$CMD" = "peek" ]; then
  echo "=== Top-level listing: $SRC_REMOTE ==="
  rclone lsf --config /dev/null --max-depth 2 "$SRC_REMOTE" | head -n 40
  echo ""
  echo "=== Selecting up to $COUNT sample files ==="
  mkdir -p "$OUT_DIR"
  sample_list="$(rclone lsf --config /dev/null --files-only --recursive "$SRC_REMOTE" | head -n "$COUNT")"
  if [ -z "$sample_list" ]; then
    echo "no files found under $SRC_REMOTE"
    exit 0
  fi
  while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    echo "  copying $rel -> $OUT_DIR/$rel"
    mkdir -p "$OUT_DIR/$(dirname "$rel")"
    rclone copyto --config /dev/null "${SRC_REMOTE}/${rel}" "${OUT_DIR}/${rel}"
  done <<< "$sample_list"
  echo "Done. Inspect samples with: uv run python scripts/audit_drop.py --hdf-dir $OUT_DIR"
  exit 0
fi

# sync: stream SFTP -> Cloudflare R2
ENV_FILE="${R2_ENV_FILE:-$REPO_ROOT/.env.cloud}"
if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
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

echo "Streaming $SRC_REMOTE -> r2:${R2_BUCKET}/${DEST} (transfers=$TRANSFERS)..."
exec rclone copy \
  --config /dev/null \
  --transfers "$TRANSFERS" \
  --checkers "$TRANSFERS" \
  --s3-upload-concurrency 8 \
  --s3-chunk-size 64M \
  --stats 30s \
  --stats-one-line \
  "$SRC_REMOTE" "r2:${R2_BUCKET}/${DEST}"
