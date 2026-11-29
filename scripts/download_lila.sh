#!/bin/bash
# Downloads and unpacks the full LILA New Zealand Wildlife Thermal Imaging
# dataset into <data> over anonymous HTTPS (no Google account or gcloud CLI).
# Resumable at every stage: official splits (~1 MB), metadata + MP4s (~36 GB),
# and raw HDF5 clips (~560 GB via scripts/download_hdf5.sh).
#
# Usage:
#   scripts/download_lila.sh [--data DIR] [--jobs N] [--keep-zips] [--skip-space-check]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="https://storage.googleapis.com/public-datasets-lila/nz-thermal"
SPLITS_URL="${BASE_URL}/new-zealand-wildlife-thermal-imaging-splits.zip"
MAIN_URL="${BASE_URL}/new-zealand-wildlife-thermal-imaging.zip"
MIN_FREE_KB=$((650 * 1024 * 1024))

DATA="data"
JOBS=64
KEEP_ZIPS=0
SKIP_SPACE_CHECK=0

usage() {
  cat <<'EOF'
Usage: scripts/download_lila.sh [OPTIONS]

Download the full LILA NZ thermal dataset over anonymous public HTTPS.

Options:
  --data DIR          Target data directory (default: data)
  --jobs N            Parallel HDF5 transfers (default: 64)
  --keep-zips         Keep downloaded zip archives after unpacking
  --skip-space-check  Skip the 650 GiB free-disk check on --data
  -h, --help          Show this help message and exit
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --data)
      [ "$#" -ge 2 ] || { echo "error: --data needs a path" >&2; exit 2; }
      DATA="$2"
      shift 2
      ;;
    --jobs)
      [ "$#" -ge 2 ] || { echo "error: --jobs needs an integer" >&2; exit 2; }
      JOBS="$2"
      shift 2
      ;;
    --keep-zips)
      KEEP_ZIPS=1
      shift
      ;;
    --skip-space-check)
      SKIP_SPACE_CHECK=1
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

case "$JOBS" in
  ''|*[!0-9]*|0)
    echo "error: --jobs must be a positive integer, got '$JOBS'" >&2
    exit 2
    ;;
esac

mkdir -p "$DATA/.tmp"
export TMPDIR="$DATA/.tmp"

if [ "$SKIP_SPACE_CHECK" -eq 0 ]; then
  avail_kb="$(df -Pk "$DATA" | awk 'NR==2 {print $4}')"
  used_kb="$(du -sk "$DATA" | awk '{print $1}')"
  total_kb=$(( ${avail_kb:-0} + ${used_kb:-0} ))
  if [ -n "$avail_kb" ] && [ "$total_kb" -lt "$MIN_FREE_KB" ]; then
    avail_gb=$((avail_kb / 1024 / 1024))
    used_gb=$(( ${used_kb:-0} / 1024 / 1024 ))
    echo "error: ${DATA} has only ${avail_gb} GiB free (+ ${used_gb} GiB already in ${DATA}); need >= 650 GiB total" >&2
    echo "hint: pass --skip-space-check to override" >&2
    exit 1
  fi
fi

# 1. Official train/val/test split (~1 MB).
SPLITS_JSON="$DATA/splits_official/new-zealand-wildlife-thermal-imaging-splits.json"
if [ -s "$SPLITS_JSON" ]; then
  echo "[1/3] Official split already present: $SPLITS_JSON"
else
  echo "[1/3] Downloading official splits..."
  SPLITS_ZIP="$DATA/.tmp/splits.zip"
  curl -fL --retry 5 --retry-delay 3 -C - -o "$SPLITS_ZIP" "$SPLITS_URL"
  mkdir -p "$DATA/splits_official"
  unzip -qo "$SPLITS_ZIP" -d "$DATA/splits_official"
  if [ ! -s "$SPLITS_JSON" ]; then
    echo "error: expected $SPLITS_JSON after unpacking splits zip" >&2
    exit 1
  fi
  if [ "$KEEP_ZIPS" -eq 0 ]; then
    rm -f "$SPLITS_ZIP"
  fi
fi

# 2. Clip metadata + MP4s (~36 GB).
MAIN_JSON="$DATA/full/new-zealand-wildlife-thermal-imaging.json"
META_DIR="$DATA/full/individual-metadata"
VIDEO_DIR="$DATA/full/videos"
have_meta=0
have_videos=0
if [ -d "$META_DIR" ] && [ -n "$(find "$META_DIR" -mindepth 1 -print -quit)" ]; then
  have_meta=1
fi
if [ -d "$VIDEO_DIR" ] && [ -n "$(find "$VIDEO_DIR" -mindepth 1 -print -quit)" ]; then
  have_videos=1
fi

if [ -s "$MAIN_JSON" ] && [ "$have_meta" -eq 1 ] && [ "$have_videos" -eq 1 ]; then
  echo "[2/3] Main metadata and MP4s already present in $DATA/full"
else
  echo "[2/3] Downloading metadata + MP4 archive (~36 GB)..."
  MAIN_ZIP="$DATA/.tmp/lila_main.zip"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -x 16 -s 16 -c -d "$DATA/.tmp" -o lila_main.zip "$MAIN_URL"
  else
    curl -fL --retry 5 --retry-delay 3 -C - -o "$MAIN_ZIP" "$MAIN_URL"
  fi
  echo "[2/3] Unpacking into $DATA/full..."
  mkdir -p "$DATA/full"
  unzip -qo "$MAIN_ZIP" -d "$DATA/full"
  if [ ! -s "$MAIN_JSON" ] || [ ! -d "$META_DIR" ] || [ ! -d "$VIDEO_DIR" ]; then
    echo "error: expected unpacked files under $DATA/full" >&2
    exit 1
  fi
  if [ "$KEEP_ZIPS" -eq 0 ]; then
    rm -f "$MAIN_ZIP"
  fi
fi

# 3. Raw radiometric HDF5 clips (~560 GB).
echo "[3/3] Downloading raw HDF5 clips with $JOBS parallel workers..."
"$SCRIPT_DIR/download_hdf5.sh" "$DATA" "$JOBS"
