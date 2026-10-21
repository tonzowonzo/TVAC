#!/bin/bash
# Downloads every clip's raw HDF5 into <data>/hdf (about 560 GB). Resumable:
# finished files are skipped and partial ones continue where they stopped.
# Clips that still fail are listed in <data>/hdf/failed.txt.
# Usage: scripts/download_hdf5.sh [data_dir] [parallel]
set -uo pipefail
DATA=${1:-data}
JOBS=${2:-16}
URL=https://storage.googleapis.com/public-datasets-lila/nz-thermal/hdf
mkdir -p "$DATA/hdf"
fetch() {
  local out="$1/hdf/$2.hdf5"
  [ -s "$out" ] && return 0
  curl -sSfL --retry 5 --retry-delay 3 -C - -o "$out.part" "$3/$2.hdf5" \
    && mv "$out.part" "$out"
}
export -f fetch
find "$DATA/full/individual-metadata" -name '*_metadata.json' -printf '%f\n' \
  | sed 's/_metadata\.json$//' \
  | xargs -P "$JOBS" -I{} bash -c 'fetch "$1" "$2" "$3" || echo "$2"' _ "$DATA" {} "$URL" \
  > "$DATA/hdf/failed.txt"
echo "HDF5 files: $(find "$DATA/hdf" -name '*.hdf5' | wc -l); failed: $(wc -l < "$DATA/hdf/failed.txt")"
