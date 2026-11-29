#!/bin/bash
# Downloads every clip's raw HDF5 into <data>/hdf (about 560 GB). Resumable:
# finished files are skipped and partial ones continue where they stopped.
# Clips that still fail are listed in <data>/hdf/failed.txt and the script
# exits 1; re-run it to retry them.
# Usage: scripts/download_hdf5.sh [data_dir] [parallel]
set -uo pipefail
DATA=${1:-data}
JOBS=${2:-16}
URL=https://storage.googleapis.com/public-datasets-lila/nz-thermal/hdf
META="$DATA/full/individual-metadata"
shopt -s nullglob
files=("$META"/*_metadata.json)
if [ ${#files[@]} -eq 0 ]; then
  echo "no metadata in $META: unpack the LILA metadata first" >&2
  exit 2
fi
mkdir -p "$DATA/hdf"
fetch() {
  local out="$1/hdf/$2.hdf5"
  [ -s "$out" ] && return 0
  curl -sSfL --retry 5 --retry-delay 3 -C - -o "$out.part" "$3/$2.hdf5" \
    && mv "$out.part" "$out"
}
export -f fetch
for f in "${files[@]}"; do
  name=${f##*/}
  echo "${name%_metadata.json}"
done | xargs -P "$JOBS" -I{} bash -c 'fetch "$1" "$2" "$3" || echo "$2"' \
  _ "$DATA" {} "$URL" > "$DATA/hdf/failed.txt"
xargs_status=${PIPESTATUS[1]}
n_failed=$(wc -l < "$DATA/hdf/failed.txt")
n_hdf=$(find "$DATA/hdf" -maxdepth 1 -name '*.hdf5' | wc -l | tr -d ' ')
echo "HDF5 files: $n_hdf; failed: $n_failed"
if [ "$xargs_status" -ne 0 ]; then
  echo "xargs stopped early (status $xargs_status); re-run" >&2
  exit 1
fi
[ "$n_failed" -eq 0 ]
