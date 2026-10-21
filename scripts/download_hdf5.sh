#!/bin/bash
# Downloads every clip's raw HDF5 into data/hdf (about 560 GB). Resumable:
# finished files are skipped, partial ones are retried.
# Usage: scripts/download_hdf5.sh [data_dir] [parallel]
set -euo pipefail
DATA=${1:-data}
JOBS=${2:-16}
URL=https://storage.googleapis.com/public-datasets-lila/nz-thermal/hdf
mkdir -p "$DATA/hdf"
ls "$DATA/full/individual-metadata" | sed -n 's/_metadata\.json$//p' \
  | xargs -P "$JOBS" -I{} sh -c \
    "test -s '$DATA/hdf/{}.hdf5' || (curl -sSfL --retry 5 --retry-delay 3 \
      -o '$DATA/hdf/{}.hdf5.part' '$URL/{}.hdf5' \
      && mv '$DATA/hdf/{}.hdf5.part' '$DATA/hdf/{}.hdf5')"
echo "HDF5 files: $(ls "$DATA/hdf" | grep -c '\.hdf5$')"
