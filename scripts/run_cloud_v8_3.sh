#!/usr/bin/env bash
# TVAC v8.3 Cloud Orchestrator (1x H100 NVL, auto-sync to R2 + auto-shutdown)
#
# Part 1: Patch bw16 crops -> mine rare unlabelled tracks -> v8_L ft3 polish
# Part 2: Train full-archive 0.80M ThermalCenterNet auto-tracker
#
# Usage:
#   nohup bash scripts/run_cloud_v8_3.sh > /workspace/v8_3.log 2>&1 &

set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/TVAC}"
CPTV_DIR="${CPTV_DIR:-/workspace/cptv_archive}"
RUN_V8="${RUN_V8:-/workspace/runs/v8_L}"
OUT_DIR="${OUT_DIR:-/workspace/runs/v8_3}"
RUN_PART1="${RUN_PART1:-1}"
RUN_PART2="${RUN_PART2:-1}"
AUTO_TERMINATE="${AUTO_TERMINATE:-1}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR"

if [[ -f .env.cloud ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env.cloud
  set +a
fi

sync_to_r2() {
  echo "[$(date -Is)] Syncing $OUT_DIR to r2:tvac/runs_v8_3/..."
  bash scripts/r2_sync.sh push "$OUT_DIR" "runs_v8_3" || true
}

terminate_pod() {
  sync_to_r2
  if [[ "$AUTO_TERMINATE" == "1" && -n "${RUNPOD_POD_ID:-}" && -n "${RUNPOD_API_KEY:-}" ]]; then
    echo "[$(date -Is)] Auto-terminating RunPod pod ${RUNPOD_POD_ID}..."
    curl -sS -X POST "https://api.runpod.io/graphql?api_key=${RUNPOD_API_KEY}" \
      -H "Content-Type: application/json" \
      -d "{\"query\":\"mutation { podTerminate(input: {podId: \\\"${RUNPOD_POD_ID}\\\"}) }\"}" \
      || true
  fi
}
trap terminate_pod EXIT

echo "[$(date -Is)] === TVAC v8.3 start (Part1=${RUN_PART1}, Part2=${RUN_PART2}) ==="

if [[ "$RUN_PART1" == "1" ]]; then
  echo "[$(date -Is)] [1/3] Patching bw16 crops in-place..."
  uv run python scripts/patch_bw16_crops.py \
    --tracks "$RUN_V8/tracks.parquet" \
    --crops "$RUN_V8/crops.npy" \
    --physics "$RUN_V8/physics.parquet" \
    --workers 16

  echo "[$(date -Is)] [2/3] Mining rare high-confidence unlabelled tracks (v8.2 Cross-Track)..."
  uv run python scripts/mine_rare_unlabelled.py \
    --teacher-logits "/workspace/runs/v8_teacher/teacher_logits.npz" \
    --tracks "$RUN_V8/tracks.parquet" \
    --physics "$RUN_V8/physics.parquet" \
    --cross-track "/workspace/runs/v8_2_cross_track/model.safetensors" \
    --min-conf 0.85 \
    --max-per-class 4000 \
    --out "$OUT_DIR/rare_pseudo_labels.parquet"

  echo "[$(date -Is)] [3/3] Running clean-bw16 v8_L ft3 polish (activation checkpointing ON)..."
  uv run python scripts/train.py \
    --run "$RUN_V8" \
    --phase ft3 \
    --init "$RUN_V8/ft2.pt" \
    --epochs 4 \
    --lr 1e-5 \
    --batch-size 32 \
    --keep-tokens 0.95 \
    --compile \
    --out "$OUT_DIR/v8_L_ft3"
  sync_to_r2
fi

if [[ "$RUN_PART2" == "1" ]]; then
  echo "[$(date -Is)] [Part 2] Training full-archive 0.80M ThermalCenterNet auto-tracker..."
  uv run python scripts/train_detector_v8_3.py \
    --cptv-dir "$CPTV_DIR" \
    --test-tracks "$RUN_V8/tracks.parquet" \
    --max-train-clips 260000 \
    --frames-per-clip 2 \
    --fp-frames-per-clip 3 \
    --base 64 \
    --epochs 15 \
    --batch-size 128 \
    --workers 16 \
    --out "$OUT_DIR/detector_v8_3"
  sync_to_r2
fi

echo "[$(date -Is)] === TVAC v8.3 complete ==="
