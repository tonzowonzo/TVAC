#!/usr/bin/env bash
# TVAC v8.5 Cloud Orchestrator (1x A100/H100 SXM, auto-sync to R2 + auto-shutdown)
#
# Stage 1: Train V-JEPA 2.1 + Stride-4 Skip Teacher Tracker on non-test CPTVs
# Stage 2: Distill clean JEPA-teacher boxes into 2 ms 5-Frame Temporal CenterNet
#          edge student + export detector.onnx -> push to Cloudflare R2
#
# Usage:
#   nohup bash scripts/run_cloud_v8_5.sh > /workspace/v8_5.log 2>&1 &

set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/TVAC}"
CPTV_DIR="${CPTV_DIR:-/workspace/cptv_archive}"
TEST_TRACKS="${TEST_TRACKS:-/workspace/runs/v8_L/tracks.parquet}"
VJEPA_CKPT="${VJEPA_CKPT:-/workspace/runs/v8_3/v8_L_ft3/ft3.pt}"
OUT_DIR="${OUT_DIR:-/workspace/runs/v8_5_tracker}"
TEACHER_CLIPS="${TEACHER_CLIPS:-50000}"
DISTILL_CLIPS="${DISTILL_CLIPS:-80000}"
NUM_WORKERS="${NUM_WORKERS:-12}"
ENC_BATCH_SIZE="${ENC_BATCH_SIZE:-32}"
SKIP_STAGE1="${SKIP_STAGE1:-0}"
AUTO_TERMINATE="${AUTO_TERMINATE:-1}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR"

# Mirror all stdout/stderr into $OUT_DIR/v8_5.log so R2 always gets the log.
exec > >(tee -a "$OUT_DIR/v8_5.log") 2>&1

if [[ -f /etc/rp_environment ]]; then
  # shellcheck disable=SC1091
  source /etc/rp_environment
fi

if [[ -f .env.cloud ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env.cloud
  set +a
fi

sync_to_r2() {
  echo "[$(date -Is)] Syncing $OUT_DIR to r2:tvac/runs_v8_5_tracker/..."
  bash scripts/r2_sync.sh push-runs "$OUT_DIR" "runs_v8_5_tracker" || true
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

echo "[$(date -Is)] === TVAC v8.5 Auto-Tracker Distillation Start ==="

if ! uv run --no-sync python -c "import onnx" 2>/dev/null; then
  echo "[$(date -Is)] Installing onnx for ONNX export..."
  uv pip install -q onnx
fi

if [[ "$SKIP_STAGE1" != "1" ]]; then
  echo "[$(date -Is)] [1/2] Training V-JEPA 2.1 + Stride-4 Skip Teacher Tracker (${TEACHER_CLIPS} clips)..."
  uv run --no-sync python scripts/train_vjepa_teacher_tracker.py \
    --cptv-dir "$CPTV_DIR" \
    --test-tracks "$TEST_TRACKS" \
    --vjepa-ckpt "$VJEPA_CKPT" \
    --max-clips "$TEACHER_CLIPS" \
    --tubelets-per-clip 4 \
    --channels 64 \
    --epochs 20 \
    --batch-size 128 \
    --enc-batch-size "$ENC_BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --compile \
    --out "$OUT_DIR/teacher_vjepa_skip"
  sync_to_r2
else
  echo "[$(date -Is)] [1/2] SKIP_STAGE1=1 — reusing $OUT_DIR/teacher_vjepa_skip/vjepa_skip_decoder.pt"
fi

echo "[$(date -Is)] [2/2] Distilling 5-Frame Temporal CenterNet student (${DISTILL_CLIPS} clips) + ONNX export..."
uv run --no-sync python scripts/distill_tracker.py \
  --cptv-dir "$CPTV_DIR" \
  --test-tracks "$TEST_TRACKS" \
  --vjepa-ckpt "$VJEPA_CKPT" \
  --teacher-decoder "$OUT_DIR/teacher_vjepa_skip/vjepa_skip_decoder.pt" \
  --max-clips "$DISTILL_CLIPS" \
  --frames-per-clip 3 \
  --fp-frames-per-clip 3 \
  --base 64 \
  --epochs 20 \
  --batch-size 128 \
  --enc-batch-size "$ENC_BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --compile \
  --export-onnx \
  --out "$OUT_DIR/student_centernet_t5"
sync_to_r2

echo "[$(date -Is)] === TVAC v8.5 Complete ==="
