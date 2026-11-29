#!/bin/bash
# Interactive setup wizard for cloud TVAC runs: upgrades rclone if too old,
# prompts for Cloudflare R2 credentials (.env.cloud) and RunPod API key only
# when missing/unauthorized, verifies both, and either launches tmux or arms
# a background auto-shutdown watchdog on an already-running run_cloud_v7.sh.
#
# Usage: scripts/setup_cloud.sh [--runs DIR] [--data DIR] [--no-launch]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

RUNS="runs"
DATA="data"
NO_LAUNCH=0

usage() {
  cat <<'EOF'
Usage: scripts/setup_cloud.sh [OPTIONS]

Interactively configure Cloudflare R2 and RunPod credentials on a pod and
launch (or attach a shutdown watchdog to) run_cloud_v7.sh.

Options:
  --runs DIR    Runs directory (default: runs)
  --data DIR    Data directory (default: data)
  --no-launch   Only configure and verify credentials; do not launch or arm
  -h, --help    Show this help message and exit
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --runs)
      [ "$#" -ge 2 ] || { echo "error: --runs needs a path" >&2; exit 2; }
      RUNS="$2"
      shift 2
      ;;
    --data)
      [ "$#" -ge 2 ] || { echo "error: --data needs a path" >&2; exit 2; }
      DATA="$2"
      shift 2
      ;;
    --no-launch)
      NO_LAUNCH=1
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

cd "$REPO_ROOT"
mkdir -p "$RUNS"

trim() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

# 1. Ensure rclone >= 1.59 (apt's 1.53 lacks Cloudflare R2 provider).
if [ "${R2_SKIP_RCLONE_INSTALL:-0}" -ne 1 ]; then
  need_rclone=1
  if command -v rclone >/dev/null 2>&1; then
    rc_ver="$(rclone --version 2>/dev/null | head -n 1 | sed -n 's/^rclone v\([0-9]*\)\.\([0-9]*\).*/\1.\2/p')"
    rc_maj="${rc_ver%%.*}"
    rc_min="${rc_ver#*.}"
    if [ -n "$rc_maj" ] && [ -n "$rc_min" ] && { [ "$rc_maj" -gt 1 ] || [ "$rc_min" -ge 59 ]; }; then
      need_rclone=0
    fi
  fi
  if [ "$need_rclone" -eq 1 ]; then
    echo "Installing current rclone (>= 1.59)..."
    if [ "$(id -u)" -eq 0 ]; then
      curl -fsSL https://rclone.org/install.sh | bash
    elif command -v sudo >/dev/null 2>&1; then
      curl -fsSL https://rclone.org/install.sh | sudo bash
    else
      echo "error: need root or sudo to upgrade rclone" >&2
      exit 1
    fi
  fi
fi

# 2. Cloudflare R2 credentials (.env.cloud).
ENV_FILE="${R2_ENV_FILE:-$REPO_ROOT/.env.cloud}"
if [ -f "$ENV_FILE" ] && "$SCRIPT_DIR/r2_sync.sh" check >/dev/null 2>&1; then
  echo "[OK] Cloudflare R2 credentials already working ($ENV_FILE)."
else
  echo "Configure Cloudflare R2 (R2 -> Manage R2 API Tokens -> Object Read & Write):"
  verified_r2=0
  for attempt in 1 2 3; do
    read -rp "Paste Cloudflare Account ID: " r2_acct || exit 1
    read -rp "Paste R2 Access Key ID: " r2_key || exit 1
    read -rsp "Paste R2 Secret Access Key (hidden): " r2_sec || exit 1
    echo
    read -rp "R2 Bucket name [tvac]: " r2_bucket || exit 1
    r2_acct="$(trim "$r2_acct")"
    r2_key="$(trim "$r2_key")"
    r2_sec="$(trim "$r2_sec")"
    r2_bucket="$(trim "${r2_bucket:-tvac}")"

    cat > "$ENV_FILE" <<EOF
R2_ACCOUNT_ID=$r2_acct
R2_ACCESS_KEY_ID=$r2_key
R2_SECRET_ACCESS_KEY=$r2_sec
R2_BUCKET=$r2_bucket
EOF
    chmod 600 "$ENV_FILE"

    echo "Testing R2 read and write..."
    if "$SCRIPT_DIR/r2_sync.sh" check; then
      verified_r2=1
      echo "[OK] Cloudflare R2 verified and saved to $ENV_FILE."
      break
    fi
    echo "error: R2 verification failed (attempt $attempt/3); please re-enter." >&2
  done
  [ "$verified_r2" -eq 1 ] || exit 1
fi

# 3. RunPod API key & Pod ID.
POD_ID="${RUNPOD_POD_ID:-}"
if [ -z "$POD_ID" ] && [ -f /etc/rp_environment ]; then
  POD_ID="$(sed -n "s/^export RUNPOD_POD_ID=//p; s/^RUNPOD_POD_ID=//p" /etc/rp_environment | tail -n 1 | tr -d "\"'")"
fi

if command -v runpodctl >/dev/null 2>&1; then
  if env -u RUNPOD_API_KEY runpodctl get pod >/dev/null 2>&1; then
    echo "[OK] runpodctl is already authenticated (pod: ${POD_ID:-unknown})."
  else
    read -rsp "Paste RunPod API Key (All resources, hidden — or Enter to skip auto-shutdown): " rp_key || true
    echo
    rp_key="$(trim "${rp_key:-}")"
    if [ -n "$rp_key" ]; then
      env -u RUNPOD_API_KEY runpodctl config --apiKey "$rp_key" >/dev/null 2>&1 || true
      if ! env -u RUNPOD_API_KEY runpodctl get pod >/dev/null 2>&1; then
        echo "error: runpodctl still unauthorized; check that the key has All resources Read+Write" >&2
        exit 1
      fi
      echo "[OK] runpodctl authenticated (pod: ${POD_ID:-unknown})."
    else
      echo "Skipped RunPod API key; automatic pod shutdown will not run."
    fi
  fi
fi

if [ "$NO_LAUNCH" -eq 1 ]; then
  exit 0
fi

# 4. Launch or arm shutdown watchdog on an existing run_cloud_v7.sh process.
existing_pid="$(pgrep -f "scripts/run_cloud_v7.sh" | head -n 1 || true)"
if [ -n "$existing_pid" ]; then
  read -rp "Detected running run_cloud_v7.sh (PID $existing_pid). Arm background auto-shutdown watchdog for pod ${POD_ID:-unknown}? [Y/n]: " ans || exit 0
  case "${ans:-Y}" in
    [Yy]*|"")
      if [ -z "$POD_ID" ]; then
        echo "error: RUNPOD_POD_ID is not set; cannot arm shutdown watchdog" >&2
        exit 1
      fi
      existing_args="$(ps -p "$existing_pid" -o args= 2>/dev/null || true)"
      watch_stage="$(printf '%s\n' "$existing_args" | sed -n 's/.*--stage[= ]*\([^ ]*\).*/\1/p')"
      [ -n "$watch_stage" ] || watch_stage="single"
      pkill -f "tvac_shutdown_watchdog" >/dev/null 2>&1 || true
      nohup bash -c '
        # tvac_shutdown_watchdog
        set -uo pipefail
        pid="$1"; repo="$2"; runs="$3"; pod="$4"; stage="$5"
        echo "[$(date -Is)] Watchdog waiting for run_cloud_v7.sh PID $pid (stage=$stage, pod=$pod)..."
        while kill -0 "$pid" 2>/dev/null; do sleep 30; done
        echo "[$(date -Is)] Training process finished; syncing and verifying R2..."
        cd "$repo"
        ok=0
        if "$repo/scripts/r2_sync.sh" push-runs "$runs"; then
          case "$stage" in
            2|all)
              if "$repo/scripts/r2_sync.sh" verify-run v7_s1 ft2 --weights-only \
                && "$repo/scripts/r2_sync.sh" verify-run v7_s2 ft2 --weights-only \
                && "$repo/scripts/r2_sync.sh" verify-run v7_ens ft2 --ensemble; then
                ok=1
              fi
              ;;
            *)
              if "$repo/scripts/r2_sync.sh" verify-run v7_s0 ft2; then
                ok=1
              fi
              ;;
          esac
        fi
        if command -v runpodctl >/dev/null 2>&1; then
          if [ "$ok" -eq 1 ]; then
            echo "[$(date -Is)] R2 verified; removing pod $pod..."
            env -u RUNPOD_API_KEY runpodctl remove pod "$pod" || env -u RUNPOD_API_KEY runpodctl stop pod "$pod" || true
          else
            echo "[$(date -Is)] R2 verify failed; stopping pod $pod instead of deleting disk..." >&2
            env -u RUNPOD_API_KEY runpodctl stop pod "$pod" || true
          fi
        fi
      ' _ "$existing_pid" "$REPO_ROOT" "$RUNS" "$POD_ID" "$watch_stage" >"$RUNS/shutdown_watchdog.log" 2>&1 < /dev/null &
      wd_pid=$!
      echo "[OK] Watchdog armed (PID $wd_pid, log: $RUNS/shutdown_watchdog.log). You can safely close your laptop."
      ;;
    *)
      echo "Left existing run untouched."
      ;;
  esac
else
  read -rp "Start TVAC v7 single-model run in tmux session 'tvac' now? [Y/n]: " ans || exit 0
  case "${ans:-Y}" in
    [Yy]*|"")
      if tmux has-session -t tvac 2>/dev/null; then
        echo "error: tmux session 'tvac' already exists; attach with 'tmux attach -t tvac'" >&2
        exit 1
      fi
      tmux new-session -d -s tvac \
        "cd '$REPO_ROOT' && env -u RUNPOD_API_KEY RUNPOD_POD_ID='$POD_ID' '$SCRIPT_DIR/run_cloud_v7.sh' --data '$DATA' --runs '$RUNS' --download --stage single --sync-r2 --terminate-pod"
      echo "[OK] Started in tmux session 'tvac'. Inspect with 'tmux attach -t tvac', or close your laptop."
      ;;
    *)
      echo "Setup complete. Launch anytime with:"
      echo "  tmux new -s tvac"
      echo "  scripts/run_cloud_v7.sh --download --stage single --sync-r2 --terminate-pod"
      ;;
  esac
fi
