#!/bin/bash
# One-shot bootstrapper for a fresh Linux GPU pod (RunPod / Vast.ai).
# Installs missing OS packages (tmux, unzip, curl, aria2, rclone, libgomp1),
# installs uv if needed, syncs the environment + submodule, pre-fetches the
# V-JEPA 2.1 ViT-B checkpoint, runs unit tests, and prints detected CUDA GPUs.
#
# Usage: scripts/bootstrap_cloud.sh [--cache-root DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PARENT_DIR="$(cd "$REPO_ROOT/.." && pwd)"

if [ -w "$PARENT_DIR" ]; then
  CACHE_ROOT="$PARENT_DIR"
else
  CACHE_ROOT="$REPO_ROOT"
fi

usage() {
  cat <<'EOF'
Usage: scripts/bootstrap_cloud.sh [OPTIONS]

Bootstrap a fresh Linux GPU instance for TVAC training.

Options:
  --cache-root DIR  Directory holding .cache/{uv,torch,inductor,tmp}
                    (default: repo parent if writable, else repo root)
  -h, --help        Show this help message and exit
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --cache-root)
      [ "$#" -ge 2 ] || { echo "error: --cache-root needs a path" >&2; exit 2; }
      CACHE_ROOT="$2"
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

cd "$REPO_ROOT"

if command -v apt-get >/dev/null 2>&1; then
  need_pkg=()
  command -v tmux >/dev/null 2>&1 || need_pkg+=("tmux")
  command -v unzip >/dev/null 2>&1 || need_pkg+=("unzip")
  command -v curl >/dev/null 2>&1 || need_pkg+=("curl")
  command -v aria2c >/dev/null 2>&1 || need_pkg+=("aria2")
  if command -v dpkg >/dev/null 2>&1 && ! dpkg -s libgomp1 >/dev/null 2>&1; then
    need_pkg+=("libgomp1")
  fi
  if [ "${#need_pkg[@]}" -gt 0 ]; then
    echo "Installing missing apt packages: ${need_pkg[*]}"
    if [ "$(id -u)" -eq 0 ]; then
      apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${need_pkg[@]}"
    elif command -v sudo >/dev/null 2>&1; then
      sudo apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${need_pkg[@]}"
    else
      echo "warning: cannot install packages without root or sudo: ${need_pkg[*]}" >&2
    fi
  fi
fi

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
  echo "Installing current rclone (>= 1.59 for Cloudflare R2)..."
  if [ "$(id -u)" -eq 0 ]; then
    curl -fsSL https://rclone.org/install.sh | bash
  elif command -v sudo >/dev/null 2>&1; then
    curl -fsSL https://rclone.org/install.sh | sudo bash
  else
    echo "warning: cannot install rclone without root or sudo" >&2
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

mkdir -p "$CACHE_ROOT/.cache/uv" "$CACHE_ROOT/.cache/torch" \
  "$CACHE_ROOT/.cache/inductor" "$CACHE_ROOT/.cache/tmp"
export UV_CACHE_DIR="$CACHE_ROOT/.cache/uv"
export TORCH_HOME="$CACHE_ROOT/.cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/.cache/inductor"
export TMPDIR="$CACHE_ROOT/.cache/tmp"

echo "Initializing git submodules..."
git submodule update --init --recursive

echo "Syncing uv environment..."
uv sync --frozen

echo "Downloading V-JEPA 2.1 ViT-B checkpoint (if not cached)..."
uv run python -c "from tvac.models import vjepa; print('V-JEPA checkpoint:', vjepa.checkpoint_path('base'))"

echo "Running unit tests..."
TVAC_DATA=/nonexistent uv run pytest -q

echo "Checking CUDA devices..."
uv run python -c "
import torch
n = torch.cuda.device_count()
print(f'CUDA devices: {n}')
for i in range(n):
    print(f'  cuda:{i}: {torch.cuda.get_device_name(i)}')
"
