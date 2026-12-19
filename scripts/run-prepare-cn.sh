#!/usr/bin/env bash
# End-to-end China-network-friendly preparation runner for DeepSeek-V4.1-Flash-1214 on 2x DGX Spark.
# Usage:
#   REPO_DIR=~/dsv41-1214 DERISKED=1 nohup bash scripts/run-prepare-cn.sh > ~/dsv41-prepare.log 2>&1 < /dev/null &
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="${HF_VENV:-$HOME/.venv-hf}/bin:$PATH"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_CACHE="${HF_CACHE:-$HOME/.cache/dsv41-hf}"
export HF_HUB_DISABLE_TELEMETRY=1

REPO_DIR="${REPO_DIR:-$HOME/dsv41-1214}"
DERISKED="${DERISKED:-1}"

if [[ "$DERISKED" == "1" ]]; then
  MODEL_REPO="${MODEL_REPO:-Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw}"
  MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw}"
else
  MODEL_REPO="${MODEL_REPO:-Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw}"
  MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw}"
fi

[[ -x "$REPO_DIR/scripts/prepare.sh" ]] || { echo "ERROR: $REPO_DIR/scripts/prepare.sh not found (set REPO_DIR)"; exit 1; }
command -v hf >/dev/null || { echo "ERROR: hf CLI not found; install huggingface_hub in ~/.venv-hf first"; exit 1; }

echo "[$(date '+%F %T')] === Phase 1: Download EXL3 weights ($MODEL_REPO -> $MODEL_DIR) ==="
mkdir -p "$MODEL_DIR"
for attempt in 1 2 3 4 5; do
  echo "[$(date '+%F %T')] hf download attempt $attempt..."
  if hf download "$MODEL_REPO" --local-dir "$MODEL_DIR" --max-workers 8; then
    echo "[$(date '+%F %T')] EXL3 weights ready."
    break
  fi
  [[ "$attempt" -lt 5 ]] || { echo "ERROR: EXL3 download failed after 5 attempts"; exit 1; }
  sleep 15
done

echo "[$(date '+%F %T')] === Phase 2: Download Engram shards 47 & 48 via ModelScope (8x parallel + SHA256) ==="
python3 "$SCRIPT_DIR/dl-engram-modelscope.py"

echo "[$(date '+%F %T')] === Phase 3: Run upstream ./scripts/prepare.sh (Docker build, CX7 sync, Engram pack, Triton AOT) ==="
cd "$REPO_DIR"
for attempt in 1 2 3; do
  echo "[$(date '+%F %T')] prepare.sh attempt $attempt..."
  if ./scripts/prepare.sh; then
    echo "[$(date '+%F %T')] === ALL PREPARATION COMPLETE ==="
    exit 0
  fi
  [[ "$attempt" -lt 3 ]] || { echo "ERROR: prepare.sh failed after 3 attempts"; exit 1; }
  sleep 20
done
