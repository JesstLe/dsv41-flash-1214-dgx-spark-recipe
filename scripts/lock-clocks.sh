#!/usr/bin/env bash
# Lock matched GPU clocks (0,2200 MHz) on both DGX Sparks before launching TP=2 serving.
# Usage: bash scripts/lock-clocks.sh [user@worker-ip]
set -euo pipefail

WORKER="${1:-}"
MAX_CLK="${MAX_CLK:-2200}"

echo "Locking local GPU clocks to 0,$MAX_CLK..."
sudo nvidia-smi -lgc "0,$MAX_CLK"

if [[ -n "$WORKER" ]]; then
  echo "Locking worker ($WORKER) GPU clocks to 0,$MAX_CLK..."
  ssh -n -o BatchMode=yes "$WORKER" "sudo nvidia-smi -lgc 0,$MAX_CLK"
fi

echo "Current clocks:"
nvidia-smi --query-gpu=name,driver_version,clocks.current.graphics --format=csv,noheader
if [[ -n "$WORKER" ]]; then
  ssh -n -o BatchMode=yes "$WORKER" "nvidia-smi --query-gpu=name,driver_version,clocks.current.graphics --format=csv,noheader"
fi
