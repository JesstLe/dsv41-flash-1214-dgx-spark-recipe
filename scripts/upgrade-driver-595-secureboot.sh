#!/usr/bin/env bash
# Safely upgrade a DGX Spark (Ubuntu 24.04 ARM64 + Secure Boot enabled) to Canonical-signed
# nvidia-driver-595-open (595.112.07) and matching linux-image-nvidia-hwe-24.04 (7.0.0-1027-nvidia).
#
# IMPORTANT: Installing `nvidia-driver-595-open` alone pulls unsigned `nvidia-dkms-595-open`,
# which fails to load under Secure Boot. Explicitly installing
# `linux-modules-nvidia-595-open-nvidia-hwe-24.04` installs the prebuilt Canonical-signed module.
#
# Recommended rollout: stop running GPU containers, run on Worker first -> reboot & verify ->
# then run on Head -> reboot & verify.
set -euo pipefail

echo "=== Pre-check ==="
uname -r
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
mokutil --sb-state 2>/dev/null || true

echo "=== Updating APT metadata ==="
sudo apt-get update

echo "=== Verifying signed prebuilt 595 module availability ==="
LC_ALL=C apt-cache policy linux-image-nvidia-hwe-24.04 linux-modules-nvidia-595-open-nvidia-hwe-24.04 nvidia-driver-595-open

echo "=== Installing signed 595-open driver and HWE kernel ==="
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y \
  linux-image-nvidia-hwe-24.04 \
  linux-modules-nvidia-595-open-nvidia-hwe-24.04 \
  nvidia-driver-595-open

echo "=== Installed 595 packages ==="
dpkg -l | grep -E "nvidia-driver-595-open|linux-modules-nvidia-595-open" | awk '{print $1, $2, $3}'

echo ""
echo "Upgrade complete. Run 'sudo reboot', then verify with 'uname -r && nvidia-smi'."
