#!/bin/bash
# setup_and_run_gate3.sh — One-shot setup + training for Gate 3 (Hard-Concrete Router)
#
# Usage:
#   bash setup_and_run_gate3.sh                         # normal run
#   bash setup_and_run_gate3.sh --resume /path/to/ckpt  # resume

set -euo pipefail

echo "═══════════════════════════════════════════════════════"
echo "  Gate 3: B+Router Setup & Training"
echo "═══════════════════════════════════════════════════════"

echo "[1/4] Cleaning up old processes..."
pkill -f "python.*train_gate3" || true
sleep 1

echo "[2/4] Installing dependencies..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install "numpy<2"
pip install einops omegaconf tensorboard pillow "timm>=0.9" \
    pytorch-lightning webdataset kornia xformers scipy packaging

echo "[3/4] Installing hgvt package..."
pip install -e .

echo "[4/4] Launching training..."
chmod +x run_gate3.sh
bash run_gate3.sh "$@"
