#!/bin/bash
# setup_and_run_gate2.sh — One-shot setup + training for Gate 2 (DSSS Stem)
#
# Usage:
#   bash setup_and_run_gate2.sh                         # normal run
#   bash setup_and_run_gate2.sh --resume /path/to/ckpt  # resume

set -euo pipefail

echo "═══════════════════════════════════════════════════════"
echo "  Gate 2: B+Stem Setup & Training"
echo "═══════════════════════════════════════════════════════"

# ── Step 1: Kill any old training processes ──
echo "[1/4] Cleaning up old processes..."
pkill -f "python.*train_gate2" || true
sleep 1

# ── Step 2: Install dependencies ──
echo "[2/4] Installing dependencies..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install "numpy<2"
pip install einops omegaconf tensorboard pillow "timm>=0.9" \
    pytorch-lightning webdataset kornia xformers scipy packaging

# ── Step 3: Install the local hgvt package ──
echo "[3/4] Installing hgvt package..."
pip install -e .

# ── Step 4: Launch training ──
echo "[4/4] Launching training..."
chmod +x run_gate2.sh
bash run_gate2.sh "$@"
