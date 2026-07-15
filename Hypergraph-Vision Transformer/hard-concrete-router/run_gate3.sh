#!/bin/bash
# run_gate3.sh — Launch Gate 3 (Hard-Concrete Router) training
#
# Usage:
#   bash run_gate3.sh                          # normal run
#   bash run_gate3.sh --resume /path/to/ckpt   # resume from checkpoint
#

set -euo pipefail

# ── Environment variables ──
export PYTHONUNBUFFERED=1
export NORMALIZE_QK=True
export USE_XFORMERS=False
export ATTN_PRECISION=fp32
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Fix NCCL version mismatch
SITE_PACKAGES=$(python -c "import site; print(site.getsitepackages()[0])" 2>/dev/null || true)
if [[ -n "$SITE_PACKAGES" && -d "$SITE_PACKAGES/nvidia/nccl/lib" ]]; then
    export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
fi

LOGDIR="./logs/gate3_router"
mkdir -p "$LOGDIR"
LOGFILE="$LOGDIR/train_$(date +%Y%m%d_%H%M%S).log"

echo "═══════════════════════════════════════════════════════"
echo "  Gate 3: B+Router — Hard-Concrete Router"
echo "  Log file: $LOGFILE"
echo "  To monitor after disconnect: tail -f $LOGFILE"
echo "═══════════════════════════════════════════════════════"

nohup python -u train_gate3.py \
    --config configs/gate3_router.yaml \
    --logdir ./logs \
    --name gate3_router \
    --gpus 1 \
    --precision bf16-mixed \
    --seed 21 \
    "$@" \
    2>&1 | tee "$LOGFILE" &

TRAIN_PID=$!
echo ""
echo "  Training PID: $TRAIN_PID"
echo "  To stop training: kill $TRAIN_PID"
echo "  To follow logs:   tail -f $LOGFILE"
echo ""

wait $TRAIN_PID 2>/dev/null || true
