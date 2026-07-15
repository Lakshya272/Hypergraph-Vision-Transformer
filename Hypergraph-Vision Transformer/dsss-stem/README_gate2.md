# DSSS stem — Decoupled Semantic–Structural Stem

Package folder: `dsss-stem/` (standalone ablation on HgVT-Lt).

## Overview

This package replaces the vanilla ViGStem (shared Conv stem) with a **Decoupled Semantic–Structural Stem** (DSSS) that produces separate feature and adjacency representations from layer 0.

### What changes
- The stem produces `X_V` (semantic features via Conv1x1 + LayerNorm) and `X_V_adj` (routing features via DepthwiseConv3x3 + PointwiseConv1x1 + LayerNorm + L2-norm) from a shared Conv encoder
- Shared encoder: 4 × Conv3x3-BN-GELU stride-2 layers (3→24→48→96→128), matches patch_size=16 downsampling

### What stays the same
- All HyperGraphBlock internals (adjacency, attention, FFN) — identical to baseline
- Training losses, augmentation, hyperparameters — identical to baseline

## Files

```
hgvt/adahgvt/__init__.py             — package init
hgvt/adahgvt/dsss_stem.py            — DSSS stem module
hgvt/network/hypergraph_gate2.py      — HgVTNetGate2 (swaps stem)
hgvt/gate2_module.py                  — Lightning module
configs/gate2_stem.yaml               — full config
train_gate2.py                        — training entry point
```

## Run Commands

```bash
python train_gate2.py \
  --config configs/gate2_stem.yaml \
  --name gate2_stem \
  --logdir results/ \
  --data_dir /path/to/imagenet100 \
  --precision bf16-mixed \
  --gpus 1
```

## Architecture Details

- **Shared encoder**: 4 Conv3x3 stride-2 stages (3→24→48→96→128)
- **Feature head**: Conv1x1(128→128) → LayerNorm
- **Adjacency head**: DepthwiseConv3x3(128, dil=2) → PointwiseConv1x1(128→64) → LayerNorm → L2-norm
- **Why pointwise conv matters**: Pure depthwise conv can't mix channels, leading to degenerate cosine similarity signal
- **Output shapes**: X_V [B, 100, 128], X_V_adj [B, 100, 64] — same as baseline after stem
