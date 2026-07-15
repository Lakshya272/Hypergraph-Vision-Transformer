# Hard-Concrete router — learned subset adjacency

Package folder: `hard-concrete-router/` (standalone ablation on HgVT-Lt).

## Overview

This package replaces the fixed cosine-similarity adjacency formula (`A = σ(4·cos(V_adj, E_adj))`) with a **learned Hard-Concrete router** that produces per-vertex top-K binary connectivity via straight-through estimation.

### What changes
- Adjacency is computed by a shared `HardConcreteRouter` (Q/K projections + Gumbel noise + top-K + STE)
- Each vertex connects to its top-4 edges (learned, not fixed)
- Temperature annealing from 1.0 → 0.1 (epoch 61-120)
- Load balance loss added to encourage uniform edge utilization

### What stays the same
- Stem, attention layers (MHEAgg, MHEDist), FFN, pooling — all identical to baseline
- Hadamard (multiplicative) masking in attention — no NaN risk from additive masking
- Null token semantics via baseline `torch.zeros` column — correct behavior preserved

### Bug fixes applied
- **k_per_vertex=4** (not 8): With k=8 and 38 edges, avg col sum=23.6, making `pop_level[0]=20.7` trivially exceeded → zero gradient from pop loss. k=4 gives avg col sum≈11.8, keeping pop loss meaningful.
- **pop_weight=0.1** (not 1.0): Even with k=4, the pop loss scale is larger per-edge. Reduced weight prevents dominance.

## Files

```
hgvt/adahgvt/__init__.py             — package init
hgvt/adahgvt/router.py               — HardConcreteRouter (k=4 fix)
hgvt/network/hypergraph_gate3.py      — HgVTNetGate3 + HyperGraphBlockGate3
hgvt/gate3_module.py                  — Lightning module with temp schedule
configs/gate3_router.yaml             — full config
train_gate3.py                        — training entry point
```

## Run Commands

```bash
python train_gate3.py \
  --config configs/gate3_router.yaml \
  --name gate3_router \
  --logdir results/ \
  --data_dir /path/to/imagenet100 \
  --precision bf16-mixed \
  --gpus 1
```

## Architecture Details

- **Router**: Q=Linear(d_a→d_a), K=Linear(d_a→d_a), logits = (Q·K^T)/√d_a
- **Training**: Gumbel noise + top-4 selection + STE for gradient flow
- **Inference**: deterministic top-4 (no noise)
- **Temperature**: 1.0 (epochs 0-60) → linear anneal to 0.1 (epochs 61-120) → 0.1 (120+)
- **Hierarchy mask**: Virtual hyperedges never connect to image vertices (ae_mask preserved)
- **Balance loss**: Switch Transformer style — N_E × Σ(f_j · P_j) where f_j=fraction routed, P_j=mean prob
