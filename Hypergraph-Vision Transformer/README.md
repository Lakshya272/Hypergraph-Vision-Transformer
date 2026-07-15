# <div align="center"> AdaHgVT Ablations on HgVT-Lt </div>

### <div align="center"> Controlled module ablations on the Hypergraph Vision Transformer <br/> Baseline: [Fixelle, CVPR 2025](https://arxiv.org/abs/2504.08710) </div>

<div align="center">
  <a href="https://arxiv.org/abs/2504.08710"><img src="https://img.shields.io/badge/arXiv-2504.08710-red"></a> &ensp;
  <a href="https://rgendiff.github.io/hgvt2025/"><img src="https://img.shields.io/static/v1?label=Original&message=Project%20Page&color=blue&logo=github-pages"></a> &ensp;
  <a href="https://github.com/RGenDiff/hgvt"><img src="https://img.shields.io/badge/Original-Code-green"></a>
</div>

<br/>

## What is this?

This repo contains **two standalone ablation packages** built on [HgVT](https://github.com/RGenDiff/hgvt) (HgVT-Lt). Each package changes **one** architectural piece relative to a frozen training recipe, so results can be compared fairly.

| Folder | What it adds | Design intent |
|--------|----------------|---------------|
| [`dsss-stem/`](dsss-stem/) | **Decoupled Semantic–Structural Stem (DSSS)** | Separate semantic features (`X_V`) from routing/adjacency features (`X_V_adj`) at the stem, instead of a shared ViGStem channel split |
| [`hard-concrete-router/`](hard-concrete-router/) | **Hard-Concrete subset router** | Replace fixed cosine+sigmoid adjacency with learned per-vertex top-k hard adjacency (STE + Gumbel in train) |

**Primary scoreboard:** ImageNet-100 validation **top-1** under the same protocol as our reimplementation baseline.

**Secondary analysis:** hyperedge structure metrics (HE, ICS, ICD, SIL) from the last-block adjacency and vertex features.

---

## Headline results

All three models used the **same data shards, optim, schedule, augs, and step budget** (ImageNet-100, 160×160, batch 512, AdamW 1e-3, cosine, 48.8k steps, seed 21, single GPU, `bf16-mixed`).

| Model | Val top-1 (best) | Val top-1 (last) | Notes |
|-------|-----------------:|-----------------:|--------|
| **Author baseline (reimpl.)** | **83.13%** | 83.13% | ViGStem + cosine/sigmoid adjacency — bar to beat |
| **DSSS stem** | 81.96% | 81.84% | Stem only; rest of HgVT unchanged |
| **Hard-Concrete router** | 81.49% | 81.45% | Router only; stem remains ViGStem |

**Takeaway:** Neither module alone beat the reimplementation baseline under this frozen recipe. Both lag by about **1.2–1.6 points** top-1.

**Note:** Training `logs/` (checkpoints + curves) are **not** included in this repo to keep it small. Accuracies and structure metrics below are from the completed runs; keep `last.ckpt` elsewhere if you need weights.

---

## Structure metrics (same eval script, 1280 val images)

These measure whether hyperedges look like clean clusters (not a substitute for accuracy).

| Model | HE | ICS | ICD | SIL |
|-------|---:|----:|----:|----:|
| Baseline | 2.93 | 0.555 | 0.229 | **−0.184** |
| DSSS stem | 2.84 | 0.547 | 0.279 | −0.201 |
| Hard-Concrete router | 2.29 | **0.703** | **0.449** | −0.278 |

**How to read this:**

| Metric | Meaning (short) | “Better” usually |
|--------|-----------------|------------------|
| **HE** | Diversity inside a hyperedge | Higher → more varied members |
| **ICS** | How tight members are to the edge center | Higher → tighter clusters |
| **ICD** | How different edge centers are | Higher → more separated edges |
| **SIL** | Overall tight-inside / different-outside score | Higher → cleaner clustering |

**Interpretation of our runs:**

- **DSSS stem:** structure almost like baseline; slight ICD↑; SIL and accuracy both a bit worse → **not a clear edge-structure win alone**.
- **Hard-Concrete router:** much **tighter / more separated** hard clusters (ICS↑ ICD↑ HE↓), but **worse SIL and worse accuracy** → the graph *changes*, but not in a way that helped classification under this protocol.
- **SIL ranking matched accuracy ranking** for these three models: baseline > DSSS > router.

**Note on paper Table 3 (HE≈3.32, ICS≈0.50, ICD≈0.31, SIL≈0.78):** absolute values are **not comparable** to our script yet (extraction / membership definitions differ — our SIL is negative for all three). Use **relative** comparisons within this repo only, unless the metric pipeline is aligned to the paper appendix.

---

## Experiment design (fair protocol)

We froze the “world” of training to match the env-tuned author baseline config (`hgvt_ti_lite_baseline` style):

- **Data:** ImageNet-100 WebDataset tars; `label_key: cls`; `generate_cls: false` (labels inside tars; no `class_dict.json` required for labels)
- **Model size:** L=12, d_f=128, d_a=64, heads=4, 32 primary edges, 6 virtual edges, 12 virtual nodes  
- **Optim:** AdamW (not Apex fused), lr=1e-3, wd=0.05  
- **Schedule:** cosine, 100 physical epochs with `repeat_aug=2` (200 effective), warmup 8, cooldown 6  
- **Batch / steps:** 512 global batch, max_steps 48800  
- **Single GPU**, `compile_model: true`, `use_async: false`, `multinode: false`

Only **module-specific** knobs differ:

| Package | Module knobs |
|---------|----------------|
| DSSS stem | Decoupled stem architecture (no extra loss weights) |
| Hard-Concrete router | `router_k=4`, `lambda_bal=0.1`, temp 1.0→0.1 schedule, `pop_weight=0.1` |

---

## What each package changes

### 1. DSSS stem — [`dsss-stem/`](dsss-stem/)

Replaces **ViGStem** with a **Decoupled Semantic–Structural Stem**:

- Shared spatial encoder: 4× stride-2 Conv–BN–GELU (3→24→48→96→128), 16× downsample  
- **Feature head:** Conv1×1 → LayerNorm → `X_V`  
- **Adjacency head:** dilated depthwise 3×3 → pointwise 1×1 → LayerNorm → L2-norm → `X_V_adj`  

Everything after the stem (blocks, cosine adjacency, pooling, losses) matches baseline.

**Why try it:** semantic features and routing features have different jobs; decoupling them at layer 0 is meant to help (especially a learned router). **Solo result:** small structural shift, **−1.2% top-1** vs baseline.

### 2. Hard-Concrete router — [`hard-concrete-router/`](hard-concrete-router/)

Replaces fixed **A = σ(4 · cosine)** with a **Hard-Concrete / subset-style router**:

- Q/K projections on adjacency features  
- Train: Gumbel noise + top-k + STE  
- Infer: deterministic top-k  
- `k=4` per vertex (chosen so population regularization stays meaningful)  
- Load-balance loss; temperature warmup/anneal  

**Why try it:** fixed cosine adjacency is not learned; a router could adapt connectivity. **Solo result:** strongly discrete clusters, **worse SIL**, **−1.6% top-1**.

---

## What we did *not* claim here

- We did **not** beat the author reimplementation baseline with either solo module.  
- We did **not** package Gate 4 (adaptive edge budget) or full multi-module AdaHgVT in this folder — budget training was unstable (very large losses / ~chance accuracy early).  
- These ablations are **not** the older “5 structural improvements” (ConvNeXt stem / RoPE / bilinear adj / xFormers / hierarchy) experiment that produced ~77% on a different setup.

---

## Repo layout

```text
Hypergraph-Vision Transformer/
├── README.md                          # this file
├── dsss-stem/                         # DSSS stem package (standalone train + ckpt)
│   ├── configs/gate2_stem.yaml        # training config (filename kept from run)
│   ├── train_gate2.py / run_gate2.sh
│   └── hgvt/                          # package code
│       ├── adahgvt/dsss_stem.py
│       ├── network/hypergraph_gate2.py
│       └── gate2_module.py
└── hard-concrete-router/              # Hard-Concrete router package
    ├── configs/gate3_router.yaml
    ├── train_gate3.py / run_gate3.sh
    └── hgvt/
        ├── adahgvt/router.py
        ├── network/hypergraph_gate3.py
        └── gate3_module.py
```

Internal script/config names still say `gate2` / `gate3` so checkpoints and training commands match the original runs. **Top-level folders use descriptive names.**

---

## How to run

### Data

```text
~/imagenet100/
├── train/   00000.tar … 00051.tar
└── val/     00000.tar, 00001.tar
```

Each sample should provide image + integer class (`cls` in the tar). Set `--data_dir` to the root that contains `train/` and `val/`.

### DSSS stem

```bash
cd dsss-stem
pip install -e .
# plus torch, timm, omegaconf, webdataset, pytorch-lightning, etc. as in setup_and_run_gate2.sh
bash run_gate2.sh --data_dir ~/imagenet100
# or:
python train_gate2.py --config configs/gate2_stem.yaml --name dsss_stem --data_dir ~/imagenet100 --gpus 1 --precision bf16-mixed --seed 21
```

### Hard-Concrete router

```bash
cd hard-concrete-router
pip install -e .
bash run_gate3.sh --data_dir ~/imagenet100
# or:
python train_gate3.py --config configs/gate3_router.yaml --name hard_concrete_router --data_dir ~/imagenet100 --gpus 1 --precision bf16-mixed --seed 21
```

### Resume

Point at `logs/.../checkpoints/last.ckpt` with your usual resume flag / script option.

---

## Next steps (research direction)

1. **Primary goal:** beat **83.13%** top-1 under the **same frozen recipe**.  
2. **Most coherent next full train:** **DSSS stem + Hard-Concrete router together** (solo runs never tested the intended pair).  
3. Judge success by **top-1 first**, then re-run the **same** structure-metric script for SIL/ICS/ICD/HE.  
4. Leave adaptive **budget** redesign until accuracy-first path is stable.

---

## Citation (baseline paper)

```bibtex
@InProceedings{Fixelle_2025_CVPR,
    author    = {Fixelle, Joshua},
    title     = {Hypergraph Vision Transformers: Images are More than Nodes, More than Edges},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {9751-9761}
}
```

## Acknowledgements

Built on [RGenDiff/hgvt](https://github.com/RGenDiff/hgvt). Training stack uses [timm](https://github.com/rwightman/pytorch-image-models), [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning), and [WebDataset](https://github.com/webdataset/webdataset).

**License:** follow the original HgVT license (Apache-2.0) unless stated otherwise in each package.
