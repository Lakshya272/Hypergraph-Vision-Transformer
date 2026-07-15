"""
train.py — Entry point for HgVT training.

Usage:
    python train.py --config configs/hgvt_ti_lite_improved.yaml \
                    --name hgvt_paper --logdir logs

All boilerplate (callbacks, helpers, signal handling) lives in
hgvt/train_utils.py to keep this file short and readable.
"""

import os
import sys

# Force unbuffered output so logs survive terminal disconnects
os.environ["PYTHONUNBUFFERED"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

import datetime

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from omegaconf import OmegaConf

# Patch torch.load to default weights_only=False in PyTorch 2.6+
# (needed to restore full training state from checkpoints)
try:
    import torch.serialization
    _orig_torch_load = torch.load
    _orig_serialization_load = torch.serialization.load

    def _patched_torch_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return _orig_torch_load(*args, **kwargs)

    torch.load = _patched_torch_load
    torch.serialization.load = _patched_torch_load
except Exception:
    pass

from hgvt.util import instantiate_from_config
from hgvt.train_utils import (
    parse_args,
    patch_data_paths,
    verify_dataset,
    print_startup_summary,
    banner,
    section,
    kv,
    ts,
    TrainingStatusCallback,
    ResearchMetricsRecorder,
    setup_signal_handlers,
    handle_training_crash,
)


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    start_time = datetime.datetime.now()

    # ── Enable TF32 for better float32 performance on modern GPUs ──
    torch.set_float32_matmul_precision('high')

    # ── Seed everything for reproducibility ──
    pl.seed_everything(args.seed)

    # ── Load & patch config ──
    cfg = OmegaConf.load(args.config)
    patch_data_paths(cfg)

    # ── Check dataset exists ──
    verify_dataset()

    # ── Derived values ──
    max_steps = cfg.lightning.trainer.get('max_steps', 48800)

    # ── Print the full startup summary ──
    print_startup_summary(args, cfg, max_steps)

    # ═════════════════════════════════════════════════════════════════════
    # Build model & data
    # ═════════════════════════════════════════════════════════════════════

    section("Initializing")
    print(f"  [{ts()}] Loading data module...")
    sys.stdout.flush()
    data_module = instantiate_from_config(cfg.data)

    print(f"  [{ts()}] Building model...")
    sys.stdout.flush()
    model = instantiate_from_config(cfg.model)

    # ── Param count ──
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    print(f"  [{ts()}] Model built")
    kv("Total params", f"{total_params / 1e6:.2f}M")
    kv("Trainable", f"{trainable_params / 1e6:.2f}M")
    if frozen_params > 0:
        kv("Frozen", f"{frozen_params / 1e6:.2f}M")

    # ═════════════════════════════════════════════════════════════════════
    # Callbacks
    # ═════════════════════════════════════════════════════════════════════

    log_dir = os.path.join(args.logdir, args.name)
    ckpt_dir = os.path.join(log_dir, "checkpoints")
    results_dir = os.path.join(log_dir, "results")

    ckpt_cfg = cfg.lightning.get('modelcheckpoint', {}).get('params', {})
    callbacks = [
        # Periodic checkpoint (saves top-k by val/top1)
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="step-{step:06d}-top1-{val/top1:.2f}",
            save_last=True,
            save_top_k=cfg.model.params.get('save_top_k', 3),
            monitor=cfg.model.params.get('monitor', 'val/top1'),
            mode='max',
            every_n_train_steps=ckpt_cfg.get('every_n_train_steps', 2440),
            verbose=True,
        ),
        # Log learning rate to TensorBoard
        LearningRateMonitor(logging_interval='step'),
        # Console status heartbeat
        TrainingStatusCallback(every_n_steps=50, max_steps=max_steps),
        # CSV + JSON metrics at every validation
        ResearchMetricsRecorder(
            results_dir=results_dir,
            cfg=cfg,
            max_steps=max_steps,
            total_params=total_params,
            trainable_params=trainable_params,
        ),
    ]

    # ═════════════════════════════════════════════════════════════════════
    # Trainer
    # ═════════════════════════════════════════════════════════════════════

    trainer_cfg = OmegaConf.to_container(cfg.lightning.trainer, resolve=True)
    logger = TensorBoardLogger(save_dir=args.logdir, name=args.name, flush_secs=30)

    trainer = pl.Trainer(
        accelerator=trainer_cfg.get('accelerator', 'gpu'),
        devices=args.gpus,
        strategy=trainer_cfg.get('strategy', 'auto'),
        precision=args.precision,
        max_steps=max_steps,
        val_check_interval=trainer_cfg.get('val_check_interval', 488),
        check_val_every_n_epoch=trainer_cfg.get('check_val_every_n_epoch', 1),
        num_sanity_val_steps=trainer_cfg.get('num_sanity_val_steps', 0),
        accumulate_grad_batches=trainer_cfg.get('accumulate_grad_batches', 1),
        gradient_clip_val=trainer_cfg.get('gradient_clip_val', 1.0),
        benchmark=trainer_cfg.get('benchmark', True),
        callbacks=callbacks,
        logger=logger,
        enable_progress_bar=True,
        log_every_n_steps=10,
    )

    # ── Survive SSH disconnects ──
    setup_signal_handlers(trainer, ckpt_dir)

    # ═════════════════════════════════════════════════════════════════════
    # Train!
    # ═════════════════════════════════════════════════════════════════════

    periodic_checkpoint = callbacks[0]  # first callback is ModelCheckpoint
    banner("Starting Training")

    try:
        trainer.fit(model=model, datamodule=data_module, ckpt_path=args.resume)
    except KeyboardInterrupt:
        print(f"\n  [{ts()}] ⚠ KeyboardInterrupt — training stopped by user")
        print(f"  [{ts()}]   Last checkpoint: {periodic_checkpoint.last_model_path}")
        sys.exit(0)
    except Exception as e:
        handle_training_crash(e, trainer, ckpt_dir)

    # ── Done ──
    elapsed = datetime.datetime.now() - start_time
    banner("Training Complete")
    kv("Total time", str(elapsed).split('.')[0])
    kv("Best checkpoint", periodic_checkpoint.best_model_path or "N/A")
    kv("Best val/top1", f"{periodic_checkpoint.best_model_score}" if periodic_checkpoint.best_model_score else "N/A")
    kv("Last checkpoint", periodic_checkpoint.last_model_path or "N/A")
    print()


if __name__ == "__main__":
    main()
