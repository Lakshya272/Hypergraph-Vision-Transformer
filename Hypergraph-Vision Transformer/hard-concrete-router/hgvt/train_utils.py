"""
train_utils.py — Training utilities for HgVT.

Contains all the supporting infrastructure that train.py needs:
  - CLI argument parsing
  - Pretty-printing helpers for the startup summary
  - Environment auto-detection (Lightning AI vs local)
  - Dataset path auto-patching
  - Custom PyTorch Lightning callbacks:
      * TrainingStatusCallback  — periodic console status logs
      * ResearchMetricsRecorder — saves CSV + JSON at every validation
  - Signal handling for SSH disconnect resilience

Separated from train.py so the main script stays short and readable.
"""

import os
import sys
import csv
import json
import signal
import argparse
import datetime
import traceback

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback


# ─────────────────────────────────────────────────────────────────────────────
# 1. Pretty-printing helpers
# ─────────────────────────────────────────────────────────────────────────────

def ts():
    """Short HH:MM:SS timestamp for log lines."""
    return datetime.datetime.now().strftime("%H:%M:%S")


def banner(title, width=64):
    """Print a boxed banner, e.g. for section starts."""
    pad = width - 4
    print(f"\n╔{'═' * (width - 2)}╗")
    print(f"║  {title:<{pad}}║")
    print(f"╚{'═' * (width - 2)}╝")


def section(title):
    """Print a section divider with a title."""
    print(f"\n{'─' * 64}")
    print(f"  {title}")
    print(f"{'─' * 64}")


def kv(key, value, indent=4):
    """Print a key-value pair with aligned columns."""
    print(f"{' ' * indent}{key:<28} {value}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Environment auto-detection
# ─────────────────────────────────────────────────────────────────────────────

# Lightning AI uses a specific studio root; local machines use ~/
STUDIO_ROOT = "/teamspace/studios/this_studio"
if os.path.exists(STUDIO_ROOT):
    HOME = STUDIO_ROOT
else:
    HOME = os.path.expanduser("~")

DATA_ROOT = os.path.join(HOME, "imagenet100")
CLS_DICT = os.path.join(DATA_ROOT, "class_dict.json")


def patch_data_paths(cfg, data_dir=None):
    """Auto-patch all data paths in the YAML config to point to the detected DATA_ROOT.

    This means the user never has to manually edit paths in the YAML —
    it just works on both Lightning AI and local environments.
    """
    global DATA_ROOT, CLS_DICT
    if data_dir:
        DATA_ROOT = os.path.abspath(os.path.expanduser(data_dir))
        CLS_DICT = os.path.join(DATA_ROOT, "class_dict.json")

    cfg.data.params.factory_config.params.tar_base = DATA_ROOT + "/"
    for split in ["train", "validation", "test"]:
        if hasattr(cfg.data.params.factory_config.params, split):
            split_cfg = getattr(cfg.data.params.factory_config.params, split)
            if hasattr(split_cfg, 'cls_dict_path'):
                split_cfg.cls_dict_path = CLS_DICT


def verify_dataset():
    """Check that the ImageNet-100 shards exist at DATA_ROOT. Exit with a helpful
    message if they don't.
    """
    if not os.path.exists(DATA_ROOT):
        print(f"\n  ✗ ERROR: Dataset not found at {DATA_ROOT}")
        print(f"    Place your sharded ImageNet-100 at:")
        print(f"      {DATA_ROOT}/train/  (52 .tar shards)")
        print(f"      {DATA_ROOT}/val/    (2 .tar shards)")
        print(f"      {DATA_ROOT}/class_dict.json")
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# 3. CLI argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(description="HgVT Training")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("--logdir", type=str, default="./logs",
                        help="Directory for logs and checkpoints")
    parser.add_argument("--name", type=str, default="hgvt_lt_improved",
                        help="Experiment name")
    parser.add_argument("--gpus", type=int, default=1,
                        help="Number of GPUs")
    parser.add_argument("--precision", type=str, default="bf16-mixed",
                        help="Training precision (32, 16, bf16-mixed)")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="ImageNet-100 shard root containing train/, val/, and class_dict.json")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--seed", type=int, default=21,
                        help="Random seed")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Startup summary printer
# ─────────────────────────────────────────────────────────────────────────────

def print_gpu_info():
    """Print detected GPU name and memory."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            mem = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
            kv(f"GPU {i}", f"{name} ({mem:.1f} GB)")
    else:
        kv("GPU", "CUDA not available")


def print_startup_summary(args, cfg, max_steps):
    """Print the full experiment configuration summary at the start of training.

    This gives a single glanceable view of everything: environment, model
    architecture, training hyperparameters, augmentation, and output paths.
    """
    start_time = datetime.datetime.now()
    banner(f"HgVT-Lt Training — {start_time.strftime('%Y-%m-%d %H:%M')}")

    # ── Environment ──
    section("Environment")
    kv("HOME", HOME)
    kv("DATA_ROOT", DATA_ROOT)
    kv("PyTorch", torch.__version__)
    kv("Lightning", pl.__version__)
    kv("CUDA", torch.version.cuda if torch.cuda.is_available() else "N/A")
    print_gpu_info()
    kv("Precision", args.precision)
    kv("Seed", args.seed)
    kv("Dataset", "✓ found")

    # ── Model ──
    section("Model")
    kv("Module", cfg.model.target.split('.')[-1])
    kv("Network", cfg.model.params.model_config.target.split('.')[-1])
    mcfg = cfg.model.params.model_config.params
    kv("image_size", f"{mcfg.image_size}×{mcfg.image_size}")
    kv("patch_size", mcfg.patch_size)
    kv("hidden_dim", mcfg.hidden_dim)
    kv("num_layers", mcfg.num_layers)
    kv("num_heads", mcfg.num_heads)
    kv("joint_mlp", mcfg.joint_mlp)
    kv("use_xformers", mcfg.use_xformers)
    kv("use_ema", cfg.model.params.use_ema)

    # ── Training ──
    section("Training")
    lr = cfg.model.params.timm_optimizer.lr
    wd = cfg.model.params.timm_optimizer.weight_decay
    batch_size = cfg.data.params.batch_size
    accum = cfg.lightning.trainer.get('accumulate_grad_batches', 1)
    sched_epochs = cfg.model.params.scheduler_config.epochs
    warmup_epochs = cfg.model.params.scheduler_config.warmup_epochs
    cooldown_epochs = cfg.model.params.scheduler_config.cooldown_epochs

    kv("Optimizer", f"AdamW (lr={lr}, wd={wd})")
    kv("Batch size", f"{batch_size} × {accum} accum = {batch_size * accum} global")
    kv("Schedule", f"cosine, {sched_epochs} phys epochs ({sched_epochs * 2} effective)")
    kv("Warmup", f"{warmup_epochs} epochs (lr {cfg.model.params.scheduler_config.warmup_lr})")
    kv("Cooldown", f"{cooldown_epochs} epochs")
    kv("Max steps", f"{max_steps:,}")

    val_interval = cfg.lightning.trainer.get('val_check_interval', 488)
    val_epochs = cfg.lightning.trainer.get('check_val_every_n_epoch', 1)
    if isinstance(val_interval, int):
        kv("Val interval", f"every {val_interval:,} steps")
    else:
        kv("Val interval", f"every {val_epochs} epoch(s)")
    kv("Gradient clip", cfg.lightning.trainer.gradient_clip_val)

    # ── Augmentation ──
    section("Augmentation")
    train_aug = cfg.data.params.async_config.train
    train_tf = cfg.data.params.factory_config.params.train.transforms
    kv("auto_augment", train_tf.auto_augment)
    kv("mixup", train_aug.mixup)
    kv("cutmix", train_aug.cutmix)
    kv("label_smoothing", train_aug.label_smoothing)
    kv("random_erase", f"prob={train_aug.re_prob}, mode={train_aug.re_mode}")
    kv("color_jitter", train_tf.color_jitter)

    # ── Output paths ──
    section("Output")
    log_dir = os.path.join(args.logdir, args.name)
    ckpt_dir = os.path.join(log_dir, "checkpoints")
    kv("Log directory", log_dir)
    kv("Checkpoints", ckpt_dir)
    if args.resume:
        kv("Resuming from", args.resume)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Callback: Training status logger
# ─────────────────────────────────────────────────────────────────────────────

class TrainingStatusCallback(Callback):
    """Prints a clean one-line status summary every N steps to the console,
    and a validation summary after each validation epoch.

    This is the main "heartbeat" that tells you training is alive when
    watching the log file via `tail -f`.
    """

    def __init__(self, every_n_steps=50, max_steps=48800):
        super().__init__()
        self.every_n_steps = every_n_steps
        self.max_steps = max_steps
        self.train_start_time = None
        self.last_printed_step = -1

    def on_train_start(self, trainer, pl_module):
        self.train_start_time = datetime.datetime.now()
        print(f"\n[{ts()}] ▶ Training started")
        print(f"         Max steps: {self.max_steps:,}")
        sys.stdout.flush()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step > 0 and step % self.every_n_steps == 0 and step != self.last_printed_step:
            self.last_printed_step = step
            self._print_status(trainer, step)

    def on_validation_epoch_end(self, trainer, pl_module):
        step = trainer.global_step
        # Pull directly from model meters if available, fallback to callback_metrics
        top1 = None
        ce = None
        if hasattr(pl_module, "top1_m") and hasattr(pl_module.top1_m, "avg"):
            top1 = pl_module.top1_m.avg
        if hasattr(pl_module, "losses_m") and hasattr(pl_module.losses_m, "avg"):
            ce = pl_module.losses_m.avg

        if top1 is None or ce is None:
            metrics = trainer.callback_metrics
            if top1 is None:
                top1 = metrics.get("val/top1", None)
            if ce is None:
                ce = metrics.get("val/ce_loss", None)

        top1_str = f"{top1:.2f}%" if top1 is not None else "N/A"
        ce_str = f"{ce:.4f}" if ce is not None else "N/A"
        print(f"  [{ts()}] ✓ Validation  │  top1: {top1_str}  │  ce_loss: {ce_str}  │  step: {step:,}")
        sys.stdout.flush()

    def on_train_end(self, trainer, pl_module):
        elapsed = datetime.datetime.now() - self.train_start_time if self.train_start_time else "N/A"
        print(f"\n[{ts()}] ■ Training finished — total time: {elapsed}")
        sys.stdout.flush()

    def _print_status(self, trainer, step):
        """Format and print a single status line with step, loss, lr, ETA."""
        elapsed = datetime.datetime.now() - self.train_start_time
        pct = step / self.max_steps * 100
        steps_per_sec = step / max(elapsed.total_seconds(), 1)
        remaining_steps = self.max_steps - step
        eta = datetime.timedelta(seconds=int(remaining_steps / max(steps_per_sec, 1e-6)))

        metrics = trainer.callback_metrics
        ce = metrics.get("ce", metrics.get("train/ce_loss", None))
        lr = metrics.get("lr_abs", None)
        top1 = metrics.get("val/top1", None)

        parts = [f"step: {step:>6,}/{self.max_steps:,} ({pct:5.1f}%)"]
        if ce is not None:
            parts.append(f"ce: {float(ce):.3f}")
        if lr is not None:
            parts.append(f"lr: {float(lr):.2e}")
        if top1 is not None:
            parts.append(f"val/top1: {float(top1):.2f}%")
        parts.append(f"elapsed: {elapsed}")
        parts.append(f"eta: {eta}")

        print(f"  [{ts()}] │ {'  │  '.join(parts)}")
        sys.stdout.flush()


# ─────────────────────────────────────────────────────────────────────────────
# 6. Callback: Research metrics recorder (CSV + JSON)
# ─────────────────────────────────────────────────────────────────────────────

class ResearchMetricsRecorder(Callback):
    """Automatically records training metrics in research-paper-ready formats.

    At every validation epoch, appends a row to:
      - training_curve.csv   (step, epoch, lr, losses, accuracies)
      - experiment_summary.json  (full experiment metadata + best results)

    The JSON file is overwritten each time so it always reflects the latest state.
    """

    CSV_FIELDS = [
        "timestamp", "step", "epoch", "lr",
        "train_ce", "val_ce", "val_top1", "val_top5",
        "elapsed_sec", "gpu_mem_gb",
    ]

    def __init__(self, results_dir, cfg, max_steps, total_params, trainable_params):
        super().__init__()
        self.results_dir = results_dir
        self.cfg = cfg
        self.max_steps = max_steps
        self.total_params = total_params
        self.trainable_params = trainable_params
        self.csv_path = os.path.join(results_dir, "training_curve.csv")
        self.json_path = os.path.join(results_dir, "experiment_summary.json")
        self.train_start = None
        self.best_top1 = 0.0
        self.best_step = 0

        os.makedirs(results_dir, exist_ok=True)

        # Write CSV header if file doesn't exist yet
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.CSV_FIELDS).writeheader()

    def on_train_start(self, trainer, pl_module):
        self.train_start = datetime.datetime.now()

    def on_validation_epoch_end(self, trainer, pl_module):
        step = trainer.global_step
        if step == 0:
            return  # skip sanity check

        # ── Gather metrics from model meters + callback_metrics ──
        top1 = getattr(getattr(pl_module, "top1_m", None), "avg", None)
        top5 = getattr(getattr(pl_module, "top5_m", None), "avg", None)
        val_ce = getattr(getattr(pl_module, "losses_m", None), "avg", None)
        m = trainer.callback_metrics
        train_ce = m.get("ce", m.get("train/ce_loss", None))
        lr = m.get("lr_abs", None)

        # Fallbacks if meters aren't available
        if top1 is None:
            top1 = m.get("val/top1", None)
        if val_ce is None:
            val_ce = m.get("val/ce_loss", None)

        elapsed = (datetime.datetime.now() - self.train_start).total_seconds() if self.train_start else 0
        steps_per_epoch = 488  # at batch=512, repeat_aug=2
        epoch = step / steps_per_epoch

        # GPU memory usage
        gpu_mem = 0.0
        if torch.cuda.is_available():
            gpu_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

        # Track best accuracy
        top1_val = float(top1) if top1 is not None else 0.0
        if top1_val > self.best_top1:
            self.best_top1 = top1_val
            self.best_step = step

        # ── Append row to CSV ──
        row = {
            "timestamp": datetime.datetime.now().isoformat(),
            "step": step,
            "epoch": f"{epoch:.1f}",
            "lr": f"{float(lr):.6e}" if lr is not None else "",
            "train_ce": f"{float(train_ce):.4f}" if train_ce is not None else "",
            "val_ce": f"{float(val_ce):.4f}" if val_ce is not None else "",
            "val_top1": f"{top1_val:.2f}",
            "val_top5": f"{float(top5):.2f}" if top5 is not None else "",
            "elapsed_sec": f"{elapsed:.0f}",
            "gpu_mem_gb": f"{gpu_mem:.1f}",
        }
        with open(self.csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.CSV_FIELDS).writerow(row)

        # ── Overwrite experiment summary JSON ──
        self._write_experiment_summary(step, epoch, top1_val, elapsed, gpu_mem)

        print(f"  [{ts()}] 📊 Metrics saved → {self.csv_path}")
        sys.stdout.flush()

    def _write_experiment_summary(self, step, epoch, top1_val, elapsed, gpu_mem):
        """Write the full experiment metadata + current best results to JSON."""
        mcfg = self.cfg.model.params.model_config.params
        summary = {
            "experiment": "HgVT-Lt Improved (5 structural improvements)",
            "paper": "Fixelle et al., Hypergraph Vision Transformers, CVPR 2025",
            "paper_baseline_top1": 84.36,
            "dataset": "ImageNet-100",
            "model": {
                "name": "HypergraphNetImproved",
                "total_params": self.total_params,
                "trainable_params": self.trainable_params,
                "image_size": int(mcfg.image_size),
                "patch_size": int(mcfg.patch_size),
                "hidden_dim": int(mcfg.hidden_dim),
                "num_layers": int(mcfg.num_layers),
                "num_heads": int(mcfg.num_heads),
                "num_classes": int(mcfg.num_classes),
                "joint_mlp": bool(mcfg.joint_mlp),
                "use_xformers": bool(mcfg.use_xformers),
                "use_ema": bool(self.cfg.model.params.use_ema),
            },
            "improvements": [
                "1. ConvNeXt v2 stem (DWConv + LayerNorm, replaces ViGStem + BatchNorm)",
                "2. 2D Rotary Position Embeddings (replaces static sincos PE)",
                "3. Learned Bilinear Adjacency + MLP gate (replaces cosine similarity)",
                "4. xFormers cross-attention with log-domain bias + Null-KV token",
                "5. 2-level hierarchical edge pooling (8 global queries)",
            ],
            "training": {
                "optimizer": "AdamW",
                "lr": float(self.cfg.model.params.timm_optimizer.lr),
                "weight_decay": float(self.cfg.model.params.timm_optimizer.weight_decay),
                "batch_size_global": int(self.cfg.data.params.batch_size) * int(self.cfg.lightning.trainer.get("accumulate_grad_batches", 1)),
                "scheduler": "cosine",
                "total_epochs_effective": 200,
                "total_epochs_physical": 100,
                "repeat_aug": 2,
                "max_steps": self.max_steps,
                "warmup_epochs": int(self.cfg.model.params.scheduler_config.warmup_epochs),
                "precision": "bf16-mixed",
                "gpu": "NVIDIA A100-SXM4-40GB",
                "seed": 21,
            },
            "augmentation": {
                "auto_augment": str(self.cfg.data.params.factory_config.params.train.transforms.auto_augment),
                "mixup": float(self.cfg.data.params.async_config.train.mixup),
                "cutmix": float(self.cfg.data.params.async_config.train.cutmix),
                "label_smoothing": float(self.cfg.data.params.async_config.train.label_smoothing),
                "random_erase_prob": float(self.cfg.data.params.async_config.train.re_prob),
                "color_jitter": float(self.cfg.data.params.factory_config.params.train.transforms.color_jitter),
            },
            "results": {
                "best_val_top1": self.best_top1,
                "best_step": self.best_step,
                "best_epoch_physical": self.best_step / 488,
                "last_step": step,
                "last_epoch_physical": epoch,
                "last_val_top1": top1_val,
                "total_training_time_sec": elapsed,
                "total_training_time_human": str(datetime.timedelta(seconds=int(elapsed))),
                "peak_gpu_memory_gb": gpu_mem,
            },
        }
        with open(self.json_path, "w") as f:
            json.dump(summary, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Signal handling — survive SSH disconnects
# ─────────────────────────────────────────────────────────────────────────────

def setup_signal_handlers(trainer, ckpt_dir):
    """Register signal handlers so training survives SSH disconnects.

    - SIGHUP (terminal closed / SSH disconnect) → save checkpoint and exit
    - SIGTERM (kill / system shutdown)           → save checkpoint and exit
    """
    def _graceful_shutdown(signum, frame):
        sig_name = signal.Signals(signum).name
        print(f"\n  [{ts()}] ⚠ Received {sig_name} — saving checkpoint and exiting gracefully...")
        sys.stdout.flush()
        try:
            trainer.save_checkpoint(os.path.join(ckpt_dir, "interrupted.ckpt"))
            print(f"  [{ts()}] ✓ Saved interrupted.ckpt")
        except Exception as e:
            print(f"  [{ts()}] ✗ Could not save checkpoint: {e}")
        sys.stdout.flush()
        sys.exit(0)

    if hasattr(signal, 'SIGHUP'):
        signal.signal(signal.SIGHUP, _graceful_shutdown)
    signal.signal(signal.SIGTERM, _graceful_shutdown)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Error handling for training crashes
# ─────────────────────────────────────────────────────────────────────────────

def handle_training_crash(e, trainer, ckpt_dir):
    """Called when trainer.fit() raises an unexpected exception.
    Attempts to save an emergency checkpoint before exiting.
    """
    print(f"\n  [{ts()}] ✗ Training crashed: {type(e).__name__}: {e}")
    traceback.print_exc()
    print(f"\n  [{ts()}]   Attempting emergency checkpoint save...")
    try:
        trainer.save_checkpoint(os.path.join(ckpt_dir, "crash_recovery.ckpt"))
        print(f"  [{ts()}] ✓ Saved crash_recovery.ckpt")
    except Exception:
        print(f"  [{ts()}] ✗ Could not save crash checkpoint")
    sys.exit(1)
