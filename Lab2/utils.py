"""
utils.py — Shared utility functions used across all experiment steps.

Covers:
  ✔ Reproducibility  : set_seed()
  ✔ Logging          : setup_logging(), get_logger()
  ✔ Checkpointing    : save_checkpoint(), load_checkpoint()
  ✔ Visualisation    : plot_training_curves(), plot_confusion_matrix()
  ✔ Model inspection : count_parameters()
  ✔ Early stopping   : EarlyStopping class
"""

import os
import random
import logging
import json
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")           # Non-interactive backend — safe for servers/notebooks
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
import seaborn as sns


# =============================================================================
# REPRODUCIBILITY  ← Reproducibility Rule #1
# =============================================================================

def set_seed(seed: int, deterministic: bool = True, benchmark: bool = False) -> None:
    """
    Lock down ALL sources of randomness so every run is identical.

    Sources we control:
      1. Python's built-in random module
      2. NumPy's random state
      3. PyTorch CPU random state
      4. PyTorch CUDA random state (all GPUs)
      5. CuDNN deterministic mode
      6. PYTHONHASHSEED environment variable (affects dict ordering etc.)

    Args:
        seed        : Integer seed value (42 is a common choice — no special magic,
                      just convention; what matters is consistency across runs).
        deterministic: Forces CUDA to use deterministic algorithms.
                       Trades a small speed cost for full reproducibility.
        benchmark   : If True, CuDNN auto-selects fastest conv algorithm per input shape.
                      Must be False for reproducibility (algorithm choice can vary).
    """
    # 1. Python stdlib
    random.seed(seed)

    # 2. NumPy
    np.random.seed(seed)

    # 3. PyTorch CPU
    torch.manual_seed(seed)

    # 4. PyTorch CUDA (sets seed on ALL available GPUs)
    torch.cuda.manual_seed_all(seed)

    # 5. CuDNN behaviour
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark     = benchmark

    # 6. OS-level hash randomisation (Python 3.3+)
    os.environ["PYTHONHASHSEED"] = str(seed)

    print(f"[Seed] All random seeds set to {seed}  |  deterministic={deterministic}")


# =============================================================================
# LOGGING  ← Reproducibility Rule #4
# =============================================================================

def setup_logging(log_dir: str, experiment_name: str) -> logging.Logger:
    """
    Configure a logger that writes to BOTH the console and a timestamped log file.
    Every experiment produces its own .log file for post-hoc analysis.

    Args:
        log_dir         : Directory where .log files are saved.
        experiment_name : Used as the logger name AND the filename prefix.

    Returns:
        A configured logging.Logger instance.
    """
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = os.path.join(log_dir, f"{experiment_name}_{timestamp}.log")

    logger = logging.getLogger(experiment_name)
    logger.setLevel(logging.DEBUG)

    # Prevent duplicate handlers if function is called multiple times
    if logger.hasHandlers():
        logger.handlers.clear()

    fmt = logging.Formatter(
        fmt   = "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt = "%H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.info(f"Logging initialised  →  {log_path}")
    return logger


def get_logger(name: str) -> logging.Logger:
    """Retrieve an existing logger by name (avoids creating duplicates)."""
    return logging.getLogger(name)


# =============================================================================
# CHECKPOINTING  ← Reproducibility Rule #8
# =============================================================================

def save_checkpoint(
    model      : nn.Module,
    optimizer  : torch.optim.Optimizer,
    epoch      : int,
    metrics    : Dict,
    path       : str,
    config_dict: Optional[Dict] = None,
) -> None:
    """
    Save a complete training snapshot.

    What we save:
      - model state_dict        : learnable parameters
      - optimizer state_dict    : momentum buffers, adaptive LR state, etc.
      - epoch                   : so we can resume from exact point
      - metrics                 : train/val loss & accuracy at save time
      - config                  : hyperparameters used (human-readable audit trail)

    Why save the optimizer too?
      Without it, resuming training resets momentum → first few epochs after
      resume behave differently than a continuous run.

    Args:
        path: Full path including filename, e.g. "./checkpoints/baseline_best.pt"
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "epoch"           : epoch,
        "model_state_dict": model.state_dict(),
        "optim_state_dict": optimizer.state_dict(),
        "metrics"         : metrics,
        "config"          : config_dict or {},
        "timestamp"       : datetime.now().isoformat(),
    }
    torch.save(checkpoint, path)
    print(f"  [Checkpoint] Saved → {path}  (epoch {epoch})")


def load_checkpoint(
    model    : nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    path     : str,
    device   : torch.device,
) -> Dict:
    """
    Restore model (and optionally optimizer) from a saved checkpoint.

    Args:
        optimizer : Pass None if you only want to load model weights (e.g., inference).
        device    : Map tensors to the correct device after loading.

    Returns:
        The full checkpoint dict (contains epoch, metrics, config, etc.).
    """
    print(f"  [Checkpoint] Loading → {path}")
    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optim_state_dict"])

    print(f"  [Checkpoint] Restored from epoch {checkpoint['epoch']}")
    return checkpoint


# =============================================================================
# MODEL INSPECTION
# =============================================================================

def count_parameters(model: nn.Module) -> int:
    """
    Count trainable parameters — a quick proxy for model capacity.
    More params ≈ more expressive ≈ more prone to overfitting if not regularised.
    """
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [Model] Total params: {total:,}  |  Trainable: {trainable:,}")
    return trainable


# =============================================================================
# VISUALISATION
# =============================================================================

def plot_training_curves(
    history   : Dict[str, List[float]],
    title     : str,
    save_path : str,
) -> None:
    """
    Plot loss and accuracy curves side-by-side for a single experiment.
    Saved as PNG — attach to your report / notebook.

    Args:
        history  : Dict with keys "train_loss", "val_loss",
                   "train_acc", "val_acc" (lists of per-epoch values).
        title    : Figure title (e.g. "Step 2 — Baseline").
        save_path: Where to save the PNG.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # — Loss —
    axes[0].plot(epochs, history["train_loss"], label="Train Loss",  color="#2196F3", lw=2)
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss",    color="#F44336", lw=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Loss Curves")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # — Accuracy —
    axes[1].plot(epochs, history["train_acc"], label="Train Acc",  color="#2196F3", lw=2)
    axes[1].plot(epochs, history["val_acc"],   label="Val Acc",    color="#F44336", lw=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy Curves")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] Saved → {save_path}")


def plot_all_steps_comparison(
    histories : Dict[str, Dict],
    save_path : str,
) -> None:
    """
    Side-by-side accuracy comparison across ALL four golden-rule steps.
    Makes the progression from underfitting → overfitting → regularised crystal clear.

    Args:
        histories : { "Step Name": history_dict, ... }
    """
    n = len(histories)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    colours = {"train_acc": "#2196F3", "val_acc": "#F44336"}

    for ax, (name, hist) in zip(axes, histories.items()):
        epochs = range(1, len(hist["train_acc"]) + 1)
        ax.plot(epochs, hist["train_acc"], label="Train", color=colours["train_acc"], lw=2)
        ax.plot(epochs, hist["val_acc"],   label="Val",   color=colours["val_acc"],   lw=2)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle("Golden Rules — All Steps Accuracy Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] Comparison saved → {save_path}")


def plot_confusion_matrix(
    y_true   : List[int],
    y_pred   : List[int],
    classes  : tuple,
    title    : str,
    save_path: str,
) -> None:
    """
    Normalised confusion matrix — reveals WHICH classes the model confuses most.
    This is far more informative than a single accuracy number.
    """
    cm = confusion_matrix(y_true, y_pred, normalize="true")

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=classes, yticklabels=classes, ax=ax
    )
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True",      fontsize=11)
    ax.set_title(title,        fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] Confusion matrix → {save_path}")


# =============================================================================
# RESULTS SAVING  ← Reproducibility Rule #4
# =============================================================================

def save_results(results: Dict, path: str) -> None:
    """
    Persist numerical results as JSON so they can be programmatically
    compared across runs without re-reading logs.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # Convert numpy types to native Python for JSON serialisation
    def _convert(obj):
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        return obj

    clean = {k: _convert(v) for k, v in results.items()}
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)
    print(f"  [Results] Saved → {path}")


# =============================================================================
# EARLY STOPPING
# =============================================================================

class EarlyStopping:
    """
    Stops training when validation loss has not improved for `patience` epochs.

    Why early stopping instead of just training for N epochs?
      - Saves compute on runs that clearly won't improve.
      - Acts as implicit regularisation: prevents the model from memorising noise
        in later training epochs.
      - The checkpoint at the BEST epoch is kept (not the final, potentially worse one).

    Usage:
        stopper = EarlyStopping(patience=20, min_delta=0.0)
        for epoch in range(max_epochs):
            val_loss = evaluate(...)
            if stopper(val_loss, model, optimizer, epoch, checkpoint_path):
                print("Early stop triggered")
                break
        stopper.restore_best(model, optimizer, device)
    """

    def __init__(self, patience: int = 20, min_delta: float = 0.0):
        """
        Args:
            patience : Epochs to wait without improvement before stopping.
            min_delta: Minimum change that counts as an improvement.
        """
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_loss  = float("inf")
        self.best_state = None          # Saved in RAM — avoids disk I/O overhead

    def __call__(
        self,
        val_loss : float,
        model    : nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch    : int,
    ) -> bool:
        """
        Returns True when training should stop.
        Internally saves the best model state when a new best is found.
        """
        if val_loss < self.best_loss - self.min_delta:
            # New best → save state and reset counter
            self.best_loss  = val_loss
            self.counter    = 0
            self.best_state = {
                "epoch"           : epoch,
                "model_state_dict": {k: v.clone() for k, v in model.state_dict().items()},
                "optim_state_dict": optimizer.state_dict(),
            }
        else:
            self.counter += 1

        return self.counter >= self.patience

    def restore_best(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
        """
        Load the best checkpoint back into model & optimizer.
        Returns the epoch number of the best checkpoint.
        """
        if self.best_state is None:
            print("  [EarlyStopping] No checkpoint saved yet.")
            return 0
        model.load_state_dict(self.best_state["model_state_dict"])
        optimizer.load_state_dict(self.best_state["optim_state_dict"])
        print(f"  [EarlyStopping] Restored best model from epoch {self.best_state['epoch']}")
        return self.best_state["epoch"]
