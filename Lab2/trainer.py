"""
trainer.py — Reusable training & evaluation engine.

The Trainer class encapsulates the full training loop so that
main.py can stay declarative:
    "Train this model with these settings for N epochs."

Responsibilities:
  • train_epoch() — one forward + backward pass over the training set
  • evaluate()    — one forward pass over val/test set (no gradients)
  • fit()         — run train_epoch + evaluate for N epochs,
                    with LR scheduling, early stopping, and checkpointing

Why a Trainer class instead of loose functions?
  The state (history, best loss, current epoch) is naturally object-level.
  This also makes it easy to subclass for different training strategies
  (e.g., GAN training, contrastive learning) without rewriting shared logic.
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm   # Progress bars — human-readable training status

from utils import EarlyStopping, save_checkpoint


class Trainer:
    """
    Generic trainer for image classification with CrossEntropyLoss.

    Supports:
      ✔ Automatic device handling (CPU / CUDA)
      ✔ Per-epoch logging (loss + accuracy)
      ✔ Learning rate scheduling (ReduceLROnPlateau on val loss)
      ✔ Early stopping with best-model restore
      ✔ Checkpoint saving (best model + every N epochs)
      ✔ Training history for later plotting

    Usage:
        trainer = Trainer(model, optimizer, scheduler, config, device, experiment_name)
        history = trainer.fit(train_loader, val_loader, num_epochs=50)
        test_acc = trainer.evaluate(test_loader)["accuracy"]
    """

    def __init__(
        self,
        model           : nn.Module,
        optimizer       : torch.optim.Optimizer,
        scheduler       : Optional[torch.optim.lr_scheduler._LRScheduler],
        device          : torch.device,
        experiment_name : str,
        checkpoint_dir  : str  = "./checkpoints",
        early_stop_patience: int = 0,          # 0 = disabled
    ):
        """
        Args:
            model               : The neural network to train.
            optimizer           : Optimiser (Adam, AdamW, SGD, …).
            scheduler           : LR scheduler or None.
            device              : Where computation runs.
            experiment_name     : Used for checkpoint naming and log prefixes.
            checkpoint_dir      : Directory to save .pt checkpoints.
            early_stop_patience : Stop if val_loss doesn't improve for N epochs.
                                  0 disables early stopping.
        """
        self.model            = model
        self.optimizer        = optimizer
        self.scheduler        = scheduler
        self.device           = device
        self.experiment_name  = experiment_name
        self.checkpoint_dir   = checkpoint_dir

        # CrossEntropyLoss: combines log_softmax + NLLLoss in one numerically
        # stable operation. Expects raw logits (NOT softmax output).
        self.criterion = nn.CrossEntropyLoss()

        # Early stopping (disabled when patience=0)
        self.early_stopper = (
            EarlyStopping(patience=early_stop_patience)
            if early_stop_patience > 0
            else None
        )

        # Training history — lists grow one entry per epoch
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss"  : [],
            "train_acc" : [],
            "val_acc"   : [],
            "lr"        : [],
        }

        self.best_val_loss = float("inf")

    # =========================================================================
    # SINGLE-EPOCH TRAINING
    # =========================================================================

    def train_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        """
        Run one full pass over `loader` in training mode.

        Training mode vs eval mode:
          • model.train() activates Dropout (random zeroing of activations)
            and BatchNorm running-stats accumulation (uses per-batch statistics).
          • model.eval() deactivates both.
          Forgetting to switch modes is a common bug!

        Returns:
            (avg_loss, accuracy_percent) for this epoch.
        """
        self.model.train()

        total_loss    = 0.0
        correct       = 0
        total_samples = 0

        for images, labels in loader:
            # 1. Move data to the same device as the model
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # 2. Zero gradients BEFORE forward pass.
            #    PyTorch accumulates gradients by default (useful for RNNs / micro-batching).
            #    We must reset them each iteration to avoid accumulating across batches.
            self.optimizer.zero_grad()

            # 3. Forward pass — compute logits
            logits = self.model(images)             # (B, num_classes)

            # 4. Compute loss
            loss = self.criterion(logits, labels)

            # 5. Backward pass — compute gradients via automatic differentiation
            loss.backward()

            # 6. Gradient clipping (optional but stabilising):
            #    Prevents exploding gradients by capping the global gradient norm.
            #    Threshold of 1.0 is a commonly safe default.
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # 7. Optimiser step — update parameters using computed gradients
            self.optimizer.step()

            # ── Accumulate metrics ────────────────────────────────────────
            batch_size     = images.size(0)
            total_loss    += loss.item() * batch_size      # weight by batch size
            total_samples += batch_size
            preds          = logits.argmax(dim=1)           # class with highest logit
            correct       += (preds == labels).sum().item()

        avg_loss = total_loss / total_samples
        accuracy = 100.0 * correct / total_samples
        return avg_loss, accuracy

    # =========================================================================
    # EVALUATION (val or test)
    # =========================================================================

    @torch.no_grad()                  # Decorator: disables gradient computation globally
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate the model on `loader` without computing gradients.

        @torch.no_grad() achieves two things:
          1. Saves memory (no activation graph is stored).
          2. Faster computation (skips gradient bookkeeping).

        Returns:
            dict with "loss" and "accuracy" keys.
        """
        self.model.eval()             # Switch off Dropout and BatchNorm training mode

        total_loss    = 0.0
        correct       = 0
        total_samples = 0

        # We don't use tqdm here to keep val output clean
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            logits = self.model(images)
            loss   = self.criterion(logits, labels)

            batch_size     = images.size(0)
            total_loss    += loss.item() * batch_size
            total_samples += batch_size
            preds          = logits.argmax(dim=1)
            correct       += (preds == labels).sum().item()

        avg_loss = total_loss / total_samples
        accuracy = 100.0 * correct / total_samples
        return {"loss": avg_loss, "accuracy": accuracy}

    # =========================================================================
    # FULL TRAINING LOOP
    # =========================================================================

    def fit(
        self,
        train_loader : DataLoader,
        val_loader   : DataLoader,
        num_epochs   : int,
        log_interval : int = 5,    # print a summary line every N epochs
    ) -> Dict[str, List[float]]:
        """
        Train for `num_epochs` epochs, evaluating on `val_loader` each epoch.

        What happens each epoch:
          1. train_epoch()          — update weights
          2. evaluate(val_loader)   — measure generalisation
          3. scheduler.step()       — adjust learning rate if scheduler is set
          4. Early stopping check   — save best, stop if patience exceeded
          5. Logging                — print and store metrics

        Args:
            train_loader : DataLoader for the training split.
            val_loader   : DataLoader for the validation split.
            num_epochs   : Maximum number of epochs to run.
            log_interval : Print a summary every this many epochs.

        Returns:
            self.history — dict of lists for plotting.
        """
        print(f"\n{'─'*60}")
        print(f"  Training: {self.experiment_name}")
        print(f"  Epochs: {num_epochs}  |  Device: {self.device}")
        if self.early_stopper:
            print(f"  Early stop patience: {self.early_stopper.patience}")
        print(f"{'─'*60}")

        run_start = time.time()

        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()

            # ── Train ─────────────────────────────────────────────────────
            train_loss, train_acc = self.train_epoch(train_loader)

            # ── Validate ──────────────────────────────────────────────────
            val_metrics = self.evaluate(val_loader)
            val_loss    = val_metrics["loss"]
            val_acc     = val_metrics["accuracy"]

            # ── Current learning rate ─────────────────────────────────────
            current_lr = self.optimizer.param_groups[0]["lr"]

            # ── Store history ─────────────────────────────────────────────
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)
            self.history["lr"].append(current_lr)

            # ── LR Scheduling ─────────────────────────────────────────────
            # ReduceLROnPlateau monitors val_loss and reduces LR when it plateaus.
            # This is called AFTER logging so the logged LR is the one used THIS epoch.
            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # ── Save best checkpoint ──────────────────────────────────────
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                ckpt_path = os.path.join(
                    self.checkpoint_dir,
                    f"{self.experiment_name}_best.pt"
                )
                save_checkpoint(
                    model       = self.model,
                    optimizer   = self.optimizer,
                    epoch       = epoch,
                    metrics     = {"train_loss": train_loss, "val_loss": val_loss,
                                   "train_acc": train_acc,  "val_acc": val_acc},
                    path        = ckpt_path,
                )

            # ── Periodic console log ──────────────────────────────────────
            elapsed = time.time() - epoch_start
            if epoch % log_interval == 0 or epoch == 1 or epoch == num_epochs:
                overfit_gap = train_acc - val_acc   # positive → overfitting
                print(
                    f"  Ep {epoch:>4}/{num_epochs}  "
                    f"| TrainLoss {train_loss:.4f}  TrainAcc {train_acc:5.1f}%  "
                    f"| ValLoss {val_loss:.4f}  ValAcc {val_acc:5.1f}%  "
                    f"| Gap {overfit_gap:+.1f}%  "
                    f"| LR {current_lr:.2e}  "
                    f"| {elapsed:.1f}s"
                )

            # ── Early stopping check ──────────────────────────────────────
            if self.early_stopper is not None:
                stop = self.early_stopper(val_loss, self.model, self.optimizer, epoch)
                if stop:
                    print(f"\n  [EarlyStopping] Triggered at epoch {epoch}. "
                          f"No improvement for {self.early_stopper.patience} epochs.")
                    self.early_stopper.restore_best(self.model, self.optimizer)
                    break   # Exit the training loop

        total_time = time.time() - run_start
        print(f"\n  Done in {total_time:.1f}s  |  Best val loss: {self.best_val_loss:.4f}")
        print(f"  Final  →  TrainAcc: {self.history['train_acc'][-1]:.1f}%  "
              f"ValAcc: {self.history['val_acc'][-1]:.1f}%")
        print(f"{'─'*60}\n")

        return self.history

    # =========================================================================
    # SANITY-CHECK: OVERFIT A SINGLE SAMPLE
    # =========================================================================

    def fit_single_sample(
        self,
        x         : torch.Tensor,  # shape (1, C, H, W)
        y         : torch.Tensor,  # shape (1,)
        num_epochs: int = 150,
    ) -> Dict[str, List[float]]:
        """
        Train on a SINGLE sample until loss ≈ 0 (or for num_epochs iterations).

        This is the Sanity Check (Step 1 of the Golden Rules).

        What we verify:
          ✔ The model can compute a forward pass without errors.
          ✔ The loss function returns a finite value.
          ✔ Gradients flow back through all layers (no None gradients).
          ✔ The optimiser actually reduces the loss.
          ✔ The model can memorise a single example (loss should → 0).

        If loss DOESN'T reach ≈ 0:
          → Check learning rate (too small?)
          → Check model architecture (missing activation?)
          → Check loss function (correct for multi-class classification?)
          → Check data shape (missing batch dimension?)

        Args:
            x          : Single image with batch dim, shape (1, C, H, W).
            y          : Single label, shape (1,).
            num_epochs : How many gradient steps to take on this one sample.

        Returns:
            history dict with "train_loss" and "train_acc" lists.
        """
        print(f"\n{'─'*60}")
        print(f"  SANITY CHECK — Overfitting a single sample")
        print(f"  Target label: {y.item()}  |  Epochs: {num_epochs}")
        print(f"{'─'*60}")

        history = {"train_loss": [], "train_acc": []}
        self.model.train()

        for epoch in range(1, num_epochs + 1):
            self.optimizer.zero_grad()

            logits = self.model(x)              # (1, num_classes)
            loss   = self.criterion(logits, y)
            loss.backward()
            self.optimizer.step()

            pred    = logits.argmax(dim=1)
            correct = int(pred.item() == y.item())    # 0 or 1

            history["train_loss"].append(loss.item())
            history["train_acc"].append(float(correct * 100))

            # Log every 10 epochs and the first
            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"  Ep {epoch:>4}/{num_epochs}  "
                    f"| Loss {loss.item():.6f}  "
                    f"| Pred {pred.item()}  Target {y.item()}  "
                    f"| {'✓ CORRECT' if correct else '✗ wrong'}"
                )

        final_loss = history["train_loss"][-1]
        passed     = final_loss < 0.01

        print(f"\n  Final loss  : {final_loss:.6f}")
        print(f"  Sanity check: {'✅ PASSED — model can overfit a single sample!' if passed else '❌ FAILED — check architecture / optimizer / data pipeline!'}")
        print(f"{'─'*60}\n")

        return history

    # =========================================================================
    # PREDICT ALL (for confusion matrix)
    # =========================================================================

    @torch.no_grad()
    def predict_all(self, loader: DataLoader) -> Tuple[List[int], List[int]]:
        """
        Collect all (true_label, predicted_label) pairs for plotting
        a confusion matrix.

        Returns:
            (y_true_list, y_pred_list)
        """
        self.model.eval()
        y_true, y_pred = [], []

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            logits = self.model(images)
            preds  = logits.argmax(dim=1).cpu().tolist()
            y_true.extend(labels.tolist())
            y_pred.extend(preds)

        return y_true, y_pred
