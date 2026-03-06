"""
main.py — Orchestrates ALL four Golden Rule steps end-to-end.

Run this file to execute the complete experiment:
    python main.py

Output:
    ./checkpoints/   — best model .pt files for each step
    ./logs/          — timestamped .log files
    ./results/       — JSON metric files + PNG training curves

The four steps are run sequentially and their results are printed
in a final comparison table.

Golden Rules (from the lecture slide):
┌─────────────────────────────────────────────────────────────────────┐
│ Step 1 — Sanity Check       │ Few data    │ Simple model             │
│ Step 2 — Establish Baseline │ Full data   │ Simple model             │
│ Step 3 — Reduce Bias        │ Full data   │ Complex model            │
│ Step 4 — Reduce Variance    │ Full data   │ Complex model + Reg.     │
└─────────────────────────────────────────────────────────────────────┘
"""

import sys
import time
import json
import os

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config  import Config
from utils   import (
    set_seed, setup_logging,
    plot_training_curves, plot_all_steps_comparison,
    plot_confusion_matrix, save_results, count_parameters,
)
from dataset  import get_loaders, get_single_sample
from models   import build_model
from trainer  import Trainer


# ─── Detect compute device ────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_section(title: str) -> None:
    """Print a prominent section divider — makes the console output scannable."""
    border = "═" * 68
    print(f"\n{border}")
    print(f"  {title}")
    print(f"{border}")


# =============================================================================
# STEP 1 — SANITY CHECK
# =============================================================================

def run_sanity_check(cfg: Config, logger) -> dict:
    """
    Overfit a SINGLE training sample with a Simple model.

    GOAL: Verify that the entire pipeline (data → model → loss → optimiser)
    is functional BEFORE spending hours training on the full dataset.

    Expected outcome:
      • Loss should drop to ≈ 0.00 within ~100 epochs.
      • The model should consistently predict the correct class.

    Diagnostic value:
      If loss does NOT converge:
        → Data is mislabelled or incorrectly normalised.
        → Model has a bug (e.g., wrong output size).
        → Loss function is inappropriate.
        → Learning rate is too small.
    """
    print_section("STEP 1 — SANITY CHECK  (Overfit single sample)")
    logger.info("Starting Step 1: Sanity Check")
    set_seed(cfg.SEED)

    # ── Single sample ────────────────────────────────────────────────────────
    x, y = get_single_sample(
        data_dir   = cfg.DATA_DIR,
        sample_idx = cfg.SANITY_SAMPLE_IDX,
        device     = DEVICE,
    )
    logger.info(f"Sample index={cfg.SANITY_SAMPLE_IDX} | label={y.item()} | shape={tuple(x.shape)}")

    # ── Model ────────────────────────────────────────────────────────────────
    # We use the SIMPLE model here: even a small model should overfit 1 sample.
    # Using the complex model would also work but is overkill for a sanity check.
    model = build_model("simple", num_classes=cfg.NUM_CLASSES, device=DEVICE)
    count_parameters(model)

    # ── Optimiser ────────────────────────────────────────────────────────────
    # Adam is forgiving with the default LR and works well for sanity checks.
    optimizer = optim.Adam(model.parameters(), lr=cfg.SANITY_LR)

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = Trainer(
        model            = model,
        optimizer        = optimizer,
        scheduler        = None,           # No scheduler for sanity check
        device           = DEVICE,
        experiment_name  = "step1_sanity",
        checkpoint_dir   = cfg.CHECKPOINT_DIR,
        early_stop_patience = 0,           # No early stopping for sanity check
    )

    # ── Run ──────────────────────────────────────────────────────────────────
    history = trainer.fit_single_sample(x, y, num_epochs=cfg.SANITY_EPOCHS)

    # ── Save results ─────────────────────────────────────────────────────────
    final_loss = history["train_loss"][-1]
    passed     = final_loss < 0.01

    # Plot sanity loss curve
    plot_training_curves(
        history   = {"train_loss": history["train_loss"],
                     "val_loss"  : history["train_loss"],   # same — only 1 sample
                     "train_acc" : history["train_acc"],
                     "val_acc"   : history["train_acc"]},
        title     = "Step 1 — Sanity Check (Single Sample Overfit)",
        save_path = os.path.join(cfg.RESULTS_DIR, "step1_sanity.png"),
    )

    results = {
        "step"       : "sanity_check",
        "final_loss" : final_loss,
        "passed"     : passed,
        "epochs_run" : cfg.SANITY_EPOCHS,
    }
    save_results(results, os.path.join(cfg.RESULTS_DIR, "step1_sanity.json"))
    logger.info(f"Sanity Check {'PASSED' if passed else 'FAILED'}  final_loss={final_loss:.6f}")
    return results


# =============================================================================
# STEP 2 — ESTABLISH BASELINE
# =============================================================================

def run_baseline(cfg: Config, logger) -> dict:
    """
    Train a Simple model on the FULL training set, no regularisation.

    GOAL: Establish a floor — the minimum performance we expect.
    If we can't beat this baseline with a more complex model,
    something is wrong with that model.

    Expected outcome:
      • Train accuracy: ~75–80%
      • Val accuracy  : ~65–70%
      • Noticeable but not huge train-val gap (mild underfitting)
      • The gap shows the model is not expressive enough (high bias)
    """
    print_section("STEP 2 — ESTABLISH BASELINE  (Simple model, full data)")
    logger.info("Starting Step 2: Baseline")
    set_seed(cfg.SEED)

    # ── Data (NO augmentation — we want to see the natural difficulty) ───────
    train_loader, val_loader, test_loader = get_loaders(
        data_dir   = cfg.DATA_DIR,
        batch_size = cfg.BATCH_SIZE,
        num_workers= cfg.NUM_WORKERS,
        pin_memory = cfg.PIN_MEMORY,
        val_split  = cfg.VAL_SPLIT,
        augment    = False,    # ← no augmentation at baseline
        seed       = cfg.SEED,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_model("simple", num_classes=cfg.NUM_CLASSES, device=DEVICE)
    count_parameters(model)

    # ── Optimiser ────────────────────────────────────────────────────────────
    # Adam with default betas (0.9, 0.999) — good general-purpose choice
    optimizer = optim.Adam(model.parameters(), lr=cfg.BASELINE_LR)

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = Trainer(
        model            = model,
        optimizer        = optimizer,
        scheduler        = None,
        device           = DEVICE,
        experiment_name  = "step2_baseline",
        checkpoint_dir   = cfg.CHECKPOINT_DIR,
        early_stop_patience = 0,
    )

    # ── Run ──────────────────────────────────────────────────────────────────
    history = trainer.fit(train_loader, val_loader, num_epochs=cfg.BASELINE_EPOCHS)

    # ── Final test evaluation ────────────────────────────────────────────────
    test_metrics = trainer.evaluate(test_loader)
    logger.info(f"Baseline Test → Loss: {test_metrics['loss']:.4f}  Acc: {test_metrics['accuracy']:.1f}%")

    # ── Confusion matrix ─────────────────────────────────────────────────────
    y_true, y_pred = trainer.predict_all(test_loader)
    plot_confusion_matrix(
        y_true    = y_true,
        y_pred    = y_pred,
        classes   = cfg.CLASSES,
        title     = "Step 2 — Baseline Confusion Matrix (Test Set)",
        save_path = os.path.join(cfg.RESULTS_DIR, "step2_baseline_cm.png"),
    )

    # ── Plot ─────────────────────────────────────────────────────────────────
    plot_training_curves(
        history   = history,
        title     = "Step 2 — Baseline (SimpleCNN, No Regularisation)",
        save_path = os.path.join(cfg.RESULTS_DIR, "step2_baseline.png"),
    )

    results = {
        "step"              : "baseline",
        "final_train_acc"   : history["train_acc"][-1],
        "final_val_acc"     : history["val_acc"][-1],
        "test_accuracy"     : test_metrics["accuracy"],
        "overfit_gap"       : history["train_acc"][-1] - history["val_acc"][-1],
        "epochs_run"        : len(history["train_acc"]),
    }
    save_results(results, os.path.join(cfg.RESULTS_DIR, "step2_baseline.json"))
    logger.info(
        f"Baseline complete → TrainAcc={results['final_train_acc']:.1f}%  "
        f"ValAcc={results['final_val_acc']:.1f}%  "
        f"TestAcc={results['test_accuracy']:.1f}%  "
        f"Gap={results['overfit_gap']:.1f}%"
    )
    return results, history


# =============================================================================
# STEP 3 — REDUCE BIAS
# =============================================================================

def run_reduce_bias(cfg: Config, logger) -> dict:
    """
    Train a Complex model on the full dataset WITHOUT regularisation.

    GOAL: Demonstrate that a higher-capacity model can reduce the training
    error (bias) compared to the baseline. The model should now be able to
    express the complex decision boundaries CIFAR-10 requires.

    Expected outcome:
      • Train accuracy: ~90–95%  (significantly higher than baseline)
      • Val accuracy  : ~75–80%  (also higher, but with a larger train-val gap)
      • Large train-val gap = the model is now OVERFITTING → motivates Step 4.

    Why does adding capacity cause overfitting?
      More parameters → model can memorise training examples → poor generalisation.
      The solution is NOT to go back to a simple model — it's to REGULARISE.
    """
    print_section("STEP 3 — REDUCE BIAS  (Complex model, no regularisation)")
    logger.info("Starting Step 3: Reduce Bias")
    set_seed(cfg.SEED)

    # ── Data ─────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_loaders(
        data_dir   = cfg.DATA_DIR,
        batch_size = cfg.BATCH_SIZE,
        num_workers= cfg.NUM_WORKERS,
        pin_memory = cfg.PIN_MEMORY,
        val_split  = cfg.VAL_SPLIT,
        augment    = False,    # ← still no augmentation; we WANT to see overfitting
        seed       = cfg.SEED,
    )

    # ── Model — ComplexCNN with NO dropout ───────────────────────────────────
    # dropout=0.0 → no regularisation in the head
    # We need to SEE the overfitting clearly before we fix it in Step 4
    model = build_model(
        "complex", num_classes=cfg.NUM_CLASSES, dropout=0.0, device=DEVICE
    )
    count_parameters(model)

    # ── Optimiser — Adam, no weight decay ────────────────────────────────────
    optimizer = optim.Adam(model.parameters(), lr=cfg.COMPLEX_LR)

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = Trainer(
        model            = model,
        optimizer        = optimizer,
        scheduler        = None,
        device           = DEVICE,
        experiment_name  = "step3_reduce_bias",
        checkpoint_dir   = cfg.CHECKPOINT_DIR,
        early_stop_patience = 0,
    )

    # ── Run ──────────────────────────────────────────────────────────────────
    history = trainer.fit(train_loader, val_loader, num_epochs=cfg.COMPLEX_EPOCHS)

    # ── Evaluation ───────────────────────────────────────────────────────────
    test_metrics = trainer.evaluate(test_loader)
    logger.info(f"Reduce Bias Test → Loss: {test_metrics['loss']:.4f}  Acc: {test_metrics['accuracy']:.1f}%")

    # ── Confusion matrix ─────────────────────────────────────────────────────
    y_true, y_pred = trainer.predict_all(test_loader)
    plot_confusion_matrix(
        y_true    = y_true,
        y_pred    = y_pred,
        classes   = cfg.CLASSES,
        title     = "Step 3 — Reduce Bias Confusion Matrix (Test Set)",
        save_path = os.path.join(cfg.RESULTS_DIR, "step3_reduce_bias_cm.png"),
    )

    # ── Plot ─────────────────────────────────────────────────────────────────
    plot_training_curves(
        history   = history,
        title     = "Step 3 — Reduce Bias (ComplexCNN, No Regularisation)",
        save_path = os.path.join(cfg.RESULTS_DIR, "step3_reduce_bias.png"),
    )

    results = {
        "step"            : "reduce_bias",
        "final_train_acc" : history["train_acc"][-1],
        "final_val_acc"   : history["val_acc"][-1],
        "test_accuracy"   : test_metrics["accuracy"],
        "overfit_gap"     : history["train_acc"][-1] - history["val_acc"][-1],
        "epochs_run"      : len(history["train_acc"]),
    }
    save_results(results, os.path.join(cfg.RESULTS_DIR, "step3_reduce_bias.json"))
    logger.info(
        f"Reduce Bias → TrainAcc={results['final_train_acc']:.1f}%  "
        f"ValAcc={results['final_val_acc']:.1f}%  "
        f"TestAcc={results['test_accuracy']:.1f}%  "
        f"Gap={results['overfit_gap']:.1f}%"
    )
    return results, history


# =============================================================================
# STEP 4 — REDUCE VARIANCE (THE GOLD STANDARD)
# =============================================================================

def run_reduce_variance(cfg: Config, logger) -> dict:
    """
    Train the Complex model with full regularisation package.

    GOAL: Preserve the low bias (high capacity) of Step 3 while closing
    the overfitting gap to reach the Gold Standard — a model that
    generalises well to unseen data.

    Regularisation techniques applied:
      1. Dropout (p=0.4)          → reduces co-adaptation of neurons
      2. Weight Decay (L2, 1e-4)  → via AdamW; penalises large weights
      3. Data Augmentation        → increases effective training set size
      4. ReduceLROnPlateau        → fine-tunes LR as training progresses
      5. Early Stopping           → stops before overfitting accumulates

    Expected outcome:
      • Train accuracy: ~85–90%  (slightly lower than Step 3 due to regularisation)
      • Val accuracy  : ~82–88%  (close to train → small gap → good generalisation)
      • Significantly smaller train-val gap than Step 3

    Note on AdamW vs Adam:
      Adam with weight_decay applies L2 penalty to the GRADIENT before
      the adaptive step, which interferes with the adaptivity.
      AdamW applies weight decay SEPARATELY (decoupled), which is
      mathematically cleaner and empirically stronger.
    """
    print_section("STEP 4 — REDUCE VARIANCE  (Complex model + regularisation)")
    logger.info("Starting Step 4: Reduce Variance")
    set_seed(cfg.SEED)

    # ── Data WITH augmentation ───────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_loaders(
        data_dir   = cfg.DATA_DIR,
        batch_size = cfg.BATCH_SIZE,
        num_workers= cfg.NUM_WORKERS,
        pin_memory = cfg.PIN_MEMORY,
        val_split  = cfg.VAL_SPLIT,
        augment    = cfg.REG_AUGMENT,   # ← True here
        seed       = cfg.SEED,
    )

    # ── Model with Dropout ───────────────────────────────────────────────────
    model = build_model(
        "complex",
        num_classes = cfg.NUM_CLASSES,
        dropout     = cfg.REG_DROPOUT,  # 0.4 → significant regularisation
        device      = DEVICE,
    )
    count_parameters(model)

    # ── Optimiser — AdamW with weight decay ──────────────────────────────────
    optimizer = optim.AdamW(
        model.parameters(),
        lr           = cfg.REG_LR,
        weight_decay = cfg.REG_WEIGHT_DECAY,   # L2 regularisation coefficient
    )

    # ── LR Scheduler — ReduceLROnPlateau ─────────────────────────────────────
    # Monitors val_loss. If it doesn't improve for `patience` epochs,
    # multiply LR by `factor`. Min LR is 1e-6 (prevents LR from going to 0).
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode      = "min",
        factor    = cfg.REG_LR_FACTOR,
        patience  = cfg.REG_LR_PATIENCE,
        min_lr    = 1e-6,
        verbose   = True,        # Prints a message when LR is reduced
    )

    # ── Trainer WITH early stopping ──────────────────────────────────────────
    trainer = Trainer(
        model               = model,
        optimizer           = optimizer,
        scheduler           = scheduler,
        device              = DEVICE,
        experiment_name     = "step4_reduce_variance",
        checkpoint_dir      = cfg.CHECKPOINT_DIR,
        early_stop_patience = cfg.EARLY_STOP_PATIENCE,
    )

    # ── Run ──────────────────────────────────────────────────────────────────
    history = trainer.fit(train_loader, val_loader, num_epochs=cfg.REG_EPOCHS)

    # ── Final test evaluation ─────────────────────────────────────────────────
    test_metrics = trainer.evaluate(test_loader)
    logger.info(f"Reduce Variance Test → Loss: {test_metrics['loss']:.4f}  Acc: {test_metrics['accuracy']:.1f}%")

    # ── Confusion matrix ─────────────────────────────────────────────────────
    y_true, y_pred = trainer.predict_all(test_loader)
    plot_confusion_matrix(
        y_true    = y_true,
        y_pred    = y_pred,
        classes   = cfg.CLASSES,
        title     = "Step 4 — Reduce Variance Confusion Matrix (Test Set) ★ Gold Standard",
        save_path = os.path.join(cfg.RESULTS_DIR, "step4_reduce_variance_cm.png"),
    )

    # ── Plot ─────────────────────────────────────────────────────────────────
    plot_training_curves(
        history   = history,
        title     = "Step 4 — Gold Standard (ComplexCNN + Full Regularisation)",
        save_path = os.path.join(cfg.RESULTS_DIR, "step4_reduce_variance.png"),
    )

    results = {
        "step"            : "reduce_variance",
        "final_train_acc" : history["train_acc"][-1],
        "final_val_acc"   : history["val_acc"][-1],
        "test_accuracy"   : test_metrics["accuracy"],
        "overfit_gap"     : history["train_acc"][-1] - history["val_acc"][-1],
        "epochs_run"      : len(history["train_acc"]),
    }
    save_results(results, os.path.join(cfg.RESULTS_DIR, "step4_reduce_variance.json"))
    logger.info(
        f"Reduce Variance → TrainAcc={results['final_train_acc']:.1f}%  "
        f"ValAcc={results['final_val_acc']:.1f}%  "
        f"TestAcc={results['test_accuracy']:.1f}%  "
        f"Gap={results['overfit_gap']:.1f}%"
    )
    return results, history


# =============================================================================
# FINAL COMPARISON TABLE
# =============================================================================

def print_comparison_table(all_results: dict) -> None:
    """
    Print a clean summary comparing all four steps side-by-side.
    Makes the progression from underfitting → overfitting → regularised explicit.
    """
    print("\n")
    print("╔" + "═"*72 + "╗")
    print("║  GOLDEN RULES EXPERIMENT — FINAL RESULTS SUMMARY                      ║")
    print("╠" + "═"*72 + "╣")
    print(f"║  {'Step':<30} {'TrainAcc':>9} {'ValAcc':>8} {'TestAcc':>9} {'Gap':>8}  ║")
    print("╠" + "═"*72 + "╣")

    labels = {
        "baseline"        : "Step 2 — Baseline (Simple, No Reg)",
        "reduce_bias"     : "Step 3 — Reduce Bias (Complex, No Reg)",
        "reduce_variance" : "Step 4 — Gold Standard ★",
    }

    for key, label in labels.items():
        if key in all_results:
            r = all_results[key]
            gap_str = f"{r['overfit_gap']:+.1f}%"
            print(
                f"║  {label:<30} "
                f"{r['final_train_acc']:>8.1f}%"
                f"{r['final_val_acc']:>8.1f}%"
                f"{r['test_accuracy']:>9.1f}%"
                f"{gap_str:>9}  ║"
            )

    print("╚" + "═"*72 + "╝")
    print()
    print("  Legend:")
    print("  Gap = TrainAcc - ValAcc  (positive = overfitting, near 0 = well-regularised)")
    print()


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    # ── Setup ─────────────────────────────────────────────────────────────────
    cfg = Config()
    cfg.init_dirs()
    cfg.summary()

    logger = setup_logging(cfg.LOG_DIR, "golden_rules_experiment")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Seed: {cfg.SEED}")

    set_seed(cfg.SEED, deterministic=cfg.DETERMINISTIC, benchmark=cfg.BENCHMARK)

    all_results  = {}
    all_histories = {}

    experiment_start = time.time()

    # ──────────────────────────────────────────────────────────────────────────
    # RUN ALL FOUR STEPS
    # ──────────────────────────────────────────────────────────────────────────

    # STEP 1
    sanity_results = run_sanity_check(cfg, logger)
    all_results["sanity_check"] = sanity_results

    # STEP 2
    baseline_results, baseline_history = run_baseline(cfg, logger)
    all_results["baseline"]   = baseline_results
    all_histories["Step 2\nBaseline"] = baseline_history

    # STEP 3
    bias_results, bias_history = run_reduce_bias(cfg, logger)
    all_results["reduce_bias"]   = bias_results
    all_histories["Step 3\nReduce Bias"] = bias_history

    # STEP 4
    var_results, var_history = run_reduce_variance(cfg, logger)
    all_results["reduce_variance"] = var_results
    all_histories["Step 4\nReduce Variance ★"] = var_history

    # ──────────────────────────────────────────────────────────────────────────
    # FINAL OUTPUTS
    # ──────────────────────────────────────────────────────────────────────────

    # Comparison plot (Steps 2–4 side by side)
    plot_all_steps_comparison(
        histories = all_histories,
        save_path = os.path.join(cfg.RESULTS_DIR, "all_steps_comparison.png"),
    )

    # Final table
    print_comparison_table(all_results)

    # Save consolidated results
    save_results(all_results, os.path.join(cfg.RESULTS_DIR, "all_results.json"))

    total_time = time.time() - experiment_start
    logger.info(f"Full experiment completed in {total_time/60:.1f} minutes.")
    print(f"  Total experiment time: {total_time/60:.1f} minutes")
    print(f"  Outputs saved to: {cfg.RESULTS_DIR}/")
    print(f"  Checkpoints in : {cfg.CHECKPOINT_DIR}/")
    print(f"  Logs in        : {cfg.LOG_DIR}/")


if __name__ == "__main__":
    main()
