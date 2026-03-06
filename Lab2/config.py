"""
config.py — Single Source of Truth for ALL hyperparameters & settings.

Why a config file?
  - Every run is 100% reproducible: change ONE place, re-run, done.
  - No magic numbers scattered across scripts.
  - Easy to version-control experiment configurations.

Author  : Golden Rules NN Experiment
Dataset : CIFAR-10 (auto-downloaded via torchvision — no manual steps needed)
"""

import os


class Config:
    # =========================================================================
    # REPRODUCIBILITY  ← Step 1 of Reproducibility Rules
    # =========================================================================
    SEED         = 42       # Master seed for Python / NumPy / PyTorch / CUDA
    DETERMINISTIC = True    # Force deterministic CUDA kernels (slightly slower, fully reproducible)
    BENCHMARK    = False    # Disable cudnn auto-tuner (it picks fastest algo per input shape,
                            # which can vary between runs → breaks reproducibility)

    # =========================================================================
    # DATASET  ← Step 5: Save and Version Data
    # =========================================================================
    DATASET_NAME = "CIFAR10"
    DATA_DIR     = "./data"          # Torchvision downloads here automatically
    NUM_CLASSES  = 10
    IMG_SIZE     = 32                # CIFAR-10 native resolution: 32x32 RGB
    CLASSES      = (
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    )

    # =========================================================================
    # DATALOADER
    # =========================================================================
    BATCH_SIZE  = 128
    NUM_WORKERS = 2          # Parallel data loading workers
    PIN_MEMORY  = True       # Faster CPU→GPU tensor transfer
    VAL_SPLIT   = 0.1        # 10% of training set held out as validation

    # =========================================================================
    # STEP 1 — SANITY CHECK  ("Few data, Simple model")
    # Goal: overfit a SINGLE training sample → loss must reach ≈ 0.
    # If it doesn't, your model/loss function/data pipeline has a bug!
    # =========================================================================
    SANITY_EPOCHS      = 150     # Give the model plenty of epochs to overfit 1 sample
    SANITY_LR          = 1e-3
    SANITY_SAMPLE_IDX  = 0       # Index of the single sample we will overfit

    # =========================================================================
    # STEP 2 — ESTABLISH BASELINE  ("Training data, Simple model")
    # Goal: establish a floor. Simple model, no regularization, full dataset.
    # Expected result: moderate train accuracy, lower val accuracy (underfitting).
    # =========================================================================
    BASELINE_EPOCHS = 30
    BASELINE_LR     = 1e-3

    # =========================================================================
    # STEP 3 — REDUCE BIAS  ("Training data, Complex model")
    # Goal: close the train-val gap by using a more expressive model.
    # Expected result: higher train accuracy — model should now start to overfit.
    # =========================================================================
    COMPLEX_EPOCHS = 50
    COMPLEX_LR     = 1e-3

    # =========================================================================
    # STEP 4 — REDUCE VARIANCE  ("Training data, Complex model + Regularization")
    # Goal: keep the high capacity of the complex model but close the overfit gap.
    # Techniques used:
    #   • Dropout           → randomly zero activations during training
    #   • Weight Decay (L2) → penalise large weights in the optimizer
    #   • Data Augmentation → artificially expand the training distribution
    #   • LR Scheduling     → ReduceLROnPlateau on val loss
    #   • Early Stopping    → stop when val loss stops improving
    # =========================================================================
    REG_EPOCHS         = 100
    REG_LR             = 1e-3
    REG_WEIGHT_DECAY   = 1e-4   # L2 penalty coefficient in AdamW
    REG_DROPOUT        = 0.4    # Dropout probability
    REG_AUGMENT        = True   # Random flip + crop + color jitter
    REG_LR_PATIENCE    = 8      # #epochs with no improvement before LR is reduced
    REG_LR_FACTOR      = 0.5    # New LR = old LR × factor
    EARLY_STOP_PATIENCE = 20    # Stop training if val loss doesn't improve for N epochs

    # =========================================================================
    # PATHS  ← Steps 4, 7, 8: Log Everything / Version Control / Save Models
    # =========================================================================
    LOG_DIR        = "./logs"
    CHECKPOINT_DIR = "./checkpoints"
    RESULTS_DIR    = "./results"

    # =========================================================================
    # INITIALISATION — create all directories on import
    # =========================================================================
    @classmethod
    def init_dirs(cls):
        """Call once at the start of every script to ensure all dirs exist."""
        for d in [cls.DATA_DIR, cls.LOG_DIR, cls.CHECKPOINT_DIR, cls.RESULTS_DIR]:
            os.makedirs(d, exist_ok=True)
        print("[Config] All directories ready.")

    @classmethod
    def summary(cls):
        """Pretty-print the full config — useful for logging at run start."""
        print("\n" + "=" * 60)
        print("  EXPERIMENT CONFIGURATION")
        print("=" * 60)
        for k, v in vars(cls).items():
            if not k.startswith("_") and not callable(v):
                print(f"  {k:<25} = {v}")
        print("=" * 60 + "\n")
