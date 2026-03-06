"""
dataset.py — CIFAR-10 data loading pipeline.

CIFAR-10 quick facts:
  • 60 000 colour images, 32×32 pixels, 10 classes
  • 50 000 training  |  10 000 test
  • Balanced: 6 000 images per class
  • Downloaded automatically by torchvision on first run (~170 MB)

Design decisions:
  • The raw test set is NEVER touched during training or hyper-param tuning.
    We carve out a validation split from the TRAINING set for that purpose.
  • Augmentation is a TOGGLE: off for steps 1–3, on for step 4 (Reduce Variance).
  • All pixel values are normalised to zero mean / unit variance using the
    per-channel statistics computed from the CIFAR-10 training set.
"""

from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


# ─── Official CIFAR-10 per-channel statistics (pre-computed on training set) ───
# These numbers are NOT magic — they are the empirical mean and std of the
# 50 000 training images. Normalising with them centres each channel at 0
# and scales it to unit variance, which speeds up and stabilises training.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


def get_transforms(augment: bool = False) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Return (train_transform, eval_transform) pair.

    Why separate transforms for train vs eval?
      Augmentation is a TRAINING-only technique: we want to show the model
      artificially varied views of each image to improve generalisation.
      At evaluation time we want a deterministic, fair assessment — so we
      apply only the minimal resize + normalise pipeline.

    Augmentations used (Step 4 — Reduce Variance):
      • RandomHorizontalFlip  : valid symmetry for all 10 CIFAR classes
      • RandomCrop(32, pad=4) : small spatial translations (pad→crop)
      • ColorJitter           : slight brightness/contrast/saturation shifts
      These are conservative augmentations that preserve label semantics.
      We deliberately avoid strong augmentations (e.g. CutMix, MixUp) to
      keep the experiment focused on the regularisation concepts.

    Args:
        augment: If True, apply data augmentation to the train transform.

    Returns:
        (train_transform, eval_transform) — both are torchvision.transforms.Compose objects.
    """
    # Evaluation transform: deterministic, minimal
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    if augment:
        # Training transform WITH augmentation (Step 4)
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),          # flip with 50% probability
            transforms.RandomCrop(32, padding=4),             # pad by 4 px on each side, then crop back to 32
            transforms.ColorJitter(                           # subtle colour changes
                brightness=0.2, contrast=0.2,
                saturation=0.2, hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    else:
        # Training transform WITHOUT augmentation (Steps 1–3)
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

    return train_transform, eval_transform


def get_loaders(
    data_dir     : str  = "./data",
    batch_size   : int  = 128,
    num_workers  : int  = 2,
    pin_memory   : bool = True,
    val_split    : float = 0.1,
    augment      : bool  = False,
    seed         : int   = 42,
    subset_size  : Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build and return (train_loader, val_loader, test_loader) for CIFAR-10.

    Data pipeline:
        Full training set (50 000)
            ├── Validation split (val_split × 50 000)   ← monitors generalisation
            └── Training split  ((1-val_split) × 50 000) ← model learns from this
        Test set (10 000) ← held out until FINAL evaluation only

    Args:
        data_dir    : Root directory; dataset is downloaded here if absent.
        batch_size  : Images per mini-batch.
        num_workers : Parallel CPU workers for data loading.
                      0 = load in main process (slower but easier to debug).
        pin_memory  : Pre-pinning tensors in CPU memory accelerates GPU transfer.
        val_split   : Fraction of training data reserved for validation.
        augment     : Enable training-time data augmentation.
        seed        : Ensures the same train/val split across all experiments.
        subset_size : If set, take only the first N samples from the training split.
                      Used exclusively for the Sanity Check (subset_size=1).

    Returns:
        train_loader, val_loader, test_loader
    """
    train_transform, eval_transform = get_transforms(augment=augment)

    # ── Download / load raw datasets ────────────────────────────────────────
    # torchvision.datasets.CIFAR10 automatically downloads on first call.
    # On subsequent calls it just loads from disk.
    full_train_ds = datasets.CIFAR10(
        root=data_dir, train=True,  download=True, transform=train_transform
    )
    test_ds = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=eval_transform
    )

    # ── Train / Val split ───────────────────────────────────────────────────
    n_total = len(full_train_ds)        # 50 000
    n_val   = int(n_total * val_split)  # 5 000
    n_train = n_total - n_val           # 45 000

    # Use a seeded Generator so the split is identical across all experiment steps
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_train_ds, [n_train, n_val], generator=generator)

    # ── Optional subset (Sanity Check) ──────────────────────────────────────
    if subset_size is not None:
        # Take the first `subset_size` indices from the training split
        # For the Sanity Check we use just 1 sample and repeat it batch_size times
        indices  = list(range(subset_size))
        train_ds = Subset(full_train_ds, indices)
        print(f"  [Dataset] Subset mode: using {subset_size} training sample(s).")

    # ── DataLoaders ─────────────────────────────────────────────────────────
    # shuffle=True for training: randomises mini-batch composition each epoch,
    # preventing the model from memorising the order of samples.
    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        drop_last   = True,         # Drop incomplete last batch (stable batch norms)
    )

    val_loader = DataLoader(
        val_ds,
        batch_size  = batch_size * 2,   # Larger batches at eval (no gradient → more memory)
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = pin_memory,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size  = batch_size * 2,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = pin_memory,
    )

    print(f"  [Dataset] CIFAR-10 loaded")
    print(f"            Train : {len(train_ds):>6,} samples  |  {len(train_loader):>4} batches")
    print(f"            Val   : {len(val_ds):>6,} samples  |  {len(val_loader):>4} batches")
    print(f"            Test  : {len(test_ds):>6,} samples  |  {len(test_loader):>4} batches")
    print(f"            Augment = {augment}  |  Batch size = {batch_size}")

    return train_loader, val_loader, test_loader


def get_single_sample(
    data_dir  : str = "./data",
    sample_idx: int = 0,
    device    : torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Retrieve a single (image, label) pair from the training set.
    Used exclusively for Step 1 (Sanity Check).

    Why fetch a single sample?
      A healthy model with a functional loss + optimiser should be able to
      perfectly memorise (overfit) one sample.  If it can't, something is broken.

    Returns:
        (x, y) where x.shape == (1, 3, 32, 32) and y.shape == (1,)
    """
    _, eval_transform = get_transforms(augment=False)
    ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=eval_transform)

    x, y = ds[sample_idx]
    x = x.unsqueeze(0).to(device)      # Add batch dimension: (3, 32, 32) → (1, 3, 32, 32)
    y = torch.tensor([y]).to(device)

    print(f"  [Sanity] Single sample  idx={sample_idx}  label={y.item()}  shape={x.shape}")
    return x, y
