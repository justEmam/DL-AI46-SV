"""
models.py — Neural network architectures for each Golden Rule step.

We define TWO model classes:

  1. SimpleCNN   — Small, intentionally under-powered network.
                   Used in: Step 1 (Sanity Check) & Step 2 (Baseline).
                   Purpose: Establish a lower-bound (floor) on performance.
                   Expected behaviour: underfits the full CIFAR-10 dataset.

  2. ComplexCNN  — Deeper, higher-capacity network with BatchNorm.
                   Used in: Step 3 (Reduce Bias) & Step 4 (Reduce Variance).
                   Purpose: Close the bias gap introduced by SimpleCNN.
                   Expected behaviour: overfits without regularisation (Step 3),
                   and generalises well with regularisation (Step 4).

Architecture decisions are documented inline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# SIMPLE CNN  — Used in Steps 1 & 2
# =============================================================================

class SimpleCNN(nn.Module):
    """
    A deliberately small ConvNet.

    Architecture:
        INPUT  : (B, 3, 32, 32)
        Block 1: Conv(3→32, 3×3) → ReLU → MaxPool(2)   → (B, 32, 16, 16)
        Block 2: Conv(32→64, 3×3) → ReLU → MaxPool(2)  → (B, 64,  8,  8)
        Flatten : (B, 64×8×8) = (B, 4096)
        FC 1   : 4096 → 256 → ReLU
        FC 2   : 256 → num_classes
        OUTPUT : (B, 10) logits

    Parameter count: ~1.1 M (≈ 1 100 000)

    Why so small?
      On CIFAR-10 this model will plateau around 65–70% val accuracy.
      That underfitting (high bias) is intentional — it motivates the move
      to ComplexCNN in Step 3.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # ── Convolutional feature extractor ───────────────────────────────
        # padding=1 preserves spatial dimensions before pooling
        self.conv1 = nn.Conv2d(in_channels=3,  out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool  = nn.MaxPool2d(kernel_size=2, stride=2)

        # ── Fully-connected classifier ─────────────────────────────────────
        # After two MaxPool layers: 32×32 → 16×16 → 8×8
        # Feature map size at this point: 64 channels × 8 × 8 = 4096
        self.fc1 = nn.Linear(64 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        x : (B, 3, 32, 32)  — batch of normalised CIFAR-10 images
        Returns logits of shape (B, num_classes).
        We return raw logits (not softmax) because nn.CrossEntropyLoss applies
        log-softmax internally — applying softmax here would double-apply it.
        """
        # Block 1
        x = self.pool(F.relu(self.conv1(x)))   # (B, 32, 16, 16)

        # Block 2
        x = self.pool(F.relu(self.conv2(x)))   # (B, 64,  8,  8)

        # Flatten spatial dimensions into a 1-D vector per sample
        x = x.view(x.size(0), -1)              # (B, 4096)

        # Fully-connected layers
        x = F.relu(self.fc1(x))                # (B, 256)
        x = self.fc2(x)                        # (B, 10)  ← raw logits

        return x


# =============================================================================
# COMPLEX CNN  — Used in Steps 3 & 4
# =============================================================================

class ComplexCNN(nn.Module):
    """
    A VGG-inspired deeper ConvNet with BatchNorm.

    Architecture:
        INPUT  : (B, 3, 32, 32)

        Block 1: Conv(3→64)   → BN → ReLU
                 Conv(64→64)  → BN → ReLU → MaxPool(2) → (B, 64, 16, 16)

        Block 2: Conv(64→128) → BN → ReLU
                 Conv(128→128)→ BN → ReLU → MaxPool(2) → (B, 128, 8, 8)

        Block 3: Conv(128→256)→ BN → ReLU
                 Conv(256→256)→ BN → ReLU → MaxPool(2) → (B, 256, 4, 4)

        AdaptiveAvgPool → (B, 256, 1, 1)  ← makes the head input size fixed
        Flatten         → (B, 256)
        FC 1: 256 → 512 → ReLU → Dropout(p)
        FC 2: 512 → 256 → ReLU → Dropout(p)
        FC 3: 256 → num_classes
        OUTPUT : (B, 10) logits

    Parameter count: ~2.5 M (≈ 2 500 000) — roughly 2× SimpleCNN

    Design notes:
      • BatchNorm after every Conv:
          - Reduces internal covariate shift → faster convergence.
          - Acts as mild regularisation by adding noise to each batch's statistics.
          - Allows higher learning rates.
      • dropout=0.0 by default (Step 3 — Reduce Bias: we WANT to overfit to confirm capacity).
        dropout > 0  (Step 4 — Reduce Variance: regularise to close the overfit gap).
      • AdaptiveAvgPool replaces flattening the full 4×4 feature map;
        it pools to 1×1, drastically reducing classifier parameters while
        forcing the convolutional blocks to learn globally meaningful features.
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.0):
        """
        Args:
            num_classes : Number of output logits.
            dropout     : Dropout probability in the fully-connected head.
                          0.0 = no dropout (Steps 1–3).
                          > 0 = regularised (Step 4).
        """
        super().__init__()
        self.dropout_p = dropout

        # ── Block 1 ───────────────────────────────────────────────────────
        self.block1 = nn.Sequential(
            nn.Conv2d(3,  64, kernel_size=3, padding=1, bias=False),  # bias=False: BN has its own bias
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),         # 32×32 → 16×16
        )

        # ── Block 2 ───────────────────────────────────────────────────────
        self.block2 = nn.Sequential(
            nn.Conv2d(64,  128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),         # 16×16 → 8×8
        )

        # ── Block 3 ───────────────────────────────────────────────────────
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),         # 8×8 → 4×4
        )

        # ── Global Average Pooling ────────────────────────────────────────
        # Collapses spatial dimensions: (B, 256, 4, 4) → (B, 256, 1, 1)
        # Reduces the number of parameters in the head while preserving
        # channel-level feature information.
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # ── Classifier head ───────────────────────────────────────────────
        # Dropout is placed AFTER activation, before the next linear layer.
        # It randomly zeroes activations during training, forcing the network
        # to learn redundant representations → reduces co-adaptation.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),      # OFF when dropout=0.0
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

        # ── Weight initialisation ─────────────────────────────────────────
        # Kaiming (He) initialisation: designed for ReLU activations.
        # Ensures variance of activations is constant across layers at init,
        # which prevents vanishing/exploding gradients early in training.
        self._init_weights()

    def _init_weights(self):
        """Apply Kaiming Normal init to all Conv and Linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)    # scale = 1
                nn.init.zeros_(m.bias)     # shift = 0
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 3, 32, 32)
        Returns logits (B, num_classes)
        """
        x = self.block1(x)     # (B, 64,  16, 16)
        x = self.block2(x)     # (B, 128,  8,  8)
        x = self.block3(x)     # (B, 256,  4,  4)
        x = self.gap(x)        # (B, 256,  1,  1)
        x = self.classifier(x) # (B, num_classes)
        return x


# =============================================================================
# FACTORY FUNCTION  — convenience wrapper used by main.py
# =============================================================================

def build_model(
    model_type  : str   = "simple",
    num_classes : int   = 10,
    dropout     : float = 0.0,
    device      : torch.device = torch.device("cpu"),
) -> nn.Module:
    """
    Instantiate and move a model to the target device.

    Args:
        model_type : "simple" → SimpleCNN  |  "complex" → ComplexCNN
        num_classes: Number of output classes.
        dropout    : Dropout rate (only applied to ComplexCNN).
        device     : torch.device to move the model to.

    Returns:
        Initialised nn.Module on the specified device.
    """
    if model_type == "simple":
        model = SimpleCNN(num_classes=num_classes)
    elif model_type == "complex":
        model = ComplexCNN(num_classes=num_classes, dropout=dropout)
    else:
        raise ValueError(f"Unknown model_type='{model_type}'. Choose 'simple' or 'complex'.")

    model = model.to(device)

    # ── Summary ───────────────────────────────────────────────────────────
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [Model] {model.__class__.__name__}  |  "
          f"Params: {trainable:,} trainable / {total:,} total  |  "
          f"Device: {device}  |  Dropout: {dropout}")

    return model
