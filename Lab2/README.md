# 🏆 Neural Network — Golden Rules Experiment

**Dataset:** CIFAR-10 (60,000 images, 10 classes, auto-downloaded)  
**Framework:** PyTorch  
**Python:** 3.9+

---

## 📐 The Four Golden Rules

| Step | Name | Data | Model | Expected Outcome |
|------|------|------|-------|-----------------|
| 1 | Sanity Check | 1 sample | Simple | Loss → 0 |
| 2 | Establish Baseline | Full data | Simple | Mild underfitting |
| 3 | Reduce Bias | Full data | Complex | Strong overfitting |
| 4 | Reduce Variance ★ | Full data | Complex + Reg | Low gap, high accuracy |

---

## ⚡ Quick Start

```bash
# 1. Create a virtual environment (Reproducibility Rule #5)
python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows

# 2. Install pinned dependencies (Reproducibility Rule #2)
pip install -r requirements.txt

# 3a. Run via Jupyter notebook (recommended for evaluation)
jupyter notebook golden_rules_experiment.ipynb

# 3b. OR run all steps via CLI
python main.py
```

**No manual data download needed** — CIFAR-10 downloads automatically on first run (~170 MB).

---

## 📁 File Structure

```
nn_golden_rules/
├── config.py          ← ALL hyperparameters live here
├── dataset.py         ← CIFAR-10 loader + augmentation
├── models.py          ← SimpleCNN and ComplexCNN
├── trainer.py         ← Training/eval loops + early stopping
├── utils.py           ← Seeds, logging, checkpoints, plots
├── main.py            ← CLI runner for all 4 steps
├── requirements.txt   ← Pinned library versions
└── golden_rules_experiment.ipynb  ← Main notebook
```

---

## 🔁 Reproducibility Rules Implemented

| Rule | Implementation |
|------|---------------|
| 1. Random Seeds | `set_seed(42)` — Python/NumPy/PyTorch/CUDA |
| 2. Library Versions | `requirements.txt` with pinned versions |
| 4. Log Everything | `./logs/experiment_TIMESTAMP.log` |
| 5. Save & Version Data | CIFAR-10 saved to `./data/`, deterministic train/val split |
| 6. Virtual Environments | `requirements.txt` + `venv` instructions |
| 8. Save & Reload Models | `./checkpoints/stepN_best.pt` + reload verification |

---

## 🖥️ Hardware

- **GPU recommended** (training ~15–30 min total on RTX 3080)
- **CPU works too** (training ~2–4 hours total)
- Tested on: CUDA 11.8, PyTorch 2.1.0
