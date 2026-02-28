### I chose this dataset because it requires feature engineering on latitude and longitude. NNs do auto feature engineering. However, I'm not concerned about accuracy of predictions in this repo. This is Lab1.

# California Housing Price Predictor

A neural network regression project built with PyTorch and scikit-learn to predict California housing prices. Structured with production ML practices in mind.

---

## Project Structure

```
california-housing-nn/
│
├── data/
│   ├── raw/housing.csv
│   └── processed/           # after dropping NaNs & splitting
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── artifacts/
│   ├── preprocessor.pkl           # fitted ColumnTransformer
│   └── model.pt                   # trained PyTorch model state dict
│
├── notebooks/
│   ├── 01_eda.ipynb               # exploratory data analysis
│   ├── 02_prepare.ipynb           # cleaning, splitting, save processed data
│   ├── 03_preprocess.ipynb        # build and fit preprocessing pipeline
│   └── 04_train_eval.ipynb        # training, cross-validation, evaluation
│
├── requirements.txt
└── README.md
```

---

## Notebooks

### `01_eda.ipynb`
Exploratory analysis of the raw dataset. Distribution plots, correlation analysis, missing value inspection. Run once — not part of the training pipeline.

### `02_prepare.ipynb`
- Drops NaN rows
- Splits into train/test (80/20)
- Saves splits to `data/processed/`

### `03_preprocess.ipynb`
Defines and fits a `ColumnTransformer` preprocessing pipeline on `X_train`:
- **OHE** (OneHotEncoding): `ocean_proximity`
- **Scale only**: `housing_median_age`, `longitude`, `latitude`
- **Log → Scale**: `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`

Saves fitted `preprocessor.pkl` to `artifacts/`.

### `04_train_eval.ipynb`
- Loads splits and `preprocessor.pkl`

- Runs 3-fold cross-validation with per-fold preprocessing (no leakage)
- Trains final MLP on full training set
- Reports CV R² and Test R²
- Saves `model.pt` to `artifacts/`

---

## Model

A simple MLP with two hidden layers:

```
Input → Linear(64) → ReLU → Linear(32) → ReLU → Linear(1)
```

Trained with Adam optimizer and MSE loss 

---

## Setup

```bash
pip install -r requirements.txt
```

Run notebooks in order: `01` → `02` → `03` → `04`.
