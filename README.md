# RYSERA STEM ML Competition

A machine-learning project for predicting daily bike-rental demand from the supplied historical and weather data.

The target in the training data is reconstructed as:

```text
rentals = casual + registered
```

The submissions contain one predicted rental count for each row in `datasets/test.csv`.

## Repository layout

```text
datasets/
  train.csv
  test.csv
  sample_submission.csv
model_v1.py
model_v2.py
model_v3.py
  ...
model_v2026_19.py
```

The `model_v*.py` files are successive modeling iterations. Later versions generally contain more advanced feature engineering, cross-validation, model tuning, and ensemble logic.

## Data

The project uses two primary CSV files:

- `datasets/train.csv` — historical rows with `casual`, `registered`, and derived `rentals` counts.
- `datasets/test.csv` — rows for which rental demand must be predicted.
- `datasets/sample_submission.csv` — expected submission format.

Common fields include date, calendar attributes, holiday and working-day indicators, weather category, temperature, humidity, and wind speed.

## Setup

Create and activate a Python environment, then install the main dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy scikit-learn optuna catboost lightgbm xgboost
```

Python 3.10 or newer is recommended.

## Running a model

Run a modeling script from the repository root:

```bash
python model_v2026_19.py
```

The script loads the datasets, validates the tuned pipeline, and writes submission and OOF prediction files in the generated output directory.

For a quick smoke test, where supported by the script:

```bash
QUICK=1 python model_v2026_19.py
```

To evaluate saved tuning parameters without running Optuna:

```bash
EVAL_ONLY=1 python model_v2026_19.py
```

Several scripts accept environment variables for data paths, tuning state, validation settings, run labels, and submission generation. Check the configuration section near the top of the selected script before running it.

## Modeling approach

The later pipelines commonly include:

- Cleaning duplicate rows and invalid weather values
- Interpolating missing weather measurements
- Calendar, seasonal, and cyclical date features
- Weather and target neighborhood features
- Gradient boosting, CatBoost, LightGBM, XGBoost, spline, kernel, and Gaussian-process models
- Repeated or grouped cross-validation
- Direct and split casual/registered target modeling
- Cross-fitted ensemble blending

RMSE is used for cross-validation and model selection.

## Submissions

Most scripts generate CSV files containing `row_id` and `rentals`. Keep the generated submission columns and row count compatible with `datasets/sample_submission.csv`.
