# Used Car Price Prediction with Linear Regression

CS 474 project by Ryan McNab and Sam Richter. Predicts used-car prices with linear regression (OLS and Ridge). The write-up is [`report/midterm.tex`](report/midterm.tex).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Data

| File | What it is |
|---|---|
| `data/used_cars.csv` | Kaggle "Used Car Price Prediction Dataset", unmodified (4,009 listings) |
| `data/new_cars_msrp.csv` | Kaggle "Car Features and MSRP" dataset, unmodified (11,914 new cars) |
| `data/used_cars_with_msrp.csv` | `used_cars.csv` row-for-row plus 5 columns matching each listing to a model/year in `new_cars_msrp.csv`. Made by an AI agent, not by us; see `load_used_msrp` in `code/preprocess.py` for what the columns mean and which matches we use |
| `data/processed/used_cars_clean.csv` | Made by `code/preprocess.py`: the 4,008 used cars we use, with only the features the experiments use |
| `data/processed/new_cars_clean.csv` | Made by `code/preprocess.py`: the 9,831 new cars we use, with only the features the experiments use |

The target column in both clean files is `price` (for new cars, the MSRP). Missing values are left blank; they're filled inside the model pipeline using training data only.

## Code

| File | Role |
|---|---|
| `code/preprocess.py` | Source CSVs → clean CSVs: text parsing, derived features, dropped rows |
| `code/train_used_cars.py` | Main experiments (report rows 0–9, R): feature lists and experiment ladder at the top |
| `code/train_new_cars.py` | Same study on the new-car dataset |
| `code/modeling.py` | Shared pipeline, metrics, alpha tuning, cross-validation, final-model selection |
| `code/gd.py` | Our own linear regression by gradient descent |
| `code/plots.py` | Report figures |

## Run

```bash
python code/preprocess.py        # only needed if the source CSVs or preprocess.py change (~5 s)
python code/train_used_cars.py   # main results (~1 min)
python code/train_new_cars.py    # second dataset (~2 min)
```

## Test

```bash
python -m pytest              # 52 fast tests on the real CSVs (~5 s)
python -m pytest -m slow      # also runs both training scripts end to end (~1 min)
```

`test_clean_csvs_are_up_to_date` fails if `preprocess.py` was changed without re-running it.

## Interpreting the results

### Figures (`report/figures/`)

- **`alpha_tuning.png`**: validation error (lower is better) vs. the Ridge penalty α. The dashed line is plain OLS with model names, which overfits. Too little penalty overfits, too much underfits; the circle marks the α we chose.
- **`pred_vs_actual.png`**: one dot per test car, actual price (x) vs. predicted price (y). Dots on the dashed line are perfect predictions; the farther from the line, the bigger the % error.

### Tables (`code/results/`)

- **`val_results.csv`**: one row per experiment (row numbers match the report's table).
  - `train_r2_log`: how well the model fits the cars it trained on.
  - `cv_r2_mean`: how well it predicts cars it hasn't seen (5-fold cross-validation). **This is the score to compare.** A much higher train score means overfitting.
  - `cv_r2_std`: noise between folds. Models closer together than this are effectively tied.
- **`test_results.csv`**: final model vs. plain OLS vs. gradient boosting on the 602 held-out test cars.
- **`worst_test_predictions.csv`**: the final model's 10 biggest misses (`price` vs. `predicted`).
- **`ridge_coefficients.csv`**: what drives price. A weight `w` multiplies the price by e^w (e.g. −0.35 → about −30%). `num__` weights are per 1 standard deviation; `cat__` weights compare that category to the average.
- **`msrp_val_results.csv`, `msrp_test_results.csv`**: the same for the new-car dataset. `group_cv_*` holds out whole car models at a time.

### What the numbers mean

| Column | Meaning | Final model |
|---|---|---|
| `r2_log` | Fraction of price variation explained (1 = perfect, 0 = no better than guessing the average) | 0.914 |
| `rmse_log` | Typical error on the log scale; 0.25 ≈ off by about 28% | 0.250 |
| `mae_$` | Average miss in dollars (pulled up by expensive cars) | $7,834 |
| `median_ae_$` | Typical miss in dollars: half the cars are closer than this | $3,640 |
| `mape_%` | Average miss as a % of the car's price | 17.7% |

`train_used_cars.py` also prints these tables, plus a gradient-descent check (its predictions should match OLS to about 0.0002) and which model was picked as final.
