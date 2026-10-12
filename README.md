# Used Car Price Prediction with Linear Regression

CS 474 project by Ryan McNab and Sam Richter. Predicts used-car prices with linear regression (OLS and Ridge). The write-up is [`report/midterm.tex`](report/midterm.tex).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Run

```bash
python code/train.py          # main results on data/used_cars.csv (~1 min)
python code/car_features.py   # second dataset, data/data.csv (~2 min)
```

## Test

```bash
python -m pytest              # 48 fast tests on the real CSVs (~10 s)
python -m pytest -m slow      # also runs both scripts end to end (a few minutes)
```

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

`train.py` also prints these tables, plus a gradient-descent check (its predictions should match OLS to about 0.0002) and which model was picked as final.
