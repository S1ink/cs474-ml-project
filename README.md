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
| `data/processed/used_cars_clean.csv` | Made by `code/preprocess.py`: the 4,008 cars we use (one price typo dropped), with only the features the experiments use |
| `data/new_cars_msrp.csv`, `data/used_cars_with_msrp.csv` | Not used by the midterm; kept for the final report (see `notes/final_report_ideas.md`) |

The target column in the clean file is `price`, in dollars. Missing values are left blank; they're filled inside the model pipeline using training data only.

## Code

| File | Role |
|---|---|
| `code/preprocess.py` | Source CSV → clean CSV: text parsing, numeric transformations, dropped row |
| `code/train_used_cars.py` | The five experiments (feature lists and experiment list at the top) |
| `code/modeling.py` | Shared pipeline, dollar-target wrapper, metrics, alpha tuning, cross-validation |
| `code/gd.py` | Our own linear/Ridge regression by gradient descent |
| `code/plots.py` | Report figures |

## Run

```bash
python code/preprocess.py        # only needed if the source CSV or preprocess.py changes (~5 s)
python code/train_used_cars.py   # all results (~5 min; ~2 of that is the gradient-descent check)
```

## Test

```bash
python -m pytest              # 50 fast tests on the real data (~20 s)
python -m pytest -m slow      # also runs the experiment script end to end (~5 min)
```

`test_clean_csv_is_up_to_date` fails if `preprocess.py` was changed without re-running it.

## Experiments

| # | Model | Numeric features | Target | Tests |
|---|---|---|---|---|
| 1 | OLS | parsed (age, miles, hp, …) | price | baseline |
| 2 | OLS | parsed | log price | log target (1 → 2) |
| 3 | OLS | transformed (log miles, second-order terms) | log price | transformations (2 → 3) |
| 4 | Ridge | parsed | log price | regularization (2 → 4) |
| 5 | Ridge | transformed | log price | both (3 → 5, 4 → 5); final model |

All five use the same categories: brand, fuel, transmission type, model family, model name. Every model is scored on log price; the dollar-target model's predictions are clipped to at least $1,000 first, since it sometimes predicts impossible prices.

## Interpreting the results

### Figures (`report/figures/`)

- **`alpha_tuning.png`**: validation error (lower is better) vs. the Ridge penalty α for experiments 4 and 5. Each dashed line is the OLS model with the same features (no penalty). Too little penalty overfits, too much underfits; the circle marks the α we chose.
- **`pred_vs_actual.png`**: one dot per test car, actual price (x) vs. predicted price (y). Dots on the dashed line are perfect predictions; the farther from the line, the bigger the % error.

### Table (`code/results/results.csv`)

One row per experiment.
- `train_r2_log`, `val_r2_log`: fit on the training cars and on the validation cars.
- `cv_r2_mean`: how well it predicts cars it hasn't seen (5-fold cross-validation). **This is the score to compare**, and the final model is the one with the highest value. A much higher train score means overfitting.
- `cv_r2_std`: noise between folds. Models closer together than this are effectively tied.
- `test_*`: every experiment refit on train+val and scored once on the 602 held-out test cars.

### What the numbers mean

| Column | Meaning | Final model (test) |
|---|---|---|
| `r2_log` | Fraction of price variation explained (1 = perfect, 0 = no better than guessing the average) | 0.914 |
| `rmse_log` | Typical error on the log scale; 0.25 ≈ off by about 28% | 0.250 |
| `mae_$` | Average miss in dollars (pulled up by expensive cars) | $7,834 |
| `median_ae_$` | Typical miss in dollars: half the cars are closer than this | $3,640 |
| `mape_%` | Average miss as a % of the car's price | 17.7% |

`train_used_cars.py` also prints these tables, the median-price baseline, how often experiment 1 predicts an impossible price, and a gradient-descent check (our `gd.py` should reproduce the final model's predictions to about 0.0002).
