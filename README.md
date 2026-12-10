# Used Car Price Prediction with Linear Regression

CS 474 project by Ryan McNab and Sam Richter. Predicts used-car prices with linear regression (OLS and Ridge), improves the features, and compares the result with a nonlinear model (gradient boosting). The write-ups are [`report/final.tex`](report/final.tex) (final) and [`report/midterm.tex`](report/midterm.tex).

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
| `data/new_cars_msrp.csv` | Kaggle "Car Features and MSRP" (11,914 new cars, 1990–2017), unmodified: source of each car's original sticker price |
| `data/processed/used_cars_clean.csv` | Made by `code/preprocess.py`: the 4,008 cars we use (one price typo dropped), with only the features the experiments use, including the log MSRP of the matching new car (`log_msrp_near`: within 2 model years, 39% of cars; `log_msrp_any`: within 7, 71%) |

The target column in the clean file is `price`, in dollars. Missing values are left blank; they're filled inside the model pipeline using training data only.

## Code

| File | Role |
|---|---|
| `code/preprocess.py` | Source CSVs → clean CSV: text parsing, numeric transformations, MSRP, dropped row |
| `code/msrp.py` | Matches each car to its original MSRP (called by `preprocess.py`) |
| `code/train_used_cars.py` | Baseline experiments 1–5 (feature lists and experiment list at the top) |
| `code/train_final.py` | Final-report experiments A–I, error analysis, interpretation, and their figures |
| `code/modeling.py` | Shared pipeline, dollar-target wrapper, metrics, alpha tuning, cross-validation |
| `code/gbm.py` | Gradient boosting: pipeline (target encoding), tuning, permutation importance, partial dependence |
| `code/plots.py` | Report figures |

## Run

```bash
python code/preprocess.py        # only needed if a source CSV, preprocess.py or msrp.py changes (~5 s)
python code/train_used_cars.py   # baseline experiments 1-5 (~1 min)
python code/train_final.py       # final-report experiments A-I (~3 min on 12 cores, ~20 min on 2)
```

## Test

```bash
python -m pytest              # 65 fast tests on the real data (~25 s)
python -m pytest -m slow      # also runs both experiment scripts end to end (~4 min on 12 cores)
```

`test_clean_csv_is_up_to_date` fails if `preprocess.py` was changed without re-running it.

## Experiments

| # | Model | Numeric features | Target | Tests |
|---|---|---|---|---|
| 1 | OLS | parsed (age, miles, hp, …) | price | baseline |
| 2 | OLS | parsed | log price | log target (1 → 2) |
| 3 | OLS | transformed (log miles, second-order terms) | log price | transformations (2 → 3) |
| 4 | Ridge | parsed | log price | regularization (2 → 4) |
| 5 | Ridge | transformed | log price | both (3 → 5, 4 → 5); best baseline |

All five use the same categories: brand, fuel, transmission type, model family, model name. Every model is scored on log price; the dollar-target model's predictions are clipped to at least $1,000 first, since it sometimes predicts impossible prices.

`train_final.py` starts from row 5. A–F add one change each to row 5 (Ridge); G–I are gradient boosting, compared against F:

| # | Model | Change | Tests |
|---|---|---|---|
| A | Ridge | + log MSRP, matched within 2 model years | original sticker price |
| B | Ridge | + log MSRP, within 7 years | approximate price for more cars |
| C | Ridge | + one age slope per brand | brand-specific depreciation |
| D | Ridge | splines for age and log mileage instead of squared terms | curve shape |
| E | Ridge | + 0/1 column per word in the model name | trim words |
| F | Ridge | B + D + E | **final linear model** |
| G | Gradient boosting | parsed features (same information as row 5) | nonlinear, no feature engineering |
| H | Gradient boosting | + log MSRP (same information as F) | linear vs. nonlinear |
| I | Gradient boosting | H without the exact model name | interactions vs. memorizing names |

Every experiment is also scored on 25 paired folds (5-fold CV repeated five times) against row 5 and row F. Boosting gets the parsed numbers (trees only use their order) and target-encodes the model family and name, which have more values than its trees can split on.

## Interpreting the results

### Figures (`report/figures/`)

- **`alpha_tuning.png`**: validation error (lower is better) vs. the Ridge penalty α for experiments 4 and 5. Each dashed line is the OLS model with the same features (no penalty). Too little penalty overfits, too much underfits; the circle marks the α we chose.
- **`pred_vs_actual.png`**, **`pred_vs_actual_final.png`**: one dot per test car, actual price (x) vs. predicted price (y), for row 5 and row F. Dots on the dashed line are perfect predictions; the farther from the line, the bigger the % error.
- **`error_vs_price.png`**: row F's error on each test car, as a % of its price.
- **`learning_curve.png`**: test R² of rows 5 and F trained on growing subsets of the cars.
- **`depreciation.png`**, **`brand_depreciation.png`**: how row F prices age (with 95% bootstrap ranges), and value kept from age 3 to 10 by brand (row C).
- **`gbm_tuning.png`**: validation error vs. number of trees for rows G–I; the dashed line is row F.
- **`importance.png`**: drop in test R² when one column is shuffled, for rows F and H.
- **`partial_dependence.png`**: average predicted price when every test car is set to the same age or mileage, for rows F and H.

### Tables (`code/results/`)

`final.json` (from `train_final.py`) holds every number in the final report: each experiment's scores, including `gain`/`wins` against row 5 and `gain_F`/`wins_F` against row F over the 25 paired folds; bootstrap ranges for test-set differences (`test_diff`); the error analysis; the bootstrap effect estimates; and the boosting settings, importances and partial dependence (`gbm`).

`results.csv` (from `train_used_cars.py`) has one row per baseline experiment.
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

`train_used_cars.py` also prints these tables, the median-price baseline, and how often experiment 1 predicts an impossible price.
