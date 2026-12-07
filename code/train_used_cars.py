"""
Used vehicle price prediction: the experiments behind our preliminary model.

Input: data/processed/used_cars_clean.csv (made by preprocess.py), 4,008 cars
with the text columns already parsed into numbers and categories.

What this script does
---------------------
1. Split the cars 70 / 15 / 15 into train / validation / test.
2. Train five linear models (EXPERIMENTS below). Each one changes one thing
   from an earlier one, so the change in score measures what that thing is
   worth:
     - predicting log(price) instead of price            (1 -> 2)
     - transforming the numeric features                 (2 -> 3, 4 -> 5)
     - Ridge regularization instead of plain OLS          (2 -> 4, 3 -> 5)
   Ridge's penalty alpha is tuned on the validation set.
   Then train gradient boosting models (GBM_EXPERIMENTS, see gbm.py) on the
   same split, to measure what a nonlinear model gains over the linear ones;
   their tree settings are also tuned on the validation set.
3. Re-score every experiment with 5-fold cross-validation (CV) on train+val;
   the linear experiment with the best mean CV score is the final model.
4. Score every experiment once on the held-out test set (refit on train+val).
5. Save the results table to code/results/ and the figures to report/figures/.

Run from the repository root:  python code/train_used_cars.py   (~1.5 minutes on 12 cores)
"""

import os
import numpy as np
import pandas as pd

import gbm
from modeling import (MedianBaseline, build_experiments, cv_score, find, load_clean, log_price,
                      metrics, print_table, split)
from plots import (plot_alpha_curves, plot_gbm_tuning, plot_importance, plot_partial_dependence,
                   plot_pred_vs_actual)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, '..', 'data', 'processed', 'used_cars_clean.csv')
OUT_DIR = os.path.join(HERE, 'results')
FIG_DIR = os.path.join(HERE, '..', 'report', 'figures')

# ---------------------------------------------------------------- features
# Every column of used_cars_clean.csv except the target `price` is listed here.

# Numbers and flags parsed out of the text columns, with no further transformation.
PARSED = ['age', 'miles', 'hp', 'liters', 'cylinders', 'turbo', 'n_speeds',
          'accident', 'clean_title', 'electric']
# The same, with mileage on a log scale plus second-order terms that let the
# depreciation curve bend (see preprocess.py).
TRANSFORMED = ['age', 'log_miles', 'hp', 'liters', 'cylinders', 'turbo', 'n_speeds',
               'accident', 'clean_title', 'electric',
               'age_sq', 'log_miles_sq', 'age_x_log_miles']
# Categorical features, one-hot encoded. `model` (the exact trim, ~1,900 values,
# most seen once) and `family` (the model line, e.g. "BMW M3") identify the car.
CATEGORICAL = ['brand', 'fuel', 'trans_type', 'family', 'model']

# ---------------------------------------------------------------- experiments
# name: (kind, target, numeric features, categorical features); see
# modeling.build_experiments. The number at the start of each name is the row
# number used in the report.
EXPERIMENTS = {
    '1 OLS, parsed features, $ target':   ('ols', 'dollar', PARSED, CATEGORICAL),
    '2 OLS, parsed features, log target': ('ols', 'log', PARSED, CATEGORICAL),
    '3 OLS, transformed features':        ('ols', 'log', TRANSFORMED, CATEGORICAL),
    '4 Ridge, parsed features':           ('ridge', 'log', PARSED, CATEGORICAL),
    '5 Ridge, transformed features':      ('ridge', 'log', TRANSFORMED, CATEGORICAL),
}
DOLLAR_EXPERIMENT = '1 OLS, parsed features, $ target'
# Each Ridge experiment and the OLS experiment with the same features (alpha = 0).
OLS_TWIN = {'4 Ridge, parsed features': '2 OLS, parsed features, log target',
            '5 Ridge, transformed features': '3 OLS, transformed features'}

# Gradient boosting (nonlinear) experiments, all on log price.
# name: (numeric features, categorical features); see gbm.build_gbm_experiments.
#   6 vs 5  nonlinear vs. our final linear model
#   7 vs 6  without the exact model name: does GBM gain from learning interactions
#           (curved depreciation, brand x age, ...) or from memorizing model names?
#   8 vs 6  transformed numbers: should change little, since a tree only uses
#           the order of a feature's values (only age x log miles is new information)
GBM_EXPERIMENTS = {
    '6 GBM, parsed features':      (PARSED, CATEGORICAL),
    '7 GBM, no model name':        (PARSED, [c for c in CATEGORICAL if c != 'model']),
    '8 GBM, transformed features': (TRANSFORMED, CATEGORICAL),
}
# The pair compared in the interpretation figures: final linear model vs. main GBM.
COMPARE = ('5 ', '6 ')


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    df = load_clean(DATA_PATH)
    train, val, test = split(df)
    trainval = pd.concat([train, val])
    print(f"{len(df)} cars: train {len(train)}  val {len(val)}  test {len(test)}")

    # Reference point: always predicting the median price.
    base = metrics(log_price(val), MedianBaseline().fit(train, log_price(train)).predict(val))
    print(f"Median-price baseline on validation: R^2 {base['r2_log']:.3f}, "
          f"median error ${base['median_ae_$']:,.0f}, MAPE {base['mape_%']:.1f}%")

    # Step 1: fit every experiment on train, score on train AND validation.
    # Comparing the two shows overfitting: a model that scores far better on
    # train than on validation has memorized the training cars.
    exps, curves = build_experiments(EXPERIMENTS, train, val)
    linear = list(exps)
    gbm_exps, gbm_curves, gbm_chosen = gbm.build_gbm_experiments(GBM_EXPERIMENTS, train, val)
    for name, params in gbm_chosen.items():
        print(f"{name}: chose {params}")
    exps.update(gbm_exps)
    y_tr, y_val = log_price(train), log_price(val)
    train_rows, val_rows = {}, {}
    for name, make in exps.items():
        model = make().fit(train, y_tr)
        train_rows[name] = metrics(y_tr, model.predict(train))
        val_rows[name] = metrics(y_val, model.predict(val))
    print_table(train_rows, 'Train')
    print_table(val_rows, 'Validation')

    # How often the dollar-target model predicts an impossible price.
    dollar_model = exps[DOLLAR_EXPERIMENT]().fit(train, y_tr)
    print(f"\n{DOLLAR_EXPERIMENT}: predicts a price below $1,000 (clipped for scoring) for "
          f"{(dollar_model.model.predict(val) < 1_000).mean():.1%} of validation cars")

    # Step 2: re-check every experiment with 5-fold cross-validation over
    # train+val combined (still never touching test), for a less noisy ranking.
    cv = {}
    print("\n=== 5-fold CV on train+val (R^2, log price) ===")
    for name, make in exps.items():
        cv[name] = cv_score(make, trainval)
        print(f"{name:<40}{cv[name][0]:>8.3f} +/- {cv[name][1]:.3f}")
    final = max(linear, key=lambda n: cv[n][0])
    print(f"\nFinal model (best mean CV R^2 among the linear models): {final}")
    print(f"Best of all models: {max(cv, key=lambda n: cv[n][0])}")

    # Step 3: test set. Every experiment is refit on train+val (so it learns
    # from as much data as possible) and scored once on the 602 test cars.
    # Only the final model was chosen with CV; the others are for comparison.
    y_te = log_price(test)
    test_rows, test_preds, fitted = {}, {}, {}
    for name, make in exps.items():
        fitted[name] = make().fit(trainval, log_price(trainval))
        test_preds[name] = fitted[name].predict(test)
        test_rows[name] = metrics(y_te, test_preds[name])
    print_table(test_rows, 'Test (refit on train+val)')

    # Step 4: save the results table and figures.
    results = pd.DataFrame({
        'train_r2_log': [train_rows[n]['r2_log'] for n in exps],
        'val_r2_log': [val_rows[n]['r2_log'] for n in exps],
        'cv_r2_mean': [cv[n][0] for n in exps],
        'cv_r2_std': [cv[n][1] for n in exps],
    }, index=list(exps))
    results = results.join(pd.DataFrame(test_rows).T.add_prefix('test_'))
    results.to_csv(os.path.join(OUT_DIR, 'results.csv'))

    plot_pred_vs_actual(y_te, test_preds[final], os.path.join(FIG_DIR, 'pred_vs_actual.png'))
    plot_alpha_curves(curves, {ridge: (ols, val_rows[ols]['rmse_log']) for ridge, ols in OLS_TWIN.items()},
                      os.path.join(FIG_DIR, 'alpha_tuning.png'))

    # Step 5: linear vs. nonlinear. The final linear model and the main GBM,
    # both refit on train+val: what each relies on (permutation importance on
    # the test cars) and how each prices age and mileage (partial dependence).
    pair = {n: fitted[n] for n in (find(exps, p) for p in COMPARE)}
    plot_gbm_tuning(gbm_curves, (find(exps, COMPARE[0]), val_rows[find(exps, COMPARE[0])]['rmse_log']),
                    os.path.join(FIG_DIR, 'gbm_tuning.png'))
    importances = {n: gbm.permutation_importance(m, test) for n, m in pair.items()}
    print("\n=== Permutation importance on test (drop in R^2, log price) ===")
    print(f"{'column':<14}" + ''.join(f"{n[:30]:>32}" for n in pair))
    for col in sorted(gbm.SOURCE_COLUMNS, key=lambda c: -importances[find(exps, COMPARE[1])][c][0]):
        print(f"{col:<14}" + ''.join(f"{importances[n][col][0]:>32.3f}" for n in pair))
    plot_importance(importances, os.path.join(FIG_DIR, 'importance.png'))
    # Sweep the middle 98% of the cars: outside it, both models extrapolate
    # (e.g. Ridge's log-mileage terms are far outside their range at 0 miles).
    q = lambda col, p: trainval[col].quantile(p)
    sweeps = {'Age (years)': ('age', np.arange(int(q('age', 0.01)), int(q('age', 0.99)) + 1)),
              'Mileage': ('miles', np.linspace(q('miles', 0.01), q('miles', 0.99), 40))}
    plot_partial_dependence(
        {label: (grid, {n: gbm.partial_dependence(m, test, col, grid) for n, m in pair.items()})
         for label, (col, grid) in sweeps.items()},
        os.path.join(FIG_DIR, 'partial_dependence.png'))
    print(f"\nSaved results to {os.path.normpath(OUT_DIR)} and figures to {os.path.normpath(FIG_DIR)}")


if __name__ == '__main__':
    main()
