"""
Used vehicle price prediction: the main linear-regression experiments.

Input: data/processed/used_cars_clean.csv (made by preprocess.py), 4,008 cars,
already cleaned and with every feature below already computed.

What this script does
---------------------
1. Split the cars 70 / 15 / 15 into train / validation / test.
2. Train a ladder of increasingly capable models (EXPERIMENTS below). Each
   rung adds one idea to an earlier one, so the change in score between rungs
   measures what that idea is worth. Ridge penalties are tuned on validation.
3. Check that our own gradient-descent linear regression matches sklearn's.
4. Re-score every experiment with 5-fold cross-validation (CV) on train+val,
   and choose the final model with the one-standard-error rule.
5. Score the final model, plain OLS and the nonlinear reference once on the
   held-out test set, then look at the biggest misses and the coefficients.
6. Save tables to code/results/ and the report's figures to report/figures/.

Run from the repository root:  python code/train_used_cars.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from gd import LinearRegressionGD
from modeling import (build_experiments, cv_score, find, is_reference, load_clean, log_price,
                      make_pipeline, metrics, print_table, select_final, split, top_coefficients)
from plots import plot_alpha_curves, plot_pred_vs_actual

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, '..', 'data', 'processed', 'used_cars_clean.csv')
OUT_DIR = os.path.join(HERE, 'results')
FIG_DIR = os.path.join(HERE, '..', 'report', 'figures')

# ---------------------------------------------------------------- features
# Every column of used_cars_clean.csv except the target `price` is listed here.

# numeric features (missing values are filled with the training median)
AGE_MILES = ['age', 'log_miles']                                   # the two strongest signals
ENGINE = ['hp', 'liters', 'cylinders', 'turbo', 'n_speeds']        # parsed from engine/transmission text
FLAGS = ['accident', 'clean_title', 'electric']                    # 0/1 yes-no features
SECOND_ORDER = ['age_sq', 'log_miles_sq', 'age_x_log_miles']       # let depreciation curve
MSRP = ['log_msrp']                                                # original sticker price (1/3 of cars)
NUMERIC = AGE_MILES + ENGINE + FLAGS

# categorical features (one-hot encoded)
BASIC_CAT = ['brand', 'fuel', 'trans_type']                        # few distinct values
MODEL = ['model']                                                  # exact model/trim, ~1,900 values
FAMILY = ['family']                                                # model line, e.g. "BMW M3"
COLORS = ['ext_col', 'int_col']

# ---------------------------------------------------------------- experiments
# name: (kind, numeric features, categorical features); kinds are explained in
# modeling.build_experiments. The number at the start of each name is the
# row number used in the report.
#
#   0      the floor: no features at all
#   1-3    plain linear regression (OLS), adding one feature group at a time
#   3b     OLS + the exact model name: ~1,600 columns for 2,805 cars, most
#          model names seen once -> OLS memorizes the training cars (overfits)
#   4-6    the same with Ridge (L2 penalty on the weights), which fixes 3b;
#          6 tests whether colors add anything
#   7-9    improvements on 5: model family, second-order terms, original MSRP
#   R      gradient boosting, a nonlinear reference (never the final model)
EXPERIMENTS = {
    '0 median baseline':                  ('baseline', [], []),
    '1 OLS age+miles':                    ('ols', AGE_MILES, []),
    '2 OLS numeric only':                 ('ols', NUMERIC, []),
    '3 OLS all features':                 ('ols', NUMERIC, BASIC_CAT),
    '3b OLS + model':                     ('ols', NUMERIC, BASIC_CAT + MODEL),
    '4 Ridge':                            ('ridge', NUMERIC, BASIC_CAT),
    '5 Ridge + model':                    ('ridge', NUMERIC, BASIC_CAT + MODEL),
    '6 Ridge + model + colors':           ('ridge', NUMERIC, BASIC_CAT + MODEL + COLORS),
    '7 Ridge + family + model':           ('ridge', NUMERIC, BASIC_CAT + FAMILY + MODEL),
    '8 #7 + 2nd-order terms':             ('ridge', NUMERIC + SECOND_ORDER, BASIC_CAT + FAMILY + MODEL),
    '9 #8 + original MSRP':               ('ridge', NUMERIC + SECOND_ORDER + MSRP, BASIC_CAT + FAMILY + MODEL),
    'R gradient boosting (nonlinear ref.)': ('boost', NUMERIC, BASIC_CAT),
}


def gradient_descent_check(train, val):
    """Fit experiment 3's features with our gradient descent (gd.py) and with sklearn's OLS.

    Both minimize the same convex loss, so they must reach the same weights.
    J* is the objective at sklearn's closed-form solution, i.e. the value
    gradient descent should converge to.
    """
    y = log_price(train)
    ours = make_pipeline(NUMERIC, BASIC_CAT, LinearRegressionGD()).fit(train, y)
    ref = make_pipeline(NUMERIC, BASIC_CAT, LinearRegression()).fit(train, y)
    gd = ours.named_steps['reg']
    resid = y - ref.predict(train)
    j_star = resid @ resid / (2 * len(y))
    diff = np.abs(ours.predict(val) - ref.predict(val)).max()
    print(f"\nGradient descent vs. sklearn OLS: {gd.n_iter_} iterations, "
          f"final loss gap {gd.loss_history_[-1] - j_star:.1e}, "
          f"max |prediction difference| on validation = {diff:.2e} (log price)")
    return diff


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    df = load_clean(DATA_PATH)
    train, val, test = split(df)
    trainval = pd.concat([train, val])
    print(f"{len(df)} cars: train {len(train)}  val {len(val)}  test {len(test)}; "
          f"original MSRP available for {df['log_msrp'].notna().sum()}")

    # Step 1: fit every experiment on train, score on train AND validation.
    # Comparing the two shows overfitting: a model that scores far better on
    # train than on validation has memorized the training cars.
    exps, curves = build_experiments(EXPERIMENTS, train, val)
    y_tr, y_val = log_price(train), log_price(val)
    train_rows, val_rows = {}, {}
    for name, make in exps.items():
        model = make().fit(train, y_tr)
        train_rows[name] = metrics(y_tr, model.predict(train))
        val_rows[name] = metrics(y_val, model.predict(val))
    print_table(train_rows, 'Train')
    print_table(val_rows, 'Validation')

    gradient_descent_check(train, val)

    # Step 2: re-check every experiment with 5-fold cross-validation over
    # train+val combined (still never touching test), for a less noisy ranking.
    cv = {}
    print("\n=== 5-fold CV on train+val (R^2, log price) ===")
    for name, make in exps.items():
        cv[name] = cv_score(make, trainval)
        print(f"{name:<40}{cv[name][0]:>8.3f} +/- {cv[name][1]:.3f}")

    # Step 3: final test evaluation of the linear model chosen by CV with the
    # one-standard-error rule. It's refit on train+val so the final model
    # learns from as much data as possible; the test set is used once for it.
    # Plain OLS and the nonlinear reference are scored on test too, for
    # comparison only. They play no part in the choice.
    best = select_final(cv)
    top = max((n for n in cv if not is_reference(n)), key=lambda n: cv[n][0])
    print(f"\nBest CV mean: {top} ({cv[top][0]:.3f} +/- {cv[top][1]:.3f}); "
          f"simplest within 1 std: {best} ({cv[best][0]:.3f})")
    y_te = log_price(test)
    ols = find(exps, '3 OLS')
    test_rows, test_preds = {}, {}
    for name in [ols, best] + [n for n in exps if is_reference(n)]:
        m = exps[name]().fit(trainval, log_price(trainval))
        test_preds[name] = m.predict(test)
        test_rows[name] = metrics(y_te, test_preds[name])
    print_table(test_rows, f'Test (refit on train+val); final model = {best}')

    pred_te = test_preds[best]
    unseen_model = (~test['model'].isin(trainval['model'])).mean()
    unseen_family = (~test['family'].isin(trainval['family'])).mean()
    print(f"\nTest cars whose exact model never appears in train+val: {unseen_model:.0%}; "
          f"whose family never appears: {unseen_family:.0%}")

    # Step 4: error analysis, the final model's biggest misses on the test set.
    err = test.assign(predicted=np.exp(pred_te), log_error=pred_te - y_te)
    worst = err.reindex(err['log_error'].abs().sort_values(ascending=False).index).head(10)
    print("\nLargest test misses (final model):")
    print(worst[['brand', 'model', 'age', 'price', 'predicted', 'log_error']]
          .to_string(index=False, float_format=lambda v: f'{v:,.2f}'))
    worst.to_csv(os.path.join(OUT_DIR, 'worst_test_predictions.csv'), index=False)

    # Step 5: interpretation. Coefficients of the Ridge model without model
    # names are the interpretable ones; with ~1,900 model columns, the top
    # coefficients are just individual rare cars rather than general trends.
    interp = find(exps, '4 Ridge')
    interp_model = exps[interp]().fit(trainval, log_price(trainval))
    print(f"\nLargest coefficients ({interp}), effect on log(price) per std / category:")
    for feat, c in top_coefficients(interp_model, k=20):
        print(f"  {feat:<45}{c:>+8.3f}  ({100 * (np.exp(c) - 1):+.0f}% price)")
    names = interp_model.named_steps['prep'].get_feature_names_out()
    coefs = pd.Series(interp_model.named_steps['reg'].coef_, index=names)
    # Undo the standardization for the numeric features: coefficient / std is
    # the effect of +1 unit (1 year, 1 hp, flag 0 -> 1, ...), which is easier
    # to read than "per standard deviation".
    scale = interp_model.named_steps['prep'].named_transformers_['num'].named_steps['scale'].scale_
    num_coefs = coefs[coefs.index.str.startswith('num__')]
    print("Numeric coefficients (per std, and per unit of the raw feature):")
    for (feat, c), s in sorted(zip(num_coefs.items(), scale), key=lambda t: t[0][1]):
        print(f"  {feat:<45}{c:>+8.3f}  ({100 * (np.exp(c) - 1):+.0f}% per std)   "
              f"1 std = {s:.3g}   ({100 * (np.exp(c / s) - 1):+.1f}% per unit)")
    coefs.to_csv(os.path.join(OUT_DIR, 'ridge_coefficients.csv'), header=['coef_log_price'])

    # Step 6: save tables and figures.
    results = pd.DataFrame(val_rows).T.add_prefix('val_')
    results.insert(0, 'train_r2_log', [train_rows[n]['r2_log'] for n in results.index])
    results['cv_r2_mean'] = [cv[n][0] for n in results.index]
    results['cv_r2_std'] = [cv[n][1] for n in results.index]
    results.to_csv(os.path.join(OUT_DIR, 'val_results.csv'))
    pd.DataFrame(test_rows).T.to_csv(os.path.join(OUT_DIR, 'test_results.csv'))

    plot_pred_vs_actual(y_te, pred_te, f'Test set: {best}',
                        os.path.join(FIG_DIR, 'pred_vs_actual.png'))
    plot_alpha_curves({k: curves[k] for k in ['5 Ridge + model', '8 #7 + 2nd-order terms']},
                      val_rows['3b OLS + model']['rmse_log'], '3b OLS + model (no penalty)',
                      os.path.join(FIG_DIR, 'alpha_tuning.png'))
    print(f"\nSaved results to {os.path.normpath(OUT_DIR)} and figures to {os.path.normpath(FIG_DIR)}")


if __name__ == '__main__':
    main()
