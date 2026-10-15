"""
Second dataset: predicting a new car's MSRP from its specifications.

Input: data/processed/new_cars_clean.csv (made by preprocess.py from the Kaggle
"Car Features and MSRP" dataset), 9,831 cars from model years 2001-2017, with
duplicates and $2,000 placeholder prices already removed. The target column
`price` is the MSRP.

This re-runs the core of the used-car study with the same tools (pipeline,
metrics, split, alpha tuning, cross-validation, one-standard-error rule, all in
modeling.py). It answers: does the same recipe (log target, one-hot categories,
Ridge for high-cardinality model names, second-order terms) also work for *new*
car prices, where there is no mileage or accident history?

Many rows are near-twins (the same model and year in several trims). So besides
ordinary random-split CV we also report GroupKFold CV grouped by model name:
every model's rows are held out together, which measures accuracy on car models
the regression has never seen, a harder and more realistic test.

Run from the repository root:  python code/train_new_cars.py
"""

import os
import pandas as pd

from modeling import (build_experiments, cv_score, find, group_cv_score, load_clean, log_price,
                      metrics, print_table, select_final, split)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, '..', 'data', 'processed', 'new_cars_clean.csv')
OUT_DIR = os.path.join(HERE, 'results')

# ---------------------------------------------------------------- features
# Every column of new_cars_clean.csv except the target `price` is listed here.

NUMERIC = ['age', 'log_hp', 'cylinders', 'doors', 'highway_mpg', 'city_mpg', 'log_popularity']
TAGS = ['tag_luxury', 'tag_performance', 'tag_high_performance', 'tag_exotic',   # 0/1 market-
        'tag_factory_tuner', 'tag_crossover', 'tag_hatchback', 'tag_flex_fuel',  # category tags
        'tag_hybrid', 'tag_diesel']
SECOND_ORDER = ['age_sq', 'log_hp_sq', 'age_x_log_hp']
CATEGORICAL = ['brand', 'fuel', 'transmission', 'drive', 'size', 'style']
MODEL = ['model']

# Same ladder idea as train_used_cars.py: each rung adds one idea.
EXPERIMENTS = {
    '0 median baseline':           ('baseline', [], []),
    '1 OLS age+hp':                ('ols', ['age', 'log_hp'], []),
    '2 OLS numeric + tags':        ('ols', NUMERIC + TAGS, []),
    '3 OLS all features':          ('ols', NUMERIC + TAGS, CATEGORICAL),
    '3b OLS + model':              ('ols', NUMERIC + TAGS, CATEGORICAL + MODEL),
    '4 Ridge':                     ('ridge', NUMERIC + TAGS, CATEGORICAL),
    '5 Ridge + model':             ('ridge', NUMERIC + TAGS, CATEGORICAL + MODEL),
    '6 #5 + 2nd-order terms':      ('ridge', NUMERIC + TAGS + SECOND_ORDER, CATEGORICAL + MODEL),
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_clean(DATA_PATH)
    train, val, test = split(df)
    trainval = pd.concat([train, val])
    print(f"{len(df)} cars: train {len(train)}  val {len(val)}  test {len(test)}")

    exps, _ = build_experiments(EXPERIMENTS, train, val)
    y_val = log_price(val)
    val_rows = {n: metrics(y_val, make().fit(train, log_price(train)).predict(val))
                for n, make in exps.items()}
    print_table(val_rows, 'Car Features & MSRP: validation')

    print("\n=== 5-fold CV on train+val (R^2, log MSRP) ===")
    print(f"{'model':<40}{'random folds':>16}{'unseen models':>18}")
    cv, gcv = {}, {}
    for name, make in exps.items():
        cv[name] = cv_score(make, trainval)
        gcv[name] = group_cv_score(make, trainval)
        print(f"{name:<40}{cv[name][0]:>8.3f} +/- {cv[name][1]:.3f}"
              f"{gcv[name][0]:>10.3f} +/- {gcv[name][1]:.3f}")

    best = select_final(cv)
    y_te = log_price(test)
    test_rows = {}
    for name in [find(exps, '3 OLS'), best]:
        m = exps[name]().fit(trainval, log_price(trainval))
        test_rows[name] = metrics(y_te, m.predict(test))
    print_table(test_rows, f'Car Features & MSRP: test (refit on train+val); final = {best}')

    results = pd.DataFrame(val_rows).T.add_prefix('val_')
    results['cv_r2_mean'] = [cv[n][0] for n in results.index]
    results['cv_r2_std'] = [cv[n][1] for n in results.index]
    results['group_cv_r2_mean'] = [gcv[n][0] for n in results.index]
    results['group_cv_r2_std'] = [gcv[n][1] for n in results.index]
    results.to_csv(os.path.join(OUT_DIR, 'msrp_val_results.csv'))
    pd.DataFrame(test_rows).T.to_csv(os.path.join(OUT_DIR, 'msrp_test_results.csv'))
    print(f"\nSaved results to {os.path.normpath(OUT_DIR)}")


if __name__ == '__main__':
    main()
