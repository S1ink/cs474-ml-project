"""
Second dataset: predicting a new car's MSRP from its specifications.

data/data.csv is the Kaggle "Car Features and MSRP" dataset (Cooper Union,
model years 1990-2017): one row per make/model/year/trim with engine,
drivetrain, body style, fuel economy, a market-category tag list, and the
manufacturer's suggested retail price (MSRP).

This script re-runs the core of the train.py study on that data, with the
same tools (same preprocessing pipeline, metrics, split, alpha tuning and
cross-validation, all imported from train.py). It answers: does the same
recipe (log target, one-hot categories, Ridge for high-cardinality model
names, second-order terms) also work for *new*-car prices, where there is no
mileage or accident history?

Two cleaning steps matter for honest numbers:
  * 715 rows are exact duplicates. With a random split a duplicate can land
    in both train and test, so the model gets "tested" on a car it has
    already seen. They're dropped.
  * For model years <= 2000 the dataset doesn't list the original MSRP;
    most of those rows carry a $2,000 placeholder. They're dropped too, so
    the target is always a real sticker price.

Even after de-duplication, many rows are near-twins (the same model and year
in several trims). So besides ordinary random-split CV we also report
GroupKFold CV grouped by model name: every model's rows are held out
together, which measures accuracy on car models the regression has never
seen, a harder and more realistic test.

Run from the repository root:  python code/car_features.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold

from train import (ALPHAS, OUT_DIR, MedianBaseline, make_pipeline, metrics,
                   print_table, split, tune_alpha, cv_score, select_final)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, '..', 'data', 'data.csv')
REF_YEAR = 2017                 # newest model year in this dataset
MIN_YEAR = 2001                 # earlier years mostly have a $2,000 placeholder MSRP
MARKET_TAGS = ['Luxury', 'Performance', 'High-Performance', 'Exotic', 'Factory Tuner',
               'Crossover', 'Hatchback', 'Flex Fuel', 'Hybrid', 'Diesel']

NUM = ['age', 'log_hp', 'cylinders', 'doors', 'highway_mpg', 'city_mpg', 'log_popularity']
TAGS = ['tag_' + t.lower().replace(' ', '_').replace('-', '_') for t in MARKET_TAGS]
CAT = ['brand', 'fuel', 'transmission', 'drive', 'size', 'style']
POLY = ['age_sq', 'log_hp_sq', 'age_x_log_hp']


def simplify_fuel(f):
    """Collapse the 10 fuel strings ("premium unleaded (required)", ...) into 6 groups."""
    f = str(f).lower()
    for key in ('electric', 'diesel', 'natural gas', 'flex-fuel'):
        if key in f:
            return key
    if 'premium' in f:
        return 'premium'
    if 'regular' in f:
        return 'regular'
    return 'unknown'


def load_features(path=DATA_PATH):
    """Read data.csv and return model-ready columns. The target is stored as 'price' (= MSRP)."""
    df = pd.read_csv(path)
    n0 = len(df)
    df = df.drop_duplicates()
    n_dup = n0 - len(df)
    df = df[df['Year'] >= MIN_YEAR].reset_index(drop=True)

    out = pd.DataFrame()
    out['price'] = df['MSRP'].astype(float)
    out['brand'] = df['Make']
    out['model'] = df['Make'] + ' ' + df['Model']
    out['age'] = REF_YEAR - df['Year']
    # HP and popularity are right-skewed (55-1001 hp; 2-5657 popularity), so
    # like mileage in train.py they enter on a log scale.
    out['log_hp'] = np.log(df['Engine HP'])
    out['cylinders'] = df['Engine Cylinders']
    out['doors'] = df['Number of Doors']
    # One Audi A6 lists 354 highway MPG (clearly 34 with a typo). Electric
    # cars legitimately report 80-130 MPGe, so only the impossible value is
    # treated as missing.
    out['highway_mpg'] = df['highway MPG'].where(df['highway MPG'] < 200)
    out['city_mpg'] = df['city mpg']
    out['log_popularity'] = np.log(df['Popularity'])
    out['age_sq'] = out['age'] ** 2
    out['log_hp_sq'] = out['log_hp'] ** 2
    out['age_x_log_hp'] = out['age'] * out['log_hp']

    out['fuel'] = df['Engine Fuel Type'].apply(simplify_fuel)
    out['transmission'] = df['Transmission Type']
    out['drive'] = df['Driven_Wheels']
    out['size'] = df['Vehicle Size']
    out['style'] = df['Vehicle Style']
    # Market Category is a comma-separated tag list ("Luxury,High-Performance"),
    # so each tag becomes its own 0/1 column rather than one categorical.
    tags = df['Market Category'].fillna('')
    for tag, col in zip(MARKET_TAGS, TAGS):
        out[col] = tags.str.split(',').apply(lambda ts, tag=tag: float(tag in ts))

    print(f"Loaded {n0} rows, dropped {n_dup} exact duplicates and "
          f"{n0 - n_dup - len(out)} rows with model year < {MIN_YEAR} -> {len(out)} cars")
    return out


def group_cv_score(model_fn, df, k=5):
    """Like train.cv_score, but all rows of a car model are held out together (GroupKFold).

    The score is then for car models the regression has never seen, not
    just for new trims/years of models it already knows.
    """
    scores = []
    for tr, te in GroupKFold(k).split(df, groups=df['model']):
        a, b = df.iloc[tr], df.iloc[te]
        m = model_fn().fit(a, np.log(a['price']))
        scores.append(metrics(np.log(b['price'].values), m.predict(b))['r2_log'])
    return np.mean(scores), np.std(scores)


def build_experiments(train, val):
    """Same ladder idea as train.py: each rung adds one idea."""
    all_num = NUM + TAGS
    exps = {
        '0 median baseline': lambda: MedianBaseline(),
        '1 OLS age+hp': lambda: make_pipeline(['age', 'log_hp'], [], LinearRegression()),
        '2 OLS numeric + tags': lambda: make_pipeline(all_num, [], LinearRegression()),
        '3 OLS all features': lambda: make_pipeline(all_num, CAT, LinearRegression()),
        '3b OLS + model': lambda: make_pipeline(all_num, CAT + ['model'], LinearRegression(), 1),
    }
    variants = {
        '4 Ridge': lambda a: make_pipeline(all_num, CAT, Ridge(alpha=a)),
        '5 Ridge + model': lambda a: make_pipeline(all_num, CAT + ['model'], Ridge(alpha=a), 1),
        '6 #5 + 2nd-order terms': lambda a: make_pipeline(all_num + POLY, CAT + ['model'], Ridge(alpha=a), 1),
    }
    for name, make in variants.items():
        a, _ = tune_alpha(make, ALPHAS, train, val)
        exps[f'{name} (a={a:g})'] = (lambda make=make, a=a: make(a))
    return exps


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_features()
    train, val, test = split(df)
    trainval = pd.concat([train, val])
    print(f"train {len(train)}  val {len(val)}  test {len(test)}")

    exps = build_experiments(train, val)
    y_val = np.log(val['price'].values)
    val_rows = {n: metrics(y_val, make().fit(train, np.log(train['price'])).predict(val))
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
    y_te = np.log(test['price'].values)
    test_rows = {}
    for name in ['3 OLS all features', best]:
        m = exps[name]().fit(trainval, np.log(trainval['price']))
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
