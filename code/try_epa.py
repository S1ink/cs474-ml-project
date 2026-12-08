"""
Do the EPA features (body type, drivetrain, MPG; see epa.py) improve our models?

Compares the final linear model (experiment 5) and the main GBM (experiment 6)
with and without the EPA columns, plus each EPA column added to Ridge on its
own. Same split, same CV folds and same tuning as train_used_cars.py (Ridge's
alpha and GBM's tree settings are re-tuned on the validation set for every
feature set). Prints a table; writes nothing.

Run from the repository root:  python code/epa.py   (once, to build the EPA columns)
                               python code/try_epa.py   (~1 minute)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import gbm
from epa import EPA_CATEGORICAL, EPA_NUMERIC, load_with_epa
from modeling import ALPHAS, cv_score, load_clean, log_price, make_pipeline, metrics, split, tune_alpha
from train_used_cars import CATEGORICAL, DATA_PATH, PARSED, TRANSFORMED


def ridge_factory(num, cat, train, val):
    alpha, _ = tune_alpha(lambda a: make_pipeline(num, cat, Ridge(alpha=a)), ALPHAS, train, val)
    return lambda: make_pipeline(num, cat, Ridge(alpha=alpha)), f'a={alpha:g}'


def gbm_factory(num, cat, train, val):
    params, _ = gbm.tune_gbm(num, cat, train, val)
    return lambda: gbm.make_gbm_pipeline(num, cat, **params), f"n={params['max_iter']}"


def main():
    df = load_with_epa(load_clean(DATA_PATH))
    train, val, test = split(df)
    trainval = pd.concat([train, val])
    matched = df['body'].notna().mean()
    print(f"{len(df)} cars; EPA match for {matched:.1%}, drivetrain known for {df['drive'].notna().mean():.1%}\n")

    runs = {
        '5 Ridge':                  (ridge_factory, TRANSFORMED, CATEGORICAL),
        '5 Ridge + body':           (ridge_factory, TRANSFORMED, CATEGORICAL + ['body']),
        '5 Ridge + drive':          (ridge_factory, TRANSFORMED, CATEGORICAL + ['drive']),
        '5 Ridge + mpg':            (ridge_factory, TRANSFORMED + ['mpg'], CATEGORICAL),
        '5 Ridge + all EPA':        (ridge_factory, TRANSFORMED + EPA_NUMERIC, CATEGORICAL + EPA_CATEGORICAL),
        '6 GBM':                    (gbm_factory, PARSED, CATEGORICAL),
        '6 GBM + all EPA':          (gbm_factory, PARSED + EPA_NUMERIC, CATEGORICAL + EPA_CATEGORICAL),
    }
    print(f"{'model':<22}{'tuned':>10}{'CV R^2':>17}{'test R^2':>10}{'median $':>10}{'MAPE %':>8}")
    for name, (factory, num, cat) in runs.items():
        make, tuned = factory(num, cat, train, val)
        mean, std = cv_score(make, trainval)
        t = metrics(log_price(test), make().fit(trainval, log_price(trainval)).predict(test))
        print(f"{name:<22}{tuned:>10}{mean:>10.3f} +/- {std:.3f}{t['r2_log']:>10.3f}"
              f"{t['median_ae_$']:>10,.0f}{t['mape_%']:>8.1f}", flush=True)


if __name__ == '__main__':
    main()
