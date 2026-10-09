"""
Used vehicle price prediction -- linear regression experiments.

Overview of what this script does
---------------------------------
1. Load the Kaggle used-car listings and turn the raw text columns
   ("51,000 mi.", "300.0HP 3.7L V6 ...", "$10,300") into clean numbers and
   categories the models can use ("feature engineering").
2. Split the cars into three groups:
     - train (70%):      the models learn their coefficients from these cars
     - validation (15%): used to make choices (e.g. how much regularization)
     - test (15%):       touched once at the very end to report a final,
                         honest score on cars no decision was based on
3. Train a sequence of increasingly capable models ("experiments 0-8").
   Each one adds one idea to the previous one, so the improvement from row to
   row of the results table tells us how much that idea is worth.
4. Score every model with several error metrics, re-check the scores with
   5-fold cross-validation, and evaluate the best model on the test set.

Every model predicts log(price) instead of price
------------------------------------------------
Prices range from $2,000 to $1.95M and most cars are cheap with a long tail
of expensive ones. A linear model fit to raw dollars would spend all its
effort on the few supercars (a $100k miss on a Ferrari outweighs a hundred
$5k misses on Civics). On the log scale, a fixed error means a fixed
*percentage* error, which is how people actually think about car prices
("this car is 20% overpriced"). It also turns multiplicative effects
("each year of age knocks ~X% off the price") into additive ones, which is
exactly what a linear model can represent. Predictions are converted back
to dollars with exp() when we report dollar errors.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, '..', 'data', 'used_cars.csv')
OUT_DIR = os.path.join(HERE, 'results')

# Fixing the random seed makes the train/val/test split (and the CV folds)
# identical on every run, so results are reproducible and comparable.
SEED = 474
REF_YEAR = 2024             # newest model year in the dataset; age = REF_YEAR - model_year
MAX_PRICE = 2_500_000       # drops the $2.95M 2005 Maserati typo, keeps the $1.95M Veyron

# Candidate regularization strengths ("alpha") to try for Ridge and Lasso.
# Alpha controls how hard the model is pushed toward small coefficients:
# alpha -> 0 behaves like plain linear regression, large alpha shrinks every
# coefficient toward 0 (a simpler, more "cautious" model). We don't know the
# right value in advance, so we try a grid spaced roughly x3 apart and let
# the validation set pick. Lasso's penalty is scaled differently from
# Ridge's, so it needs a much smaller range.
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
LASSO_ALPHAS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

# EV listings often have a blank fuel_type / engine field, so brands that only
# make EVs are marked electric directly.
EV_BRANDS = {'Tesla', 'Rivian', 'Lucid', 'Polestar'}

# Feature groups. The experiments add these groups one at a time.
#   numeric features   = a single number per car (age, horsepower, ...)
#   categorical ones   = a label from a fixed set (brand, fuel type, ...)
BASE_NUM = ['age', 'log_miles']                                    # the two strongest signals
ENGINE_NUM = ['hp', 'liters', 'cylinders', 'turbo', 'n_speeds']    # parsed from engine/transmission text
FLAGS = ['accident', 'clean_title', 'electric']                    # 0/1 yes-no features
BASE_CAT = ['brand', 'fuel', 'trans_type']                         # low-cardinality categories


# ---------------------------------------------------------------- data loading

def first_number(s, patterns):
    """Return the first numeric capture that matches any of the regex patterns.

    The engine column is free text written in many styles, e.g.
        "300.0HP 3.7L V6 Cylinder Engine Flex Fuel Capability"
        "3.5 Liter DOHC"
        "2.0L I4 16V GDI DOHC Turbo"
    so each value (horsepower, liters, cylinders) is pulled out with a list
    of regular expressions tried in order. If none match, the value is
    recorded as missing (NaN) and filled in later by the imputer.
    """
    for pat in patterns:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return np.nan


def trans_type(t):
    """Collapse the 62 distinct transmission strings into a handful of types.

    "8-Speed A/T", "Automatic", "Transmission w/Dual Shift Mode" all mean an
    automatic; keeping them as separate categories would split the same
    information across many rarely-seen labels.
    """
    t = t.lower()
    if 'cvt' in t or 'variable' in t:
        return 'cvt'
    if 'single-speed' in t or 'fixed gear' in t:
        return 'single'
    if 'm/t' in t or 'manual' in t:
        return 'manual'
    if 'a/t' in t or 'auto' in t or 'dual shift' in t or 'dct' in t:
        return 'auto'
    return 'other'


def load_data(path=DATA_PATH):
    """Read the raw CSV and return one clean row per car with model-ready columns."""
    # keep_default_na=False keeps blanks as '' so we can decide per column what a blank means.
    df = pd.read_csv(path, keep_default_na=False)
    # '–' and 'not supported' are the dataset's own placeholders for "unknown".
    df = df.replace({'–': '', 'not supported': ''})

    out = pd.DataFrame()
    out['price'] = df['price'].str.replace(r'[$,]', '', regex=True).astype(float)
    out['brand'] = df['brand']
    out['model'] = df['model']

    # Age rather than model year: same information, but "0 = brand new" is
    # easier to read in the coefficients.
    out['age'] = REF_YEAR - df['model_year']

    # Mileage is log-transformed: the first 20k miles cost a car much more
    # value than going from 150k to 170k, and log captures that diminishing
    # effect. log1p(x) = log(1 + x) so 0-mile cars don't produce log(0).
    miles = df['milage'].str.replace(r'[^0-9]', '', regex=True).astype(float)
    out['log_miles'] = np.log1p(miles)

    eng = df['engine']
    out['hp'] = eng.apply(lambda s: first_number(s, [r'([\d.]+)\s*HP']))
    out['liters'] = eng.apply(lambda s: first_number(s, [r'(\d+\.\d+)\s*L(?:iter)?\b']))
    out['cylinders'] = eng.apply(lambda s: first_number(s, [
        r'(\d+)\s*Cylinder', r'\b[VIWH](\d{1,2})\b', r'(?:Straight|Flat)\s*(\d+)']))
    out['turbo'] = eng.str.contains('turbo', case=False).astype(float)

    # A car is electric if the engine text says electric (but not gas/hybrid),
    # or it's from an EV-only brand. Most blank fuel types turned out to be EVs.
    out['electric'] = (eng.str.contains('electric', case=False)
                       & ~eng.str.contains('gas|hybrid', case=False)
                       | df['brand'].isin(EV_BRANDS)).astype(float)
    fuel = df['fuel_type'].where(df['fuel_type'] != '', 'unknown')
    out['fuel'] = fuel.where(out['electric'] == 0, 'Electric')

    out['trans_type'] = df['transmission'].apply(trans_type)
    out['n_speeds'] = df['transmission'].apply(lambda s: first_number(s, [r'(\d+)-Speed']))

    # Blank accident / clean_title fields are treated as "not reported" (0).
    # This is an assumption: a blank could also mean "unknown".
    out['accident'] = (df['accident'] == 'At least 1 accident or damage reported').astype(float)
    out['clean_title'] = (df['clean_title'] == 'Yes').astype(float)
    out['ext_col'] = df['ext_col'].where(df['ext_col'] != '', 'unknown')
    out['int_col'] = df['int_col'].where(df['int_col'] != '', 'unknown')

    # Remove the single listing that is clearly a data-entry error (a 2005
    # Maserati at $2.95M). One absurd point like this can drag a linear
    # model's coefficients noticeably.
    n = len(out)
    out = out[out['price'] < MAX_PRICE].reset_index(drop=True)
    print(f"Loaded {n} rows, dropped {n - len(out)} price outlier(s)")
    return out


def split(df):
    """70 / 15 / 15 train / val / test split.

    Done in two steps: carve off 30% of the cars, then cut that 30% in half.
    Rows are shuffled first (with the fixed SEED), so each split is a random
    sample of the whole dataset.
    """
    train, rest = train_test_split(df, test_size=0.30, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED)
    return train, val, test


# ---------------------------------------------------------------- models

def make_pipeline(num, cat, reg, min_freq=5):
    """Build preprocessing + regression as one object, then fit `reg` on log(price).

    A scikit-learn Pipeline chains steps so that calling .fit() runs them in
    order and calling .predict() applies the *same* transformations to new
    data. Crucially, every preprocessing statistic (medians, means, std devs,
    the list of categories) is learned from the training data only. If we
    computed them on the whole dataset first, information about the
    validation/test cars would leak into training and make scores look
    better than they really are ("data leakage").

    Steps:
      numeric columns `num`:
        1. SimpleImputer(median, add_indicator=True)
           Linear regression can't handle missing values, so a missing
           horsepower is replaced with the median horsepower. add_indicator
           adds an extra 0/1 column "hp was missing" so the model can learn
           whether missingness itself says something about price.
        2. StandardScaler
           Rescales each column to mean 0, std 1. Without this, horsepower
           (~100-700) and turbo (0/1) live on wildly different scales, which
           (a) makes coefficients incomparable and (b) makes Ridge/Lasso
           penalize them unfairly, because the penalty is on coefficient
           size. After scaling, a coefficient means "effect of a 1 standard
           deviation change in this feature".

      categorical columns `cat`:
        OneHotEncoder turns a label into 0/1 columns, one per category,
        e.g. brand=BMW -> [brand_BMW=1, brand_Ford=0, brand_Toyota=0, ...].
        Each category then gets its own coefficient (its own price bump).
        min_frequency=min_freq lumps categories seen fewer than min_freq
        times in training into a shared "infrequent" column, since a
        coefficient learned from 1-2 cars is mostly noise.
        handle_unknown='infrequent_if_exist' means a category that never
        appeared in training (e.g. a car model only in the test set) is
        treated as "infrequent" instead of crashing.

      final step `reg`: the regression model (LinearRegression / Ridge / Lasso).
    """
    steps = []
    if num:
        steps.append(('num', Pipeline([
            ('impute', SimpleImputer(strategy='median', add_indicator=True)),
            ('scale', StandardScaler()),
        ]), num))
    if cat:
        steps.append(('cat', OneHotEncoder(handle_unknown='infrequent_if_exist',
                                           min_frequency=min_freq,
                                           sparse_output=False), cat))
    return Pipeline([('prep', ColumnTransformer(steps)), ('reg', reg)])


class MedianBaseline:
    """Predicts the median training log-price for every example.

    This "model" ignores every feature. It's the floor: any real model must
    beat it, and the gap tells us how much the features are actually worth.
    """

    def fit(self, X, y):
        self.m = np.median(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


def metrics(y_log, pred_log):
    """Score predictions. Inputs are log-prices; dollar metrics convert back with exp().

    r2_log      R-squared on log price: fraction of the variation in
                (log) prices the model explains. 1.0 = perfect, 0.0 = no
                better than always guessing the average, < 0 = worse than that.
    rmse_log    Root mean squared error on log price. Roughly a "typical
                percentage error": 0.30 means predictions are typically off
                by a factor of about e^0.30 = 1.35 (~30%). Squaring makes it
                punish big misses heavily. This is what alpha is tuned on.
    mae_$       Mean absolute error in dollars: average size of a miss.
                Pulled up by a few large misses on very expensive cars.
    median_ae_$ Median absolute error in dollars: the "typical car" miss;
                half of all predictions are closer than this.
    mape_%      Mean absolute percentage error: average miss as a % of the
                car's true price, so a $3k miss on a $10k car counts the
                same as a $30k miss on a $100k car.
    """
    price, pred = np.exp(y_log), np.exp(pred_log)
    ss_res = np.sum((y_log - pred_log) ** 2)
    ss_tot = np.sum((y_log - y_log.mean()) ** 2)
    return {
        'r2_log': 1 - ss_res / ss_tot,
        'rmse_log': np.sqrt(np.mean((y_log - pred_log) ** 2)),
        'mae_$': np.mean(np.abs(price - pred)),
        'median_ae_$': np.median(np.abs(price - pred)),
        'mape_%': 100 * np.mean(np.abs(price - pred) / price),
    }


def tune_alpha(make, alphas, train, val):
    """Pick the regularization strength with the lowest validation RMSE (log space).

    This is "hyperparameter tuning": alpha isn't learned by .fit() itself,
    so we fit one model per candidate alpha on the training set, score each
    on the validation set, and keep the best. The validation set is used
    here precisely so that the test set stays untouched.
    """
    best = None
    for a in alphas:
        model = make(a).fit(train, np.log(train['price']))
        rmse = metrics(np.log(val['price'].values), model.predict(val))['rmse_log']
        if best is None or rmse < best[1]:
            best = (a, rmse)
    return best[0]


def cv_score(model_fn, df, k=5):
    """Mean / std of log-space R^2 under k-fold CV.

    k-fold cross-validation: split the data into k=5 equal chunks
    ("folds"). Train on 4 folds, score on the 5th, and repeat 5 times so
    every car is held out exactly once. The average of the 5 scores is a
    much more stable estimate than a single 600-car validation set, where
    a few lucky or unlucky cars can swing the score. The std (spread)
    across folds tells us how much of a difference between two models is
    just noise: if two models differ by less than ~1 std, treat them as tied.
    """
    scores = []
    for tr, te in KFold(k, shuffle=True, random_state=SEED).split(df):
        a, b = df.iloc[tr], df.iloc[te]
        m = model_fn().fit(a, np.log(a['price']))
        scores.append(metrics(np.log(b['price'].values), m.predict(b))['r2_log'])
    return np.mean(scores), np.std(scores)


def build_experiments(train, val):
    """Each entry: name -> zero-arg factory returning an unfitted model.

    The experiments form a ladder. Each rung changes one thing, so the change
    in score between rungs measures the value of that one thing:

      0  Median baseline       No features at all. The floor to beat.
      1  OLS age+miles         Ordinary Least Squares (plain linear
                               regression) on the two most obvious features.
                               How far does "old + driven a lot = cheap" go?
      2  OLS numeric only      + engine specs and yes/no flags. Value of
                               performance specs, accident history, EVs.
      3  OLS all features      + brand, fuel type, transmission type. Value
                               of knowing *who made* the car.
      3b OLS + model           + the specific model name (1,898 different
                               values, most seen only once). min_freq=1
                               keeps every model as its own column. Tests
                               whether plain linear regression can use a
                               feature this fine-grained without
                               "overfitting" (memorizing the training cars
                               instead of learning general patterns).

    Then the same feature sets with regularization. OLS picks the
    coefficients that minimize squared error on the training cars, nothing
    else. With thousands of one-hot columns it can fit the training set
    almost perfectly by giving a car model seen once a huge coefficient
    that exactly explains that one car's price, which generalizes badly.
    Regularization adds a penalty for large coefficients:

      Ridge (L2): minimizes  error + alpha * sum(coef^2)
          Shrinks all coefficients smoothly toward 0. A rare car model only
          gets a big coefficient if the data strongly supports it.
      Lasso (L1): minimizes  error + alpha * sum(|coef|)
          Similar, but tends to push unhelpful coefficients to *exactly* 0,
          i.e. it also does automatic feature selection.

      4  Ridge                       same features as 3
      5  Ridge + model               same features as 3b
      6  Ridge + model + colors      + exterior/interior color: do colors matter?
      7  Lasso                       same features as 3
      8  Lasso + model               same features as 3b

    For 4-8, alpha is chosen on the validation set by tune_alpha and shown
    in the experiment name, e.g. "(a=1)".
    """
    all_num = BASE_NUM + ENGINE_NUM + FLAGS
    exps = {
        '0 median baseline': lambda: MedianBaseline(),
        '1 OLS age+miles': lambda: make_pipeline(BASE_NUM, [], LinearRegression()),
        '2 OLS numeric only': lambda: make_pipeline(all_num, [], LinearRegression()),
        '3 OLS all features': lambda: make_pipeline(all_num, BASE_CAT, LinearRegression()),
        '3b OLS + model': lambda: make_pipeline(all_num, BASE_CAT + ['model'], LinearRegression(), 1),
    }

    # Helpers returning "alpha -> model" factories, so tune_alpha can try
    # each alpha on the same feature set.
    def ridge(cat, min_freq=5):
        return lambda a: make_pipeline(all_num, cat, Ridge(alpha=a), min_freq)

    def lasso(cat, min_freq=5):
        # Lasso is solved iteratively; extra iterations let it converge with many columns.
        return lambda a: make_pipeline(all_num, cat, Lasso(alpha=a, max_iter=50_000), min_freq)

    variants = {
        'Ridge': (ridge(BASE_CAT), ALPHAS),
        'Ridge + model': (ridge(BASE_CAT + ['model'], 1), ALPHAS),
        'Ridge + model + colors': (ridge(BASE_CAT + ['model', 'ext_col', 'int_col'], 1), ALPHAS),
        'Lasso': (lasso(BASE_CAT), LASSO_ALPHAS),
        'Lasso + model': (lasso(BASE_CAT + ['model'], 1), LASSO_ALPHAS),
    }
    for i, (name, (make, alphas)) in enumerate(variants.items()):
        a = tune_alpha(make, alphas, train, val)
        # make=make, a=a freezes the current loop values inside the lambda
        # (otherwise every lambda would see the last loop iteration's values).
        exps[f'{4 + i} {name} (a={a:g})'] = (lambda make=make, a=a: make(a))
    return exps


# ---------------------------------------------------------------- reporting

def print_table(rows, title):
    cols = ['r2_log', 'rmse_log', 'mae_$', 'median_ae_$', 'mape_%']
    print(f"\n=== {title} ===")
    print(f"{'model':<38}" + ''.join(f"{c:>13}" for c in cols))
    for name, r in rows.items():
        print(f"{name:<38}" + ''.join(f"{r[c]:>13.3f}" if c.endswith('log') else f"{r[c]:>13,.0f}"
                                      if c.endswith('$') else f"{r[c]:>13.1f}" for c in cols))


def top_coefficients(model, k=15):
    """The k features with the largest coefficients (by absolute value).

    Because the target is log(price), a coefficient c means "this feature
    multiplies the price by e^c", i.e. a (e^c - 1) * 100% change:
      - numeric features: per 1 standard deviation increase (they were scaled)
      - one-hot features: having that category vs. the model's baseline
    """
    names = model.named_steps['prep'].get_feature_names_out()
    coef = model.named_steps['reg'].coef_
    order = np.argsort(-np.abs(coef))[:k]
    return [(names[i], coef[i]) for i in order]


def plot_pred_vs_actual(y_log, pred_log, title, path):
    """Scatter of predicted vs. actual price. Points on the dashed line are perfect predictions.

    Log-scaled axes so cheap and expensive cars are both visible, and so the
    vertical distance from the line reads as a percentage error.
    """
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(np.exp(y_log), np.exp(pred_log), s=8, alpha=0.5)
    lo, hi = np.exp(min(y_log.min(), pred_log.min())), np.exp(max(y_log.max(), pred_log.max()))
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Actual price ($)')
    ax.set_ylabel('Predicted price ($)')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data()
    train, val, test = split(df)
    print(f"train {len(train)}  val {len(val)}  test {len(test)}")

    # Step 1: fit every experiment on train, score on train AND validation.
    # Comparing the two shows overfitting: a model that scores far better on
    # train than on validation has memorized the training cars.
    exps = build_experiments(train, val)
    y_tr, y_val = np.log(train['price'].values), np.log(val['price'].values)
    train_rows, val_rows, fitted = {}, {}, {}
    for name, make in exps.items():
        model = make().fit(train, y_tr)
        fitted[name] = model
        train_rows[name] = metrics(y_tr, model.predict(train))
        val_rows[name] = metrics(y_val, model.predict(val))

    print_table(train_rows, 'Train')
    print_table(val_rows, 'Validation')

    # Step 2: re-check every experiment with 5-fold cross-validation over
    # train+val combined (still never touching test), for a less noisy ranking.
    trainval = pd.concat([train, val])
    cv = {}
    print("\n=== 5-fold CV on train+val (R^2, log price) ===")
    for name, make in exps.items():
        cv[name] = cv_score(make, trainval)
        print(f"{name:<38}{cv[name][0]:>8.3f} +/- {cv[name][1]:.3f}")

    # Step 3: final test evaluation of the model with the best CV score (more
    # stable than one val split). It's refit on train+val so the final model
    # learns from as much data as possible; the test set is used exactly once.
    best = max(cv, key=lambda n: cv[n][0])
    model = exps[best]().fit(trainval, np.log(trainval['price']))
    y_te = np.log(test['price'].values)
    pred_te = model.predict(test)
    print_table({best: metrics(y_te, pred_te)}, 'Test (best by CV, refit on train+val)')

    # Step 4: interpretation. Coefficients of the model without per-model
    # one-hots are the interpretable ones; with 1,898 model columns, the top
    # coefficients are just individual rare cars rather than general trends.
    interp = next(n for n in exps if 'Ridge' in n and 'model' not in n)
    interp_model = exps[interp]().fit(trainval, np.log(trainval['price']))
    print(f"\nLargest coefficients ({interp}), effect on log(price) per std / category:")
    for feat, c in top_coefficients(interp_model, k=20):
        print(f"  {feat:<45}{c:>+8.3f}  ({100 * (np.exp(c) - 1):+.0f}% price)")

    results = pd.DataFrame(val_rows).T
    results['cv_r2_mean'] = [cv[n][0] for n in results.index]
    results['cv_r2_std'] = [cv[n][1] for n in results.index]
    results.to_csv(os.path.join(OUT_DIR, 'val_results.csv'))
    plot_pred_vs_actual(y_te, pred_te, best, os.path.join(OUT_DIR, 'pred_vs_actual.png'))
    print(f"\nSaved results to {OUT_DIR}")


if __name__ == '__main__':
    main()
