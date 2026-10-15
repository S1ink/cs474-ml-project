"""
Shared modeling tools for train_used_cars.py and train_new_cars.py.

  load_clean      read a CSV written by preprocess.py
  split           70 / 15 / 15 train / validation / test split
  make_pipeline   preprocessing (impute, scale, one-hot) + a linear model
  make_boosting   nonlinear reference model (gradient-boosted trees)
  MedianBaseline  "model" that ignores the features
  metrics         R^2 / RMSE on log price, dollar errors, % error
  tune_alpha      choose the Ridge penalty on the validation set
  cv_score        k-fold cross-validation score
  group_cv_score  cross-validation holding out whole car models
  select_final    one-standard-error rule for choosing the final model
  build_experiments  turn a script's experiment list into models (tuning Ridge's alpha)

Every model predicts log(price) instead of price
------------------------------------------------
Prices are heavily right-skewed (used cars run from $2,000 to $1.95M). A linear
model fit to raw dollars would spend all its effort on the few supercars. On the
log scale a fixed error means a fixed *percentage* error, and multiplicative
effects ("each year of age knocks ~X% off the price") become additive, which is
exactly what a linear model can represent. Predictions are converted back to
dollars with exp() when we report dollar errors.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from gd import LinearRegressionGD

# Fixing the random seed makes the train/val/test split (and the CV folds)
# identical on every run, so results are reproducible and comparable.
SEED = 474

# Candidate regularization strengths ("alpha") to try for Ridge.
# Alpha controls how hard the model is pushed toward small coefficients:
# alpha -> 0 behaves like plain linear regression, large alpha shrinks every
# coefficient toward 0 (a simpler, more "cautious" model). We don't know the
# right value in advance, so we try a grid spaced roughly x3 apart and let
# the validation set pick.
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]


# ---------------------------------------------------------------- data

def load_clean(path):
    """Read a CSV written by preprocess.py.

    Only empty cells count as missing (so a model named e.g. "NA" stays a
    string), and floats are parsed exactly as they were written.
    """
    return pd.read_csv(path, keep_default_na=False, na_values=[''], float_precision='round_trip')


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
           (a) makes coefficients incomparable and (b) makes Ridge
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
        handle_unknown='infrequent_if_exist': a category never seen in
        training (e.g. a car model only in the test set) goes to that
        "infrequent" column if the feature has one, and otherwise to all
        zeros, instead of crashing.

      final step `reg`: the regression model (LinearRegression / LinearRegressionGD / Ridge).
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


def make_boosting(num, cat):
    """Nonlinear *reference* model: gradient-boosted decision trees.

    Not part of the linear-regression study and never eligible to be the
    final model. It answers one question: how much accuracy does restricting
    ourselves to a linear model cost? Trees handle missing values and
    categories natively, so the only preprocessing is turning category
    labels into integer codes.
    """
    prep = ColumnTransformer([
        ('num', 'passthrough', num),
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1,
                               encoded_missing_value=-1), cat),
    ])
    reg = HistGradientBoostingRegressor(
        random_state=SEED, categorical_features=list(range(len(num), len(num) + len(cat))))
    return Pipeline([('prep', prep), ('reg', reg)])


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


# ---------------------------------------------------------------- evaluation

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
    y_log, pred_log = np.asarray(y_log, dtype=float), np.asarray(pred_log, dtype=float)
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


def log_price(df):
    return np.log(df['price'].values)


def tune_alpha(make, alphas, train, val):
    """Pick the regularization strength with the lowest validation RMSE (log space).

    This is "hyperparameter tuning": alpha isn't learned by .fit() itself,
    so we fit one model per candidate alpha on the training set, score each
    on the validation set, and keep the best. The validation set is used
    here precisely so that the test set stays untouched.

    Returns (best alpha, {alpha: validation RMSE}) so the whole curve can be
    plotted.
    """
    curve = {}
    y_val = log_price(val)
    for a in alphas:
        model = make(a).fit(train, log_price(train))
        curve[a] = metrics(y_val, model.predict(val))['rmse_log']
    return min(curve, key=curve.get), curve


def _cv(model_fn, df, folds):
    scores = []
    for tr, te in folds:
        a, b = df.iloc[tr], df.iloc[te]
        m = model_fn().fit(a, log_price(a))
        scores.append(metrics(log_price(b), m.predict(b))['r2_log'])
    return np.mean(scores), np.std(scores)


def cv_score(model_fn, df, k=5):
    """Mean / std of log-space R^2 under k-fold CV.

    k-fold cross-validation: split the data into k=5 equal chunks
    ("folds"). Train on 4 folds, score on the 5th, and repeat 5 times so
    every car is held out exactly once. The average of the 5 scores is a
    much more stable estimate than a single validation set, where a few
    lucky or unlucky cars can swing the score. The std (spread) across
    folds tells us how much of a difference between two models is just
    noise: if two models differ by less than ~1 std, treat them as tied.
    """
    return _cv(model_fn, df, KFold(k, shuffle=True, random_state=SEED).split(df))


def group_cv_score(model_fn, df, k=5, group='model'):
    """Like cv_score, but all rows of a car model are held out together (GroupKFold).

    The score is then for car models the regression has never seen, not
    just for new trims/years of models it already knows.
    """
    return _cv(model_fn, df, GroupKFold(k).split(df, groups=df[group]))


def is_reference(name):
    """Reference (non-linear) experiments are reported but can't be selected as the final model."""
    return name.startswith('R ')


def select_final(cv):
    """Pick the final model with the "one-standard-error rule".

    Find the linear experiment with the best mean CV R^2, then choose the
    *simplest* linear experiment (earliest in the ladder, i.e. fewest ideas
    added) whose mean is within one fold-standard-deviation of that best.
    Differences smaller than the fold-to-fold noise aren't real evidence, so
    when two models are tied we take the simpler one.
    """
    linear = [n for n in cv if not is_reference(n)]
    best = max(linear, key=lambda n: cv[n][0])
    threshold = cv[best][0] - cv[best][1]
    return next(n for n in linear if cv[n][0] >= threshold)


# ---------------------------------------------------------------- experiment ladders

def build_experiments(ladder, train, val):
    """Turn a ladder spec into {name: zero-arg factory returning an unfitted model}.

    `ladder` maps an experiment name to (kind, numeric features, categorical features):
      'baseline'  MedianBaseline (features ignored)
      'ols'       plain linear regression (sklearn's closed-form least squares)
      'ols_gd'    the same, fit with our own gradient descent (gd.py)
      'ridge'     Ridge regression; alpha is tuned on the validation set and
                  appended to the name, e.g. "5 Ridge + model (a=1)"
      'boost'     gradient-boosting reference model

    Categories seen fewer than 5 times in training are pooled, except when
    the exact model name is a feature: then every model keeps its own column
    (min_freq=1), because handling those rare columns is exactly what the
    model-name experiments test.

    Returns (experiments, {ridge experiment name: validation-RMSE-vs-alpha curve}).
    """
    exps, curves = {}, {}
    for name, (kind, num, cat) in ladder.items():
        min_freq = 1 if 'model' in cat else 5
        if kind == 'baseline':
            exps[name] = MedianBaseline
        elif kind == 'ols':
            exps[name] = lambda num=num, cat=cat, f=min_freq: make_pipeline(num, cat, LinearRegression(), f)
        elif kind == 'ols_gd':
            exps[name] = lambda num=num, cat=cat, f=min_freq: make_pipeline(num, cat, LinearRegressionGD(), f)
        elif kind == 'ridge':
            def make(a, num=num, cat=cat, f=min_freq):
                return make_pipeline(num, cat, Ridge(alpha=a), f)
            a, curves[name] = tune_alpha(make, ALPHAS, train, val)
            # make=make, a=a freezes the current loop values inside the lambda
            # (otherwise every lambda would see the last loop iteration's values).
            exps[f'{name} (a={a:g})'] = lambda make=make, a=a: make(a)
        elif kind == 'boost':
            exps[name] = lambda num=num, cat=cat: make_boosting(num, cat)
        else:
            raise ValueError(f'unknown experiment kind {kind!r}')
    return exps, curves


def find(exps, prefix):
    """The experiment whose name starts with `prefix` (Ridge names gain an "(a=...)" suffix)."""
    return next(n for n in exps if n.startswith(prefix))


# ---------------------------------------------------------------- reporting

def print_table(rows, title):
    cols = ['r2_log', 'rmse_log', 'mae_$', 'median_ae_$', 'mape_%']
    print(f"\n=== {title} ===")
    print(f"{'model':<40}" + ''.join(f"{c:>13}" for c in cols))
    for name, r in rows.items():
        print(f"{name:<40}" + ''.join(f"{r[c]:>13.3f}" if c.endswith('log') else f"{r[c]:>13,.0f}"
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
