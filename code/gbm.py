"""
Gradient boosting: the nonlinear model we compare our linear models against.

  make_gbm_pipeline       preprocessing (category encoding only) + HistGradientBoostingRegressor
  tune_gbm                choose tree size, leaf size, L2 penalty and number of trees on the validation set
  build_gbm_experiments   turn the script's GBM experiment list into models
  set_column              copy of the cars with one column changed and its derived columns recomputed
  permutation_importance  how much test R^2 drops when one source column is shuffled
  partial_dependence      average predicted log price as one column is swept over a grid

Kept apart from modeling.py so the linear models and the tree models can
change independently; scoring (metrics, cv_score, the split) is shared.

How gradient boosting differs from the linear models
----------------------------------------------------
The model is a sum of small regression trees. Each new tree is fit to the
errors the trees before it still make (for squared error, the negative
gradient of the loss), and its prediction is shrunk by the learning rate
before being added. A tree splits on thresholds, so it can learn curved
effects and interactions (e.g. "luxury brands lose value faster with age")
without being given them as features, which the linear models need.

Two consequences for preprocessing:
  - A tree only cares about the *order* of a feature's values, so scaling,
    log(miles) and squared terms change nothing. GBM experiments use the
    parsed numbers; experiment 8 checks that the transformed ones don't help.
  - Missing numbers need no imputing: at each split the model learns which
    side the missing values should go to.
"""

import numpy as np
import sklearn
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder
from threadpoolctl import threadpool_limits

from modeling import SEED, log_price, metrics

# Categories with more than 255 distinct values, more than HistGradientBoosting
# can split on directly (family: 549 values, model: 1,898). They are target-encoded
# instead (see make_gbm_pipeline); the rest (brand, fuel, trans_type) are not.
TARGET_ENCODED = ['family', 'model']

# Boosting settings. The learning rate is fixed (small enough to be stable);
# the number of trees is chosen on the validation set, up to MAX_TREES.
LEARNING_RATE = 0.05
MAX_TREES = 2000
# Candidate tree settings, all combinations tried (24):
#   max_leaf_nodes     size of each tree: more leaves = more complex interactions
#   min_samples_leaf   fewest training cars a leaf may hold: the main guard
#                      against fitting single cars on a dataset this small
#   l2_regularization  Ridge-style penalty on the leaf values
GRID = [dict(max_leaf_nodes=leaves, min_samples_leaf=min_leaf, l2_regularization=l2)
        for leaves in (4, 7, 15, 31) for min_leaf in (10, 20, 40) for l2 in (0.0, 1.0)]


# ---------------------------------------------------------------- model

def make_gbm_pipeline(num, cat, max_iter=MAX_TREES, **params):
    """Category encoding + HistGradientBoostingRegressor, as one object.

    numeric columns `num`: passed through unchanged; blanks stay NaN.

    categorical columns `cat`, two ways:
      - few values (brand, fuel, trans_type): OrdinalEncoder numbers the
        categories and the model splits on them natively, grouping
        categories on each side of a split. A category never seen in
        training becomes NaN, i.e. is treated as missing.
      - many values (TARGET_ENCODED: family, model): TargetEncoder replaces
        each category with the average log price of the training cars in it,
        shrunk toward the overall average when the category has few cars
        (smooth='auto'), much as Ridge shrinks a rare model name's weight.
        An unseen category gets the overall average.

    Target encoding is cross-fitted, which prevents a leak: while the
    pipeline is being fit, each training car's category is encoded using the
    *other* folds only (5 folds). Otherwise a model name seen once would be
    encoded as that car's own price and the trees would learn to trust it
    completely. At predict time the encoder uses all training cars.
    A side effect: the train R^2 of a GBM is measured with encodings that
    include each car's own price, so it overstates the fit more than usual.
    """
    native = [c for c in cat if c not in TARGET_ENCODED]
    encoded = [c for c in cat if c in TARGET_ENCODED]
    steps = [('num', 'passthrough', num)]
    if native:
        steps.append(('native', OrdinalEncoder(handle_unknown='use_encoded_value',
                                               unknown_value=np.nan), native))
    if encoded:
        steps.append(('te', _target_encoder(), encoded))
    prep = ColumnTransformer(steps, verbose_feature_names_out=False).set_output(transform='pandas')
    reg = HistGradientBoostingRegressor(
        learning_rate=LEARNING_RATE, max_iter=max_iter, categorical_features=native or None,
        early_stopping=False, random_state=SEED, **params)
    return Pipeline([('prep', prep), ('reg', reg)])


def _target_encoder():
    """TargetEncoder with shuffled 5-fold cross-fitting, seeded for reproducibility.

    scikit-learn 1.9 moved the shuffle settings into a `cv` splitter object;
    older versions (>= 1.4 is supported) only take a fold count.
    """
    common = dict(target_type='continuous', smooth='auto')
    if tuple(int(x) for x in sklearn.__version__.split('.')[:2]) >= (1, 9):
        return TargetEncoder(cv=KFold(5, shuffle=True, random_state=SEED), **common)
    return TargetEncoder(cv=5, shuffle=True, random_state=SEED, **common)


# ---------------------------------------------------------------- tuning

def _validation_curve(num, cat, params, max_trees, train, val):
    """Validation RMSE (log price) after each tree, from a single fit.

    staged_predict gives the prediction after 1, 2, ..., max_trees trees, so
    one fit scores every possible number of trees. Runs single-threaded:
    tune_gbm runs one of these per CPU core instead, which is ~10x faster
    than letting each small fit use every core.
    """
    with threadpool_limits(1):
        pipe = make_gbm_pipeline(num, cat, max_iter=max_trees, **params).fit(train, log_price(train))
        y = log_price(val)
        x_val = pipe[:-1].transform(val)
        return np.array([np.sqrt(np.mean((y - p) ** 2)) for p in pipe[-1].staged_predict(x_val)])


def tune_gbm(num, cat, train, val, grid=GRID, max_trees=MAX_TREES):
    """Pick the tree settings and number of trees with the lowest validation RMSE.

    Same idea as modeling.tune_alpha: fit on train, score on validation,
    keep the best; the test set is never touched. Every candidate in `grid`
    is fit once with `max_trees` trees, and the number of trees is read off
    its validation curve.

    Returns (best settings incl. max_iter, the best candidate's validation
    RMSE after each tree).
    """
    curves = Parallel(n_jobs=-1)(delayed(_validation_curve)(num, cat, p, max_trees, train, val)
                                 for p in grid)
    best = min(range(len(grid)), key=lambda i: curves[i].min())
    n_trees = int(curves[best].argmin()) + 1
    return {**grid[best], 'max_iter': n_trees}, curves[best]


def build_gbm_experiments(ladder, train, val, grid=GRID, max_trees=MAX_TREES):
    """Turn a GBM experiment list into {name: zero-arg factory returning an unfitted model}.

    `ladder` maps an experiment name to (numeric features, categorical
    features). Settings are tuned on the validation set and the number of
    trees is appended to the name, e.g. "6 GBM, parsed features (n=640)".

    Returns (experiments, {name: validation curve}, {name: chosen settings}).
    """
    exps, curves, chosen = {}, {}, {}
    for name, (num, cat) in ladder.items():
        params, curves[name] = tune_gbm(num, cat, train, val, grid, max_trees)
        chosen[name] = params
        exps[f"{name} (n={params['max_iter']})"] = \
            lambda num=num, cat=cat, params=params: make_gbm_pipeline(num, cat, **params)
    return exps, curves, chosen


# ---------------------------------------------------------------- interpretation

# Source columns whose effect we measure. Derived columns (log_miles, age_sq,
# log_miles_sq, age_x_log_miles) are not listed: they follow their source column.
SOURCE_COLUMNS = ['age', 'miles', 'hp', 'liters', 'cylinders', 'turbo', 'n_speeds',
                  'accident', 'clean_title', 'electric', 'brand', 'fuel', 'trans_type',
                  'family', 'model']


def set_column(df, col, values):
    """Copy of `df` with `col` replaced and the derived columns recomputed.

    The derived columns use the same formulas as preprocess.py, so changing
    `age` or `miles` changes every feature built from it. That keeps the
    comparison fair between the linear model (which sees age, age^2 and
    age x log miles) and GBM (which sees age only).
    """
    out = df.copy()
    out[col] = values
    out['log_miles'] = np.log1p(out['miles'])
    out['age_sq'] = out['age'] ** 2
    out['log_miles_sq'] = out['log_miles'] ** 2
    out['age_x_log_miles'] = out['age'] * out['log_miles']
    return out


def permutation_importance(model, df, cols=SOURCE_COLUMNS, n_repeats=10):
    """Drop in R^2 (log price) when one source column is shuffled across cars.

    Shuffling a column keeps its values but breaks their link to price; the
    bigger the drop, the more the model relies on that column. Measured on
    source columns (not model inputs) so a linear model and GBM can be
    compared even though they encode the same column differently. Correlated
    columns share credit: with `family` still intact, shuffling `model`
    costs less than the car's identity is worth.

    Returns {column: (mean drop, std over repeats)}.
    """
    rng = np.random.default_rng(SEED)
    y = log_price(df)
    base = metrics(y, model.predict(df))['r2_log']
    out = {}
    for col in cols:
        drops = [base - metrics(y, model.predict(set_column(df, col, rng.permutation(df[col].values))))['r2_log']
                 for _ in range(n_repeats)]
        out[col] = (float(np.mean(drops)), float(np.std(drops)))
    return out


def partial_dependence(model, df, col, grid):
    """Average predicted log price over the cars in `df` with `col` set to each grid value.

    Every other column keeps its real values, so the curve shows the
    model's average effect of `col` alone.
    """
    return np.array([model.predict(set_column(df, col, v)).mean() for v in grid])
