"""Tests for the modeling code: metrics, pipeline, dollar target, gradient descent, tuning, headline results."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge

import modeling
from gd import LinearRegressionGD
from train_used_cars import CATEGORICAL, EXPERIMENTS, PARSED, TRANSFORMED

# A smaller feature set (no family or model names), for fast exact-solution checks.
SMALL_NUM = ['age', 'log_miles', 'hp', 'liters', 'cylinders', 'turbo', 'n_speeds',
             'accident', 'clean_title', 'electric']
SMALL_CAT = ['brand', 'fuel', 'trans_type']


# ---------------------------------------------------------------- metrics / baseline

def test_metrics_perfect_prediction():
    y = np.log([10_000, 20_000, 40_000])
    m = modeling.metrics(y, y)
    assert m['r2_log'] == pytest.approx(1)
    assert m['rmse_log'] == pytest.approx(0)
    assert m['mae_$'] == pytest.approx(0)
    assert m['mape_%'] == pytest.approx(0)


def test_metrics_known_values():
    y = np.log([10_000.0, 20_000.0])
    pred = np.log([11_000.0, 18_000.0])            # +10% and -10%
    m = modeling.metrics(y, pred)
    assert m['mae_$'] == pytest.approx(1_500)
    assert m['median_ae_$'] == pytest.approx(1_500)
    assert m['mape_%'] == pytest.approx(10)


def test_median_baseline_has_zero_r2_ish():
    y = np.log(np.array([5e3, 1e4, 2e4, 4e4, 8e4]))
    pred = modeling.MedianBaseline().fit(None, y).predict(np.zeros(5))
    assert np.all(pred == np.median(y))
    assert modeling.metrics(y, pred)['r2_log'] <= 0.0 + 1e-12


# ---------------------------------------------------------------- pipeline

def test_pipeline_learns_statistics_from_training_rows_only(splits):
    tr, va, _ = splits
    pipe = modeling.make_pipeline(PARSED, CATEGORICAL, LinearRegression())
    pipe.fit(tr, np.log(tr['price']))
    num = pipe.named_steps['prep'].named_transformers_['num']
    np.testing.assert_allclose(num.named_steps['impute'].statistics_, tr[PARSED].median())
    # The training-set means come out as (near) zero after scaling...
    Xt = pipe.named_steps['prep'].transform(tr)
    np.testing.assert_allclose(Xt[:, :len(PARSED)].mean(axis=0), 0, atol=1e-9)
    # ...and the validation set's do not, because nothing was fit on it.
    Xv = pipe.named_steps['prep'].transform(va)
    assert np.abs(Xv[:, :len(PARSED)].mean(axis=0)).max() > 1e-3


def test_unseen_category_does_not_crash(splits):
    tr, va, _ = splits
    pipe = modeling.make_pipeline(TRANSFORMED, CATEGORICAL, Ridge(1.0))
    pipe.fit(tr, np.log(tr['price']))
    odd = va.head(3).copy()
    odd['model'] = 'Definitely Not A Real Model'
    odd['brand'] = 'NoSuchBrand'
    assert np.isfinite(pipe.predict(odd)).all()


# ---------------------------------------------------------------- dollar target

class _Constant:
    def __init__(self, value):
        self.value = value

    def fit(self, X, y):
        self.seen_y = y
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


def test_dollar_target_fits_on_dollars_and_returns_log():
    inner = _Constant(20_000.0)
    m = modeling.DollarTarget(inner).fit(np.zeros((2, 1)), np.log([10_000.0, 30_000.0]))
    np.testing.assert_allclose(inner.seen_y, [10_000, 30_000])
    np.testing.assert_allclose(m.predict(np.zeros((2, 1))), np.log(20_000))


def test_dollar_target_clips_impossible_prices():
    m = modeling.DollarTarget(_Constant(-5_000.0)).fit(np.zeros((1, 1)), np.log([1e4]))
    np.testing.assert_allclose(m.predict(np.zeros((1, 1))), np.log(modeling.DollarTarget.MIN_PRICE))


# ---------------------------------------------------------------- gradient descent

@pytest.mark.parametrize('alpha, reference', [(0.0, LinearRegression()), (5.0, Ridge(alpha=5.0))])
def test_gd_matches_closed_form_on_synthetic_data(alpha, reference):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 6)) * [1, 2, 0.5, 3, 1, 1] + [0, 1, -2, 0, 5, 0]
    y = X @ [1.5, -2, 0.3, 0, 4, -1] + 7 + rng.normal(scale=0.1, size=500)
    gd = LinearRegressionGD(alpha=alpha, tol=1e-10, max_iter=100_000).fit(X, y)
    ref = reference.fit(X, y)
    np.testing.assert_allclose(gd.coef_, ref.coef_, atol=1e-6)
    assert gd.intercept_ == pytest.approx(ref.intercept_, abs=1e-6)
    assert np.all(np.diff(gd.loss_history_) <= 1e-12)    # loss never goes up with step 1/L


def test_gd_matches_sklearn_ridge_on_real_pipeline(splits):
    # The full final-model check (~2 min) runs in train_used_cars.py; this is a fast
    # version on fewer columns, with the final model's penalty (alpha = 1).
    tr, va, _ = splits
    y = np.log(tr['price'])
    ours = modeling.make_pipeline(SMALL_NUM, SMALL_CAT, LinearRegressionGD(alpha=1)).fit(tr, y)
    ref = modeling.make_pipeline(SMALL_NUM, SMALL_CAT, Ridge(alpha=1)).fit(tr, y)
    assert np.abs(ours.predict(va) - ref.predict(va)).max() < 1e-3


# ---------------------------------------------------------------- tuning / experiments

def test_tune_alpha_returns_grid_minimum(splits):
    tr, va, _ = splits
    make = lambda a: modeling.make_pipeline(SMALL_NUM, SMALL_CAT, Ridge(alpha=a))
    grid = [0.01, 1, 100]
    best, curve = modeling.tune_alpha(make, grid, tr, va)
    assert set(curve) == set(grid)
    assert curve[best] == min(curve.values())


def test_build_experiments_names_and_kinds(splits):
    tr, va, _ = splits
    exps, curves = modeling.build_experiments(EXPERIMENTS, tr, va)
    assert len(exps) == len(EXPERIMENTS)
    assert set(curves) == {n for n, spec in EXPERIMENTS.items() if spec[0] == 'ridge'}
    assert all('(a=' in n for n in exps if 'Ridge' in n)
    assert isinstance(exps['1 OLS, parsed features, $ target'](), modeling.DollarTarget)


# ---------------------------------------------------------------- headline results

@pytest.fixture(scope='module')
def val_scores(splits):
    """Validation R^2 of every experiment (the numbers the report's comparisons rest on)."""
    tr, va, _ = splits
    exps, _ = modeling.build_experiments(EXPERIMENTS, tr, va)
    return {n[0]: modeling.metrics(np.log(va['price'].values),
                                   make().fit(tr, np.log(tr['price'])).predict(va))['r2_log']
            for n, make in exps.items()}


def test_log_target_beats_dollar_target(val_scores):
    assert val_scores['2'] > val_scores['1'] + 0.3


def test_transformed_features_help(val_scores):
    assert val_scores['3'] > val_scores['2']
    assert val_scores['5'] > val_scores['4']


def test_ridge_beats_ols(val_scores):
    assert val_scores['4'] > val_scores['2']
    assert val_scores['5'] > val_scores['3']


def test_final_model_test_performance(splits):
    """Regression guard on the final model's held-out test score."""
    tr, va, te = splits
    trainval = pd.concat([tr, va])
    model = modeling.make_pipeline(TRANSFORMED, CATEGORICAL, Ridge(alpha=1))
    model.fit(trainval, np.log(trainval['price']))
    m = modeling.metrics(np.log(te['price'].values), model.predict(te))
    assert m['r2_log'] > 0.90
    assert m['mape_%'] < 20
