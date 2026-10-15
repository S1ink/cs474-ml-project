"""Tests for the modeling code: metrics, pipeline, gradient descent, model selection."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge

import modeling
from gd import LinearRegressionGD
from train_used_cars import BASIC_CAT, FAMILY, MODEL, NUMERIC as ALL_NUM, SECOND_ORDER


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
    pipe = modeling.make_pipeline(ALL_NUM, BASIC_CAT, LinearRegression())
    pipe.fit(tr, np.log(tr['price']))
    num = pipe.named_steps['prep'].named_transformers_['num']
    np.testing.assert_allclose(num.named_steps['impute'].statistics_, tr[ALL_NUM].median())
    # The training-set means come out as (near) zero after scaling...
    Xt = pipe.named_steps['prep'].transform(tr)
    np.testing.assert_allclose(Xt[:, :len(ALL_NUM)].mean(axis=0), 0, atol=1e-9)
    # ...and the validation set's do not, because nothing was fit on it.
    Xv = pipe.named_steps['prep'].transform(va)
    assert np.abs(Xv[:, :len(ALL_NUM)].mean(axis=0)).max() > 1e-3


def test_unseen_category_does_not_crash(splits):
    tr, va, _ = splits
    pipe = modeling.make_pipeline(ALL_NUM, BASIC_CAT + ['model'], Ridge(1.0), 1)
    pipe.fit(tr, np.log(tr['price']))
    odd = va.head(3).copy()
    odd['model'] = 'Definitely Not A Real Model'
    odd['brand'] = 'NoSuchBrand'
    assert np.isfinite(pipe.predict(odd)).all()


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


def test_gd_matches_sklearn_ols_on_real_pipeline(splits):
    tr, va, _ = splits
    y = np.log(tr['price'])
    ours = modeling.make_pipeline(ALL_NUM, BASIC_CAT, LinearRegressionGD()).fit(tr, y)
    ref = modeling.make_pipeline(ALL_NUM, BASIC_CAT, LinearRegression()).fit(tr, y)
    assert np.abs(ours.predict(va) - ref.predict(va)).max() < 1e-3


# ---------------------------------------------------------------- tuning / selection

def test_tune_alpha_returns_grid_minimum(splits):
    tr, va, _ = splits
    make = lambda a: modeling.make_pipeline(ALL_NUM, BASIC_CAT, Ridge(alpha=a))
    grid = [0.01, 1, 100]
    best, curve = modeling.tune_alpha(make, grid, tr, va)
    assert set(curve) == set(grid)
    assert curve[best] == min(curve.values())


def test_select_final_one_standard_error_rule():
    cv = {
        '0 baseline': (0.0, 0.01),
        '1 simple': (0.80, 0.02),
        '2 medium': (0.865, 0.02),
        '3 complex': (0.88, 0.01),
        'R nonlinear': (0.95, 0.01),        # never eligible, even though it scores highest
    }
    assert modeling.select_final(cv) == '3 complex'          # 0.865 < 0.88 - 0.01: medium is worse
    cv['3 complex'] = (0.88, 0.02)
    assert modeling.select_final(cv) == '2 medium'           # 0.865 >= 0.88 - 0.02: tied, simpler wins


# ---------------------------------------------------------------- headline results

def test_regularization_fixes_model_name_overfitting(splits):
    """The report's key finding: OLS overfits the one-hot model name, Ridge does not."""
    tr, va, _ = splits
    y, yv = np.log(tr['price']), np.log(va['price'].values)
    cat = BASIC_CAT + ['model']
    ols = modeling.make_pipeline(ALL_NUM, cat, LinearRegression(), 1).fit(tr, y)
    ridge = modeling.make_pipeline(ALL_NUM, cat, Ridge(alpha=1), 1).fit(tr, y)
    ols_tr, ols_va = modeling.metrics(y, ols.predict(tr))['r2_log'], modeling.metrics(yv, ols.predict(va))['r2_log']
    ridge_va = modeling.metrics(yv, ridge.predict(va))['r2_log']
    assert ols_tr - ols_va > 0.1                 # big train/validation gap = overfitting
    assert ridge_va > ols_va + 0.03


def test_final_model_test_performance(splits):
    """Regression guard on the final model's held-out test score."""
    tr, va, te = splits
    trainval = pd.concat([tr, va])
    num = ALL_NUM + SECOND_ORDER
    cat = BASIC_CAT + FAMILY + MODEL
    model = modeling.make_pipeline(num, cat, Ridge(alpha=1), 1).fit(trainval, np.log(trainval['price']))
    m = modeling.metrics(np.log(te['price'].values), model.predict(te))
    assert m['r2_log'] > 0.90
    assert m['mape_%'] < 20
