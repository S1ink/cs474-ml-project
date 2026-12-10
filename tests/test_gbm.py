"""Tests for the gradient boosting experiments (gbm.py): encoding, leakage, tuning, interpretation."""

import numpy as np
import pandas as pd
import pytest

import gbm
import modeling
from train_final import GBM_EXPERIMENTS
from train_used_cars import CATEGORICAL, PARSED

# Few trees keep these tests fast; the headline test uses the settings the
# full script chooses.
FAST = dict(max_iter=50, max_leaf_nodes=7, min_samples_leaf=20)


def test_target_encoding_is_cross_fitted(splits):
    """While fitting, a model name seen once must not be encoded as that car's own price.

    With 5-fold cross-fitting, a model name that appears once in training is
    "unseen" in the other four folds, so it gets one of five fold averages,
    whatever its own price is.
    """
    tr, _, _ = splits
    y = np.log(tr['price'].values)
    encoded = gbm.make_gbm_pipeline(PARSED, CATEGORICAL)['prep'].fit_transform(tr, y)
    once = tr['model'].map(tr['model'].value_counts()).values == 1
    assert once.sum() > 500
    assert encoded['model'][once].nunique() <= 5
    assert not np.allclose(encoded['model'][once], y[once], atol=0.05)


def test_missing_numbers_and_unseen_categories(splits):
    """Blanks need no imputer, and categories never seen in training don't crash."""
    tr, va, _ = splits
    model = gbm.make_gbm_pipeline(PARSED, CATEGORICAL, **FAST).fit(tr, np.log(tr['price']))
    odd = va.head(20).copy()
    odd[['hp', 'n_speeds', 'cylinders']] = np.nan
    odd[['brand', 'family', 'model']] = 'Never Seen Before'
    assert np.isfinite(model.predict(odd)).all()


def test_native_and_target_encoded_columns(splits):
    """Few-valued categories are split on natively; family and model are target-encoded."""
    tr, _, _ = splits
    model = gbm.make_gbm_pipeline(PARSED, CATEGORICAL, **FAST).fit(tr, np.log(tr['price']))
    assert list(model['reg'].feature_names_in_[model['reg'].is_categorical_]) == ['brand', 'fuel', 'trans_type']
    # Target encoding is only needed because these exceed the 255 categories trees can split on.
    assert all(tr[c].nunique() > 255 for c in gbm.TARGET_ENCODED)
    assert set(model['prep'].named_transformers_['te'].feature_names_in_) == set(gbm.TARGET_ENCODED)


def test_tune_gbm_picks_validation_minimum(splits):
    tr, va, _ = splits
    grid = [dict(max_leaf_nodes=4, min_samples_leaf=20), dict(max_leaf_nodes=15, min_samples_leaf=10)]
    best, curve = gbm.tune_gbm(PARSED, ['brand'], tr, va, grid=grid, max_trees=60)
    assert len(curve) == 60
    assert best['max_iter'] == int(np.argmin(curve)) + 1
    # The chosen settings, refit with the chosen number of trees, reproduce the curve's minimum.
    model = gbm.make_gbm_pipeline(PARSED, ['brand'], **best).fit(tr, np.log(tr['price']))
    rmse = modeling.metrics(np.log(va['price'].values), model.predict(va))['rmse_log']
    assert rmse == pytest.approx(curve.min(), rel=1e-6)


def test_set_column_recomputes_derived_columns_like_preprocess(cars):
    """set_column must use the same formulas as preprocess.py, or partial dependence is wrong."""
    redone = gbm.set_column(cars, 'age', cars['age'])
    for col in ['log_miles', 'age_sq', 'log_miles_sq', 'age_x_log_miles']:
        np.testing.assert_allclose(redone[col], cars[col], rtol=1e-12, err_msg=col)


def test_unused_column_has_zero_importance(splits):
    """Experiment I never sees `model`, so shuffling it must change nothing."""
    tr, _, te = splits
    num, cat = GBM_EXPERIMENTS['I']
    model = gbm.make_gbm_pipeline(num, cat, **FAST).fit(tr, np.log(tr['price']))
    imp = gbm.permutation_importance(model, te, cols=['model', 'age'], n_repeats=2)
    assert imp['model'] == (0.0, 0.0)
    assert imp['age'][0] > 0.05


def test_gbm_test_performance(splits):
    """Regression guard on experiment G's held-out test score (settings as chosen by the full script)."""
    tr, va, te = splits
    trainval = pd.concat([tr, va])
    model = gbm.make_gbm_pipeline(PARSED, CATEGORICAL, max_iter=1067, max_leaf_nodes=7,
                                  min_samples_leaf=20, l2_regularization=0.0)
    model.fit(trainval, np.log(trainval['price']))
    m = modeling.metrics(np.log(te['price'].values), model.predict(te))
    assert m['r2_log'] > 0.91
    assert m['mape_%'] < 19
