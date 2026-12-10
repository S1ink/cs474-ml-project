"""Checks on preprocess.py and the clean CSVs in data/processed/ that the experiments read."""

import numpy as np
import pandas as pd
import pytest

import modeling
import preprocess
import train_final
import train_used_cars


# ---------------------------------------------------------------- clean CSVs

def test_clean_csv_is_up_to_date(cars, built_used):
    # Fails if preprocess.py changed but  python code/preprocess.py  wasn't re-run.
    pd.testing.assert_frame_equal(cars, built_used, check_dtype=False)


def test_clean_csv_has_exactly_the_features_used(cars):
    """Every column is used by some experiment, and every experiment's columns exist."""
    used = {c for _, _, num, cat in train_used_cars.EXPERIMENTS.values() for c in num + cat}
    used |= {c for num, cat in train_used_cars.GBM_EXPERIMENTS.values() for c in num + cat}
    used |= {c for kw in train_final.EXPERIMENTS.values()
             for c in kw.get('num', train_used_cars.TRANSFORMED) + kw.get('cat', train_used_cars.CATEGORICAL)}
    used |= set(train_final.SPLINE_COLS)
    assert set(cars.columns) - {'price'} == used


# ---------------------------------------------------------------- contents

def test_used_cars_size_and_outlier(cars):
    raw = pd.read_csv(preprocess.USED_PATH)
    assert len(raw) == 4009
    assert len(cars) == 4008                       # only the $2.95M Maserati typo is dropped
    assert cars['price'].max() == 1_950_995        # the real Bugatti Veyron is kept
    assert cars['price'].min() == 2_000


def test_used_cars_core_columns_complete(cars):
    for col in ['price', 'age', 'miles', 'log_miles', 'brand', 'model', 'family', 'fuel', 'trans_type',
                'accident', 'clean_title', 'electric', 'turbo']:
        assert cars[col].notna().all(), col
    assert (cars['age'] >= 0).all()


def test_used_cars_parse_coverage(cars):
    # Parsed specs should be found for most cars and lie in plausible ranges.
    assert cars['hp'].notna().mean() > 0.75
    assert cars['liters'].notna().mean() > 0.90
    assert cars['cylinders'].notna().mean() > 0.85
    assert cars['hp'].dropna().between(50, 1100).all()
    assert cars['liters'].dropna().between(0.5, 9).all()
    assert set(cars['cylinders'].dropna().unique()) <= {3, 4, 5, 6, 8, 10, 12, 16}


def test_split_brands_rejoined(cars):
    brands = set(cars['brand'])
    assert {'Land Rover', 'Aston Martin', 'Alfa Romeo'} <= brands
    assert not {'Land', 'Aston', 'Alfa'} & brands
    assert not cars.loc[cars['brand'] == 'Land Rover', 'model'].str.startswith('Rover ').any()


def test_numeric_transformations(cars):
    np.testing.assert_allclose(cars['log_miles'], np.log1p(cars['miles']))
    np.testing.assert_allclose(cars['age_sq'], cars['age'] ** 2)
    np.testing.assert_allclose(cars['age_x_log_miles'], cars['age'] * cars['log_miles'])


def test_split_sizes_disjoint_and_reproducible(cars, splits):
    tr, va, te = splits
    assert (len(tr), len(va), len(te)) == (2805, 601, 602)
    assert not set(tr.index) & set(va.index)
    assert not set(tr.index) & set(te.index)
    assert not set(va.index) & set(te.index)
    tr2, va2, te2 = modeling.split(cars)
    assert tr.index.equals(tr2.index) and te.index.equals(te2.index)

