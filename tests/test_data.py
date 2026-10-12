"""Checks that both datasets load correctly from the real CSVs in data/."""

import numpy as np
import pandas as pd
import pytest

import car_features
import train


# ---------------------------------------------------------------- used_cars.csv

def test_used_cars_size_and_outlier(cars):
    raw = pd.read_csv(train.DATA_PATH)
    assert len(raw) == 4009
    assert len(cars) == 4008                       # only the $2.95M Maserati typo is dropped
    assert cars['price'].max() == 1_950_995        # the real Bugatti Veyron is kept
    assert cars['price'].min() == 2_000


def test_used_cars_core_columns_complete(cars):
    for col in ['price', 'age', 'log_miles', 'brand', 'model', 'family', 'fuel', 'trans_type',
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


def test_second_order_terms(cars):
    np.testing.assert_allclose(cars['age_sq'], cars['age'] ** 2)
    np.testing.assert_allclose(cars['age_x_log_miles'], cars['age'] * cars['log_miles'])


def test_msrp_feature(cars):
    # Only confident matches with a real (non-placeholder) MSRP are kept.
    have = cars['log_msrp'].notna()
    assert 1000 < have.sum() < 2000
    assert (np.exp(cars.loc[have, 'log_msrp']) > 2000).all()


def test_misaligned_msrp_file_is_rejected(tmp_path):
    joined = pd.read_csv(train.MSRP_PATH, keep_default_na=False)
    bad = tmp_path / 'shuffled.csv'
    joined.sample(frac=1, random_state=0).to_csv(bad, index=False)
    with pytest.raises(ValueError, match='row-for-row'):
        train.load_data(msrp_path=str(bad))


def test_split_sizes_disjoint_and_reproducible(cars, splits):
    tr, va, te = splits
    assert (len(tr), len(va), len(te)) == (2805, 601, 602)
    assert not set(tr.index) & set(va.index)
    assert not set(tr.index) & set(te.index)
    assert not set(va.index) & set(te.index)
    tr2, va2, te2 = train.split(cars)
    assert tr.index.equals(tr2.index) and te.index.equals(te2.index)


# ---------------------------------------------------------------- data.csv

def test_msrp_dataset_cleaning(msrp_cars):
    raw = pd.read_csv(car_features.DATA_PATH)
    assert len(raw) == 11914
    assert len(msrp_cars) == 9831
    assert not msrp_cars.duplicated().any()
    assert (msrp_cars['age'] <= car_features.REF_YEAR - car_features.MIN_YEAR).all()
    assert msrp_cars['price'].min() > 2000          # the $2,000 placeholders are gone
    assert msrp_cars['highway_mpg'].dropna().max() < 200


def test_msrp_dataset_tags(msrp_cars):
    for col in car_features.TAGS:
        assert set(msrp_cars[col].unique()) <= {0.0, 1.0}
    assert msrp_cars['tag_luxury'].sum() > 1000
