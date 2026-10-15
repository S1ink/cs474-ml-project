"""Checks on preprocess.py and the clean CSVs in data/processed/ that the experiments read."""

import numpy as np
import pandas as pd
import pytest

import modeling
import preprocess
import train_new_cars
import train_used_cars


# ---------------------------------------------------------------- clean CSVs

def test_clean_csvs_are_up_to_date(cars, new_cars, built_used, built_new):
    # Fails if preprocess.py changed but  python code/preprocess.py  wasn't re-run.
    pd.testing.assert_frame_equal(cars, built_used, check_dtype=False)
    pd.testing.assert_frame_equal(new_cars, built_new, check_dtype=False)


def _listed_features(module):
    groups = [v for k, v in vars(module).items() if k.isupper() and isinstance(v, list)]
    return {c for g in groups for c in g if isinstance(c, str)}


@pytest.mark.parametrize('module, fixture', [(train_used_cars, 'cars'), (train_new_cars, 'new_cars')])
def test_clean_csv_has_exactly_the_features_used(module, fixture, request):
    df = request.getfixturevalue(fixture)
    used = {c for _, num, cat in module.EXPERIMENTS.values() for c in num + cat}
    assert set(df.columns) - {'price'} == used
    assert used <= _listed_features(module)


# ---------------------------------------------------------------- used cars

def test_used_cars_size_and_outlier(cars):
    raw = pd.read_csv(preprocess.USED_PATH)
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
    assert have.sum() == 1351
    assert (np.exp(cars.loc[have, 'log_msrp']) > 2000).all()


def test_msrp_join_is_first_listed_trim():
    # How the AI-made join file was built, as described in the report: every
    # matched MSRP is the first-listed trim of the matched model and year.
    joined = pd.read_csv(preprocess.USED_MSRP_PATH, keep_default_na=False)
    new = pd.read_csv(preprocess.NEW_PATH)
    first = new.groupby(['Model', 'Year'], sort=False)['MSRP'].first()
    msrp = pd.to_numeric(joined['estimated_original_msrp'], errors='coerce')
    m = joined[msrp.notna()]
    keys = list(zip(m['msrp_matched_model_name'], m['msrp_matched_model_year'].astype(float).astype(int)))
    assert len(m) == 1720
    np.testing.assert_allclose(first.loc[keys].values, msrp[msrp.notna()].values)


def test_misaligned_msrp_file_is_rejected(tmp_path):
    joined = pd.read_csv(preprocess.USED_MSRP_PATH, keep_default_na=False)
    bad = tmp_path / 'shuffled.csv'
    joined.sample(frac=1, random_state=0).to_csv(bad, index=False)
    with pytest.raises(ValueError, match='row-for-row'):
        preprocess.build_used_cars(msrp_path=str(bad))


def test_split_sizes_disjoint_and_reproducible(cars, splits):
    tr, va, te = splits
    assert (len(tr), len(va), len(te)) == (2805, 601, 602)
    assert not set(tr.index) & set(va.index)
    assert not set(tr.index) & set(te.index)
    assert not set(va.index) & set(te.index)
    tr2, va2, te2 = modeling.split(cars)
    assert tr.index.equals(tr2.index) and te.index.equals(te2.index)


# ---------------------------------------------------------------- new cars

def test_new_cars_cleaning(new_cars):
    raw = pd.read_csv(preprocess.NEW_PATH)
    assert len(raw) == 11914
    assert len(new_cars) == 9831
    assert not new_cars.duplicated().any()
    assert (new_cars['age'] <= preprocess.NEW_REF_YEAR - preprocess.NEW_MIN_YEAR).all()
    assert new_cars['price'].min() > 2000          # the $2,000 placeholders are gone
    assert new_cars['highway_mpg'].dropna().max() < 200


def test_new_cars_tags(new_cars):
    assert train_new_cars.TAGS == [preprocess.tag_column(t) for t in preprocess.MARKET_TAGS]
    for col in train_new_cars.TAGS:
        assert set(new_cars[col].unique()) <= {0.0, 1.0}
    assert new_cars['tag_luxury'].sum() > 1000
