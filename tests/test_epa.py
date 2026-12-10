"""Tests for the EPA features (epa.py): name normalization, drivetrain words, matching, file freshness."""

import numpy as np
import pandas as pd
import pytest

import epa


@pytest.fixture(scope='module')
def built_epa():
    """EPA columns rebuilt from the source files by epa.py."""
    return epa.build_epa_features()


@pytest.fixture(scope='module')
def saved_epa():
    return pd.read_csv(epa.EPA_OUT, keep_default_na=False, na_values=[''])


@pytest.mark.parametrize('name, brand, expected', [
    ('S-Class S 550', 'Mercedes-Benz', 's550'),             # class prefix dropped, letter code joined
    ('AMG C 43 Base 4MATIC', 'Mercedes-Benz', 'amg c43 base 4matic'),
    ('CR-V Touring', 'Honda', 'crv touring'),               # hyphenated code joined
    ('F-150 XLT SuperCab', 'Ford', 'f150 xlt supercab'),
    ('435 i', 'BMW', '435i'),                               # number + letter joined
    ('Mazda6 Touring', 'Mazda', '6 touring'),               # leading brand dropped
    ('MDX 3.7L Advance', 'Acura', 'mdx 3 7l advance'),      # engine size not joined to the name
    ('RS 7 4.0T Prestige', 'Audi', 'rs7 4 0t prestige'),
])
def test_normalize(name, brand, expected):
    assert epa.normalize(name, brand) == expected


@pytest.mark.parametrize('name, drive, core', [
    ('x5 xdrive35i', 'AWD/4WD', 'x5 35i'),
    ('e350 4matic', 'AWD/4WD', 'e350'),
    ('sierra 4wd', 'AWD/4WD', 'sierra'),
    ('a5 quattro', 'AWD/4WD', 'a5'),
    ('escape fwd', 'FWD', 'escape'),
    ('z4 sdrive28i', 'RWD', 'z4 28i'),
    ('f150 pickup 2wd', None, 'f150 pickup'),               # 2WD says nothing (RWD truck or FWD Mazda)
    ('malibu lt', None, 'malibu lt'),
])
def test_drive_words(name, drive, core):
    assert epa.listed_drive(name) == drive
    assert epa.core_name(name) == core


def test_body_and_drive_types():
    assert epa.body_type('Small Sport Utility Vehicle 4WD') == 'small SUV'
    assert epa.body_type('Standard Sport Utility Vehicle 2WD') == 'SUV'
    assert epa.body_type('Standard Pickup Trucks/2wd') == 'pickup'
    assert epa.body_type('Minivan - 2WD') == 'van'
    assert epa.body_type('Subcompact Cars') == 'small car'
    assert epa.body_type('Midsize-Large Station Wagons') == 'wagon'
    assert epa.drive_type('4-Wheel or All-Wheel Drive') == 'AWD/4WD'
    assert epa.drive_type('Part-time 4-Wheel Drive') == 'AWD/4WD'
    assert epa.drive_type('Front-Wheel Drive') == 'FWD'
    assert epa.drive_type(np.nan) is np.nan


def test_epa_csv_is_up_to_date(built_epa, saved_epa):
    """Fails if epa.py or the clean CSV changed without re-running python code/epa.py."""
    pd.testing.assert_frame_equal(built_epa.reset_index(drop=True), saved_epa,
                                  check_dtype=False, check_exact=False)


def test_epa_coverage(saved_epa):
    # Unmatched cars are mostly heavy-duty trucks and vans (not EPA-rated) and pre-1984 cars.
    assert saved_epa['body'].notna().mean() > 0.94
    assert saved_epa['drive'].notna().mean() > 0.60
    assert set(saved_epa['drive'].dropna()) == {'FWD', 'RWD', 'AWD/4WD'}
    assert saved_epa.loc[saved_epa['body'].isna(), ['drive', 'mpg']].isna().all().all()


@pytest.mark.parametrize('brand, model, body, drive', [
    ('Mercedes-Benz', 'E-Class E 350 4MATIC', 'midsize car', 'AWD/4WD'),
    ('BMW', 'X5 xDrive35i', 'SUV', 'AWD/4WD'),
    ('Tesla', 'Model X 75D', 'SUV', 'AWD/4WD'),
    ('Toyota', 'Yaris L', 'small car', 'FWD'),
    ('Chevrolet', 'Corvette Base', 'two-seater', 'RWD'),
])
def test_known_matches(cars, saved_epa, brand, model, body, drive):
    rows = saved_epa[(cars['brand'] == brand) & (cars['model'] == model)]
    assert len(rows) > 0
    assert (rows['body'] == body).all() and (rows['drive'] == drive).all()


def test_heavy_duty_vans_are_not_matched(cars, saved_epa):
    """The EPA does not rate Sprinter vans, so they must stay blank rather than match something else."""
    assert saved_epa.loc[cars['model'].str.startswith('Sprinter'), 'body'].isna().all()


def test_load_with_epa_checks_row_order(cars):
    joined = epa.load_with_epa(cars)
    assert list(joined.columns[-3:]) == epa.EPA_CATEGORICAL + epa.EPA_NUMERIC
    with pytest.raises(AssertionError, match='out of date'):
        epa.load_with_epa(cars.iloc[::-1].reset_index(drop=True))
