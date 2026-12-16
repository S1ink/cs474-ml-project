"""Tests for the MSRP matching (msrp.py) and the MSRP columns preprocess.py writes."""

import numpy as np
import pandas as pd
import pytest

import msrp
import preprocess


@pytest.mark.parametrize('brand, model, line', [
    ('BMW', '328 i', '3 series 328 i'),                       # BMW engine names -> series
    ('BMW', '650 Gran Coupe i xDrive', '6 series gran coupe 650 gran coupe i xdrive'),
    ('BMW', 'M3 Base', 'm3 base'),                            # M cars keep their own line
    ('Mercedes-Benz', 'AMG C 63 S', 'c class c 63 s'),        # Mercedes engine names -> class
    ('Mercedes-Benz', 'C-Class C 300', 'c class c 300'),      # already named by class
    ('Mercedes-Benz', 'AMG GT S', 'amg gt s'),                # the AMG GT is its own line
    ('RAM', '1500 Laramie', 'ram pickup 1500 laramie'),
    ('Mazda', 'Mazda3 s Grand Touring', '3 s grand touring'),
    ('Toyota', 'Camry LE', 'camry le'),
])
def test_listing_line(brand, model, line):
    assert msrp.listing_line(brand, model) == line


def range_rover_sport(year):
    return pd.DataFrame({'brand': ['Land Rover'], 'model': ['Range Rover Sport HSE'],
                         'age': [preprocess.USED_REF_YEAR - year], 'hp': [np.nan]})


def test_longest_line_and_year_gap():
    """The MSRP data has the Range Rover Sport up to 2016, at $79,950 (the plain Range Rover: $103,195)."""
    match = lambda year: msrp.match_msrp(range_rover_sport(year), preprocess.USED_REF_YEAR).iloc[0]
    assert list(match(2016)) == [79_950, 0]                   # "Range Rover Sport", not "Range Rover"
    assert list(match(2016 + msrp.MAX_GAP)) == [79_950, msrp.MAX_GAP]
    assert match(2016 + msrp.MAX_GAP + 1).isna().all()        # too far from any year of the line


def test_msrp_columns(cars):
    near, any_ = cars['log_msrp_near'], cars['log_msrp_any']
    # Coverage quoted in the report: 39% within 2 years, 71% within 7.
    assert near.notna().mean() == pytest.approx(0.394, abs=0.005)
    assert any_.notna().mean() == pytest.approx(0.710, abs=0.005)
    # The strict version is the loose one restricted to close years.
    assert (any_[near.notna()] == near[near.notna()]).all()
    # The source's pre-2001 $2,000 placeholders are never used.
    assert np.exp(any_.min()) > 3_000
