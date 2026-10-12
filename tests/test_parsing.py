"""Unit tests for the text-parsing helpers in train.py."""

import numpy as np
import pytest

from train import first_number, model_family, trans_type

HP = [r'([\d.]+)\s*HP']
LITERS = [r'(\d+\.\d+)\s*L(?:iter)?\b']
CYL = [r'(\d+)\s*Cylinder', r'\b[VIWH]-?(\d{1,2})\b', r'(?:Straight|Flat)\s*(\d+)']


@pytest.mark.parametrize('engine, hp, liters, cyl', [
    ('300.0HP 3.7L V6 Cylinder Engine Flex Fuel Capability', 300, 3.7, 6),
    ('3.5 Liter DOHC', np.nan, 3.5, np.nan),
    ('2.0L I4 16V GDI DOHC Turbo', np.nan, 2.0, 4),
    ('5.2L V-10 gasoline direct injection, DOHC', np.nan, 5.2, 10),
    ('420.0HP 4.0L Flat 6 Cylinder Engine Gasoline Fuel', 420, 4.0, 6),
    ('518.0HP Electric Motor Electric Fuel System', 518, np.nan, np.nan),
    ('', np.nan, np.nan, np.nan),
])
def test_engine_parsing(engine, hp, liters, cyl):
    np.testing.assert_equal(first_number(engine, HP), hp)
    np.testing.assert_equal(first_number(engine, LITERS), liters)
    np.testing.assert_equal(first_number(engine, CYL), cyl)


@pytest.mark.parametrize('text, expected', [
    ('8-Speed A/T', 'auto'),
    ('Automatic', 'auto'),
    ('Transmission w/Dual Shift Mode', 'auto'),
    ('8-SPEED AT', 'auto'),
    ('6-Speed M/T', 'manual'),
    ('6 Speed Mt', 'manual'),
    ('Manual', 'manual'),
    ('CVT Transmission', 'cvt'),
    ('Single-Speed Fixed Gear', 'single'),
    ('F', 'other'),
    ('', 'other'),
])
def test_trans_type(text, expected):
    assert trans_type(text) == expected


@pytest.mark.parametrize('model, family', [
    ('M3 Competition', 'M3'),
    ('F-150 XLT', 'F-150'),
    ('Model S P100D', 'Model S'),
    ('Model 3 Long Range', 'Model 3'),
    ('Grand Cherokee Limited', 'Grand Cherokee'),
    ('Range Rover Sport HSE', 'Range Rover'),
    ('Corvette', 'Corvette'),
    ('', ''),
])
def test_model_family(model, family):
    assert model_family(model) == family
