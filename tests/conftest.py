import pytest

import car_features
import train


# Loading and parsing the CSVs takes a couple of seconds, so each dataset is
# loaded once per test session and shared. Tests must not modify these.

@pytest.fixture(scope='session')
def cars():
    return train.load_data()


@pytest.fixture(scope='session')
def splits(cars):
    return train.split(cars)


@pytest.fixture(scope='session')
def msrp_cars():
    return car_features.load_features()
