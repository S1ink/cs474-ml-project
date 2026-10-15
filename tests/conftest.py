import pytest

import modeling
import preprocess
import train_new_cars
import train_used_cars


# Loading the CSVs takes a moment, so each dataset is loaded once per test
# session and shared. Tests must not modify these.

@pytest.fixture(scope='session')
def cars():
    """The clean used-car CSV the experiments read."""
    return modeling.load_clean(train_used_cars.DATA_PATH)


@pytest.fixture(scope='session')
def splits(cars):
    return modeling.split(cars)


@pytest.fixture(scope='session')
def new_cars():
    """The clean new-car CSV the experiments read."""
    return modeling.load_clean(train_new_cars.DATA_PATH)


@pytest.fixture(scope='session')
def built_used():
    """Used cars rebuilt from the source CSVs by preprocess.py."""
    return preprocess.build_used_cars()


@pytest.fixture(scope='session')
def built_new():
    """New cars rebuilt from the source CSVs by preprocess.py."""
    return preprocess.build_new_cars()
