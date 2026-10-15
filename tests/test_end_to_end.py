"""Full runs of both experiment scripts (slow: several minutes). Run with  pytest -m slow

Outputs are redirected to a temporary folder so these tests don't overwrite
code/results/ or report/figures/.
"""

import pandas as pd
import pytest

import train_new_cars
import train_used_cars


@pytest.mark.slow
def test_train_used_cars_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(train_used_cars, 'OUT_DIR', str(tmp_path / 'results'))
    monkeypatch.setattr(train_used_cars, 'FIG_DIR', str(tmp_path / 'figures'))
    train_used_cars.main()
    for f in ['val_results.csv', 'test_results.csv',
              'ridge_coefficients.csv', 'worst_test_predictions.csv']:
        assert (tmp_path / 'results' / f).exists(), f
    for f in ['pred_vs_actual.png', 'alpha_tuning.png']:
        assert (tmp_path / 'figures' / f).exists(), f
    test = pd.read_csv(tmp_path / 'results' / 'test_results.csv', index_col=0)
    final = [n for n in test.index if n.startswith('8 ')]
    assert final and test.loc[final[0], 'r2_log'] > 0.90


@pytest.mark.slow
def test_train_new_cars_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(train_new_cars, 'OUT_DIR', str(tmp_path))
    train_new_cars.main()
    test = pd.read_csv(tmp_path / 'msrp_test_results.csv', index_col=0)
    assert test['r2_log'].max() > 0.95
