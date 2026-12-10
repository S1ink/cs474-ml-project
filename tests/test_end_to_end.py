"""Full run of the experiment script (slow: ~2 minutes). Run with  pytest -m slow

Outputs are redirected to a temporary folder so these tests don't overwrite
code/results/ or report/figures/.
"""

import pandas as pd
import pytest

import train_used_cars


@pytest.mark.slow
def test_train_used_cars_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(train_used_cars, 'OUT_DIR', str(tmp_path / 'results'))
    monkeypatch.setattr(train_used_cars, 'FIG_DIR', str(tmp_path / 'figures'))
    train_used_cars.main()
    assert (tmp_path / 'results' / 'results.csv').exists()
    for f in ['pred_vs_actual.png', 'alpha_tuning.png', 'gbm_tuning.png', 'importance.png',
              'partial_dependence.png']:
        assert (tmp_path / 'figures' / f).exists(), f
    results = pd.read_csv(tmp_path / 'results' / 'results.csv', index_col=0)
    # The final model is the best *linear* experiment; GBM rows are the nonlinear comparison.
    linear = [n for n in results.index if any(n.startswith(e) for e in train_used_cars.EXPERIMENTS)]
    gbms = [n for n in results.index if any(n.startswith(e) for e in train_used_cars.GBM_EXPERIMENTS)]
    assert len(linear) == len(train_used_cars.EXPERIMENTS) and len(gbms) == len(train_used_cars.GBM_EXPERIMENTS)
    final = results.loc[linear, 'cv_r2_mean'].idxmax()
    assert final.startswith('5 ') and results.loc[final, 'test_r2_log'] > 0.90

