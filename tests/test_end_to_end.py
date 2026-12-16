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
    for f in ['pred_vs_actual.png', 'alpha_tuning.png']:
        assert (tmp_path / 'figures' / f).exists(), f
    results = pd.read_csv(tmp_path / 'results' / 'results.csv', index_col=0)
    final = results['cv_r2_mean'].idxmax()
    assert final.startswith('5 ') and results.loc[final, 'test_r2_log'] > 0.90



@pytest.mark.slow
def test_train_final_runs(tmp_path, monkeypatch):
    """The final-report script end to end (~3 min on 12 cores, ~20 min on 2)."""
    import json
    import train_final
    monkeypatch.setattr(train_final, 'OUT_DIR', str(tmp_path))
    monkeypatch.setattr(train_final, 'FIG_DIR', str(tmp_path))
    train_final.main()
    for f in ['depreciation.png', 'brand_depreciation.png', 'learning_curve.png', 'error_vs_price.png',
              'pred_vs_actual_final.png', 'gbm_tuning.png', 'importance.png', 'partial_dependence.png']:
        assert (tmp_path / f).exists(), f
    exps = json.load(open(tmp_path / 'final.json'))['experiments']
    assert set(exps) == set(train_final.EXPERIMENTS) | set(train_final.GBM_EXPERIMENTS)
    assert max(train_final.EXPERIMENTS, key=lambda n: exps[n]['cv']) == 'F'   # F is the best linear model
    assert exps['F']['cv'] > 0.895 and exps['F']['wins'] >= 20
    assert exps['H']['cv'] > 0.895 and exps['H']['test']['r2_log'] > 0.91
