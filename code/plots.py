"""Report figures (written to report/figures/ by train_used_cars.py)."""

import numpy as np
import matplotlib
matplotlib.use('Agg')   # write image files only; never try to open a window
import matplotlib.pyplot as plt

# Figure styling: thin marks, recessive gray axes and grid, one accent hue.
BLUE, ORANGE, GRAY, INK = '#2a78d6', '#eb6834', '#8a8984', '#52514e'


def _style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(True, color='#e4e3df', lw=0.6)
    ax.set_axisbelow(True)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_pred_vs_actual(y_log, pred_log, title, path):
    """Scatter of predicted vs. actual price. Points on the dashed line are perfect predictions.

    Log-scaled axes so cheap and expensive cars are both visible, and so the
    vertical distance from the line reads as a percentage error.
    """
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    _style(ax)
    ax.scatter(np.exp(y_log), np.exp(pred_log), s=9, alpha=0.45, color=BLUE, lw=0)
    lo, hi = np.exp(min(y_log.min(), pred_log.min())), np.exp(max(y_log.max(), pred_log.max()))
    ax.plot([lo, hi], [lo, hi], '--', color=INK, lw=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Actual price ($)', fontsize=9, color=INK)
    ax.set_ylabel('Predicted price ($)', fontsize=9, color=INK)
    ax.set_title(title, fontsize=9, color=INK)
    _save(fig, path)


def plot_alpha_curves(curves, ols_rmse, path):
    """Validation RMSE vs. alpha, one curve per Ridge experiment ({name: {alpha: rmse}}).

    A dashed line in the same color marks the OLS model with the same
    features (no penalty, alpha = 0); a circle marks each curve's chosen alpha.
    """
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    _style(ax)
    for (name, c), color in zip(curves.items(), [BLUE, ORANGE]):
        a = np.array(sorted(c))
        ax.plot(a, [c[x] for x in a], '-o', color=color, lw=2, ms=4, label=name)
        best = min(c, key=c.get)
        ax.plot([best], [c[best]], 'o', ms=9, mfc='none', mec=INK, mew=1)
        ax.axhline(ols_rmse[name], ls='--', color=color, lw=1)
    ax.plot([], [], ls='--', color=GRAY, lw=1, label='OLS, same features (no penalty)')
    ax.set_xscale('log')
    ax.set_xlabel(r'Ridge penalty $\alpha$', fontsize=9, color=INK)
    ax.set_ylabel('Validation RMSE (log price)', fontsize=9, color=INK)
    ax.legend(fontsize=7.5, frameon=False)
    _save(fig, path)
