"""Report figures (written to report/figures/ by train_used_cars.py)."""

import numpy as np
import matplotlib
matplotlib.use('Agg')   # write image files only; never try to open a window
import matplotlib.pyplot as plt
import matplotlib.ticker

# Figure styling: thin marks, recessive gray axes and grid, one accent hue.
# Both figures share one size so they line up side by side in the report, where
# each is shown at about half the text width (~3.3 in), close to actual size.
FIGSIZE = (3.6, 2.9)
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


def plot_pred_vs_actual(y_log, pred_log, path):
    """Scatter of predicted vs. actual price. Points on the dashed line are perfect predictions.

    Log-scaled axes so cheap and expensive cars are both visible, and so the
    vertical distance from the line reads as a percentage error.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    _style(ax)
    ax.scatter(np.exp(y_log), np.exp(pred_log), s=6, alpha=0.45, color=BLUE, lw=0)
    lo, hi = np.exp(min(y_log.min(), pred_log.min())), np.exp(max(y_log.max(), pred_log.max()))
    ax.plot([lo, hi], [lo, hi], '--', color=INK, lw=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Actual price ($)', fontsize=9, color=INK)
    ax.set_ylabel('Predicted price ($)', fontsize=9, color=INK)
    _save(fig, path)


def plot_alpha_curves(curves, ols_refs, path):
    """Validation RMSE vs. alpha, one curve per Ridge experiment ({name: {alpha: rmse}}).

    ols_refs maps each Ridge experiment to (name, validation RMSE) of the OLS
    experiment with the same features (no penalty, alpha = 0), drawn as a dashed
    line in the same color. A circle marks each curve's chosen alpha.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    _style(ax)
    for (name, c), color in zip(curves.items(), [BLUE, ORANGE]):
        a = np.array(sorted(c))
        ax.plot(a, [c[x] for x in a], '-o', color=color, lw=1.6, ms=3, label=name)
        best = min(c, key=c.get)
        ax.plot([best], [c[best]], 'o', ms=7, mfc='none', mec=INK, mew=1)
        ols_name, ols_rmse = ols_refs[name]
        ax.axhline(ols_rmse, ls='--', color=color, lw=1, label=f'{ols_name} (no penalty)')
    ax.set_xscale('log')
    ax.set_xlabel(r'Ridge penalty $\alpha$', fontsize=9, color=INK)
    ax.set_ylabel('Validation RMSE (log price)', fontsize=9, color=INK)
    ax.legend(fontsize=6.5, frameon=False)
    _save(fig, path)


# ---------------------------------------------------------------- gradient boosting

def plot_gbm_tuning(curves, ridge_ref, path):
    """Validation RMSE vs. number of trees for each GBM experiment ({name: RMSE after each tree}).

    ridge_ref is (name, validation RMSE) of the final linear model, drawn as a
    dashed line. A circle marks the number of trees each curve chose.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    _style(ax)
    for (name, c), color in zip(curves.items(), [BLUE, ORANGE, GRAY]):
        n = np.arange(1, len(c) + 1)
        ax.plot(n, c, '-', color=color, lw=1.4, label=name)
        best = int(np.argmin(c))
        ax.plot([n[best]], [c[best]], 'o', ms=7, mfc='none', mec=INK, mew=1)
    ridge_name, ridge_rmse = ridge_ref
    ax.axhline(ridge_rmse, ls='--', color=INK, lw=1, label=ridge_name)
    ax.set_xscale('log')
    ax.set_xlim(10, max(len(c) for c in curves.values()) * 1.1)
    lo = min(c.min() for c in curves.values())
    ax.set_ylim(lo - 0.01, max(ridge_rmse, lo) + 0.08)
    ax.set_xlabel('Number of trees', fontsize=9, color=INK)
    ax.set_ylabel('Validation RMSE (log price)', fontsize=9, color=INK)
    ax.legend(fontsize=6.5, frameon=False)
    _save(fig, path)


def plot_importance(importances, path):
    """Permutation importance per source column, one bar per model ({model: {column: (mean, std)}}).

    Models keep the colors of the other figures (first blue, second orange).
    Columns are sorted by the last model's importance, most important at the
    top; error bars are one standard deviation over the shuffles.
    """
    names = list(importances)
    cols = sorted(importances[names[-1]], key=lambda c: importances[names[-1]][c][0])
    y = np.arange(len(cols))
    h = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(FIGSIZE[0], 3.8))
    _style(ax)
    ax.grid(True, axis='x', color='#e4e3df', lw=0.6)
    ax.grid(False, axis='y')
    for i, (name, color) in enumerate(zip(names, [BLUE, ORANGE])):
        mean = [importances[name][c][0] for c in cols]
        std = [importances[name][c][1] for c in cols]
        ax.barh(y - (i - (len(names) - 1) / 2) * h, mean, height=h, xerr=std, color=color,
                label=name, error_kw=dict(lw=0.6, ecolor=INK))
    ax.set_yticks(y, cols)
    ax.axvline(0, color=GRAY, lw=0.6)
    ax.set_xlabel(r'Drop in test $R^2$ when shuffled', fontsize=9, color=INK)
    ax.legend(fontsize=6.5, frameon=False, loc='lower right')
    _save(fig, path)


def plot_partial_dependence(curves, path):
    """Predicted price vs. one column, as a % of the price at the column's first grid value.

    curves: {column label: (grid, {model: average predicted log price at each grid value})}.
    One panel per column, one line per model.
    """
    fig, axes = plt.subplots(1, len(curves), figsize=(2 * FIGSIZE[0], FIGSIZE[1]))
    for ax, (label, (grid, models)) in zip(np.atleast_1d(axes), curves.items()):
        _style(ax)
        for (name, pd_log), color in zip(models.items(), [BLUE, ORANGE]):
            ax.plot(grid, 100 * np.exp(pd_log - pd_log[0]), '-', color=color, lw=1.6, label=name)
        ax.set_xlabel(label, fontsize=9, color=INK)
        ax.set_ylabel('Predicted price (% of start)', fontsize=9, color=INK)
        ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'))
    np.atleast_1d(axes)[0].legend(fontsize=6.5, frameon=False)
    _save(fig, path)
