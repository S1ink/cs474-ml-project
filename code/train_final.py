"""
Final report experiments.

Preprocessing improvements, A-F, all starting from the midterm's final model (row 5: Ridge,
transformed features, log price):

  A  + MSRP, matched within 2 model years        log of the original sticker price
  B  + MSRP, nearest year of the model line      same, but newer cars may use the 2017 price
  C  + brand x age                               one depreciation slope per brand
  D  + splines for age and log mileage           replace the squared terms
  E  + trim words                                0/1 column per word in the model name
  F  B + D + E                                   the new final model

Linear vs. nonlinear, G-I: gradient boosting (gbm.py), compared against F:

  G  GBM, listing features only                  the same data as row 5
  H  GBM + MSRP                                  the same data as F
  I  H without the exact model name              does GBM learn interactions, or memorize names?

Same split, tuning (Ridge's alpha, GBM's tree settings), CV and scoring as train_used_cars.py.
Also prints paired comparisons against row 5 and F, the error analysis, and the interpretation
of model F and of F vs. H.

Run from the repository root:  python code/train_final.py   (~20 min on 2 cores)
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

import gbm
from modeling import ALPHAS, SEED, cv_score, load_clean, log_price, make_pipeline, metrics, split, tune_alpha
from plots import (BLUE, ORANGE, GRAY, INK, FIGSIZE, _save, _style, plot_gbm_tuning, plot_importance,
                   plot_partial_dependence, plot_pred_vs_actual)
from train_used_cars import CATEGORICAL, DATA_PATH, FIG_DIR, OUT_DIR, PARSED, TRANSFORMED

# Transformed features without the squared terms, which the splines replace.
NO_SQUARES = [c for c in TRANSFORMED if c not in ('age_sq', 'log_miles_sq')]
SPLINE_COLS = ['age', 'log_miles']


class BrandSlopes(BaseEstimator, TransformerMixin):
    """One column per brand: standardized age for that brand's cars, 0 for every other car."""

    def fit(self, X, y=None):
        self.brands_ = sorted(X['brand'].unique())
        self.mean_, self.std_ = X['age'].mean(), X['age'].std()
        return self

    def transform(self, X):
        z = ((X['age'] - self.mean_) / self.std_).values
        return np.stack([(X['brand'] == b).values * z for b in self.brands_], axis=1)

    def get_feature_names_out(self, names=None):
        return np.array(self.brands_)


def make_model(alpha, num=TRANSFORMED, cat=CATEGORICAL, splines=False, words=False, brand_age=False):
    steps = [('num', Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True)),
                               ('scale', StandardScaler())]), num),
             ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat)]
    if splines:
        # Cubic splines with 6 knots at quantiles of the training cars; straight lines past the ends.
        steps.append(('spline', Pipeline([('s', SplineTransformer(n_knots=6, degree=3, knots='quantile',
                                                                  extrapolation='linear')),
                                          ('scale', StandardScaler())]), SPLINE_COLS))
    if words:
        # Words used by at least two training cars.
        steps.append(('words', CountVectorizer(binary=True, min_df=2, token_pattern=r'\b[\w.]+\b'), 'model'))
    if brand_age:
        steps.append(('brand_age', BrandSlopes(), ['brand', 'age']))
    return Pipeline([('prep', ColumnTransformer(steps, sparse_threshold=0)), ('reg', Ridge(alpha=alpha))])


EXPERIMENTS = {
    '5': {},
    'A': dict(num=TRANSFORMED + ['log_msrp_near']),
    'B': dict(num=TRANSFORMED + ['log_msrp_any']),
    'C': dict(brand_age=True),
    'D': dict(num=NO_SQUARES, splines=True),
    'E': dict(words=True),
    'F': dict(num=NO_SQUARES + ['log_msrp_any'], splines=True, words=True),
}


# Gradient boosting experiments: name: (numeric features, categorical features). Trees only use
# the order of a number, so they get the parsed numbers; splines and word columns are for the
# linear model (gbm.py target-encodes the model name instead).
GBM_EXPERIMENTS = {
    'G': (PARSED, CATEGORICAL),
    'H': (PARSED + ['log_msrp_any'], CATEGORICAL),
    'I': (PARSED + ['log_msrp_any'], [c for c in CATEGORICAL if c != 'model']),
}
GBM_LABELS = {'G': 'G: GBM', 'H': 'H: GBM + MSRP', 'I': 'I: H without model name'}


def evaluate(name, make, info, train, val, test):
    """Score the model `make` builds: train fit, 5-fold CV, 25 paired folds, test (refit on train + val)."""
    with threadpool_limits(1):
        tv = pd.concat([train, val])
        mean, std = cv_score(make, tv)
        m = make().fit(train, log_price(train))
        r = dict(**info, train=metrics(log_price(train), m.predict(train))['r2_log'],
                 n_cols=int(m[:-1].transform(train.head(2)).shape[1]), cv=mean, cv_std=std)
        rep = []
        for tr, te in RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(tv):
            a, b = tv.iloc[tr], tv.iloc[te]
            rep.append(metrics(log_price(b), make().fit(a, log_price(a)).predict(b))['r2_log'])
        pred = make().fit(tv, log_price(tv)).predict(test)
        r['test'] = {k: float(v) for k, v in metrics(log_price(test), pred).items()}
    return name, r, rep, pred


def run(name, kw, train, val, test):
    """A Ridge experiment: tune alpha on the validation set, then evaluate."""
    with threadpool_limits(1):
        alpha, curve = tune_alpha(lambda a: make_model(a, **kw), ALPHAS, train, val)
    return evaluate(name, lambda: make_model(alpha, **kw), dict(alpha=alpha), train, val, test)


def run_gbm(name, num, cat, params, train, val, test):
    """A GBM experiment with tree settings already tuned (gbm.tune_gbm)."""
    return evaluate(name, lambda: gbm.make_gbm_pipeline(num, cat, **params), dict(params=params),
                    train, val, test)


# ------------------------------------------------------------------ interpretation

def with_columns(df, **cols):
    """Copy of df with columns replaced and the derived numeric columns recomputed."""
    d = df.assign(**cols)
    d['log_miles'] = np.log1p(d['miles'])
    d['age_sq'], d['log_miles_sq'] = d['age'] ** 2, d['log_miles'] ** 2
    d['age_x_log_miles'] = d['age'] * d['log_miles']
    return d


AGES = np.arange(1, 21)
MILES_GRID = np.array([10, 20, 30, 40, 50, 60, 80, 100, 120, 150]) * 1000
MILES_PER_YEAR = 12_000
BRANDS = {'Toyota': 0, 'Honda': 0, 'Subaru': 0, 'Nissan': 0, 'Ford': 0, 'Chevrolet': 0, 'Jeep': 0,
          'Dodge': 0, 'Mazda': 0, 'Kia': 0, 'Hyundai': 0, 'GMC': 0, 'RAM': 0,
          'BMW': 1, 'Mercedes-Benz': 1, 'Audi': 1, 'Porsche': 1, 'Lexus': 1, 'Land Rover': 1,
          'Cadillac': 1, 'Acura': 1, 'INFINITI': 1, 'Jaguar': 1, 'Lincoln': 1}   # 1 = luxury; Tesla is left out (almost none older than 8)


def effects(seed, tv, alpha_f, alpha_c):
    """Refit F and C on a bootstrap sample of the cars (seed None = the cars themselves); measure effects."""
    with threadpool_limits(1):
        d = tv if seed is None else tv.sample(len(tv), replace=True, random_state=seed)
        f = make_model(alpha_f, **EXPERIMENTS['F']).fit(d, log_price(d))
        probe = tv.sample(150, random_state=1)     # F is additive apart from age x miles, so few cars are enough
        mean = lambda **c: f.predict(with_columns(probe, **c)).mean()
        out = {'path': [mean(age=float(a), miles=float(a * MILES_PER_YEAR)) for a in AGES],
               'age': [mean(age=float(a), miles=50_000.) for a in AGES],
               'miles': [mean(age=5., miles=float(x)) for x in MILES_GRID]}
        known = probe[probe['hp'].notna()]
        pk = lambda dd: f.predict(dd).mean()
        out['hp50'] = pk(known.assign(hp=known['hp'] + 50)) - pk(known)
        out['accident'] = mean(accident=1.) - mean(accident=0.)
        out['clean_title'] = mean(clean_title=1.) - mean(clean_title=0.)
        out['manual'] = mean(trans_type='manual') - mean(trans_type='auto')
        out['diesel'] = mean(fuel='Diesel') - mean(fuel='Gasoline')
        out['hybrid'] = mean(fuel='Hybrid') - mean(fuel='Gasoline')
        km = probe[probe['log_msrp_any'].notna()]
        out['msrp10'] = pk(km.assign(log_msrp_any=km['log_msrp_any'] + np.log(1.1))) - pk(km)
        c = make_model(alpha_c, **EXPERIMENTS['C']).fit(d, log_price(d))
        drop = {}
        for b in BRANDS:
            g = tv[tv['brand'] == b].head(20)
            p = [c.predict(with_columns(g, age=float(a), miles=float(a * MILES_PER_YEAR))).mean() for a in (3, 10)]
            drop[b] = p[1] - p[0]
        out['brand'] = drop
    return out


def cv_errors(tv, makers):
    """Median errors by group of cars, from 5-fold CV predictions. makers: name -> function returning a fresh model."""
    o = tv[['price', 'age']].copy()
    y = log_price(tv)
    o['seen'] = ''
    for k, make in makers.items():
        e = np.zeros(len(tv))
        for tr, te in KFold(5, shuffle=True, random_state=SEED).split(tv):
            a, b = tv.iloc[tr], tv.iloc[te]
            e[te] = make().fit(a, log_price(a)).predict(b) - y[te]
            o.iloc[te, o.columns.get_loc('seen')] = np.where(b['model'].isin(a['model']), 'exact model seen', np.where(b['family'].isin(a['family']), 'family seen only', 'neither seen'))
        o[f'e{k}'] = e
    o['bracket'] = pd.cut(o['price'], [0, 10e3, 20e3, 35e3, 60e3, 1e7], labels=['<10k', '10-20k', '20-35k', '35-60k', '>60k'], right=False)
    o['old'] = pd.cut(o['age'], [-1, 5, 10, 15, 60], labels=['0-5', '6-10', '11-15', '16+'])
    o['all'] = 'all'
    rows = []
    for by in ('all', 'bracket', 'old', 'seen'):
        for g, d in o.groupby(by, observed=True):
            r = dict(by=by, group=str(g), n=len(d))
            for k in makers:
                err = np.exp(d[f'e{k}']) - 1
                r.update({f'pct_{k}': float(100 * err.abs().median()), f'usd_{k}': float((err.abs() * d['price']).median()), f'bias_{k}': float(100 * err.median())})
            rows.append(r)
    print(pd.DataFrame(rows).round(1).to_string())
    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_clean(DATA_PATH)   # includes the MSRP columns (preprocess.py)
    train, val, test = split(df)
    tv = pd.concat([train, val])
    R = {'coverage': {c: float(df[c].notna().mean()) for c in ('log_msrp_near', 'log_msrp_any')}}

    # ---------------- experiments
    # GBM tree settings are tuned on the validation set first (one candidate per core).
    gbm_tuned = {n: gbm.tune_gbm(num, cat, train, val) for n, (num, cat) in GBM_EXPERIMENTS.items()}
    jobs = [delayed(run)(n, kw, train, val, test) for n, kw in EXPERIMENTS.items()]
    jobs += [delayed(run_gbm)(n, *GBM_EXPERIMENTS[n], gbm_tuned[n][0], train, val, test) for n in GBM_EXPERIMENTS]
    res, reps, preds = {}, {}, {}
    for name, r, rep, pred in Parallel(n_jobs=-1, return_as='generator')(jobs):
        d = np.array(rep) - np.array(reps.get('5', rep))
        r.update(gain=float(d.mean()), gain_std=float(d.std()), wins=int((d > 0).sum()))
        res[name], reps[name], preds[name] = r, rep, pred
        print(name, r, flush=True)
    # Every experiment against F too, on the same 25 folds (the comparison for G-I).
    for name, r in res.items():
        d = np.array(reps[name]) - np.array(reps['F'])
        r.update(gain_F=float(d.mean()), gain_F_std=float(d.std()), wins_F=int((d > 0).sum()))
    print(f"\n{'':<3}{'CV R^2':>16}{'vs 5':>8}{'vs F':>8}{'wins vs F':>11}{'test R^2':>10}{'median $':>10}")
    for name, r in res.items():
        print(f"{name:<3}{r['cv']:>8.3f} +/- {r['cv_std']:.3f}{r['gain']:>+8.3f}{r['gain_F']:>+8.3f}"
              f"{r['wins_F']:>8}/25{r['test']['r2_log']:>10.3f}{r['test']['median_ae_$']:>10,.0f}")
    R['experiments'] = res

    # Midterm rows needed for the error analysis.
    ols = make_pipeline(PARSED, CATEGORICAL, LinearRegression()).fit(tv, log_price(tv))
    preds['2'] = ols.predict(test)

    # ---------------- is the test-set change bigger than luck? (resample the test cars)
    y, price = log_price(test), test['price'].values
    rng = np.random.default_rng(SEED)
    def boot(a, b, stat, n=5000):
        ds = [stat(i, b) - stat(i, a) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
        return [float(x) for x in np.percentile(ds, [2.5, 50, 97.5])]
    med = lambda i, k: np.median(np.abs(np.exp(preds[k][i]) - price[i]))
    r2 = lambda i, k: metrics(y[i], preds[k][i])['r2_log']
    mape = lambda i, k: 100 * np.mean(np.abs(np.exp(preds[k][i]) - price[i]) / price[i])
    R['test_diff'] = {f'{a}->{b}': dict(r2=boot(a, b, r2), median=boot(a, b, med), mape=boot(a, b, mape))
                      for a, b in [('5', 'F'), ('2', '5'), ('F', 'G'), ('F', 'H')]}
    print(json.dumps(R['test_diff'], indent=1))

    # ---------------- error analysis (test set)
    t = test.assign(**{f'e{k}': preds[k] - y for k in ('2', '5', 'F')})
    t['pct'] = 100 * (np.exp(t['eF']) - 1).abs()
    t['bracket'] = pd.cut(t['price'], [0, 10e3, 20e3, 35e3, 60e3, 1e7], labels=['<10k', '10-20k', '20-35k', '35-60k', '>60k'], right=False)
    t['seen'] = np.where(t['model'].isin(tv['model']), 'exact model seen', np.where(t['family'].isin(tv['family']), 'family seen only', 'neither seen'))
    t['old'] = pd.cut(t['age'], [-1, 5, 10, 15, 60], labels=['0-5', '6-10', '11-15', '16+'])
    def table(by):
        rows = []
        for k, g in t.groupby(by, observed=True):
            row = dict(group=str(k), n=len(g))
            for m in ('2', '5', 'F'):
                e = g[f'e{m}']; ape = 100 * np.abs(np.exp(e) - 1)
                row.update({f'med_ape_{m}': float(ape.median()), f'mape_{m}': float(ape.mean()), f'bias_{m}': float(100 * (np.exp(e.median()) - 1)),
                            f'med_usd_{m}': float(np.median(np.abs(np.exp(e) - 1) * g['price'])), f'rmse_{m}': float(np.sqrt((e ** 2).mean()))})
            rows.append(row)
        return rows
    R['errors'] = {k: table(k) for k in ('bracket', 'seen', 'old')}
    for k in R['errors']:
        print(pd.DataFrame(R['errors'][k]).round(2).to_string())
    R['within'] = {m: {str(p): float((np.abs(np.exp(t[f'e{m}']) - 1) < p / 100).mean()) for p in (10, 20, 50)} for m in ('2', '5', 'F')}
    R['big_miss'] = {m: int((np.abs(np.exp(t[f'e{m}']) - 1) > .5).sum()) for m in ('2', '5', 'F')}
    print(R['within'], R['big_miss'])
    w = t.assign(predicted=np.exp(preds['F']), ae=t['eF'].abs()).sort_values('ae', ascending=False).head(12)
    print(w[['brand', 'model', 'age', 'miles', 'hp', 'price', 'predicted', 'seen']].to_string())
    w.to_csv(os.path.join(OUT_DIR, 'worst_final.csv'))
    # The two largest misses ($479,995 Escalade, $299,000 Metris van): score without them.
    ok = ~((test['price'].isin([479995, 299000])) & (test['brand'].isin(['Cadillac', 'Mercedes-Benz']))).values
    R['without_top2'] = {m: dict(dropped=int((~ok).sum()), **{k: float(v) for k, v in metrics(y[ok], preds[m][ok]).items()}) for m in ('2', '5', 'F')}
    print(R['without_top2'])
    R['sse_top10_share'] = float((t['eF'] ** 2).nlargest(10).sum() / (t['eF'] ** 2).sum())

    # The same breakdown on cross-validation predictions of all 3,406 training + validation cars (each car is
    # predicted by a model that has not seen it). Less noisy than the 602 test cars, so the report uses this one.
    # Row H too, to see whether boosting's flatter age curve (partial_dependence.png) prices old cars better.
    R['errors_cv'] = cv_errors(tv, {
        '5': lambda: make_model(res['5']['alpha'], **EXPERIMENTS['5']),
        'F': lambda: make_model(res['F']['alpha'], **EXPERIMENTS['F']),
        'H': lambda: gbm.make_gbm_pipeline(*GBM_EXPERIMENTS['H'], **gbm_tuned['H'][0])})

    # ---------------- learning curve: F and row 5 on random subsets of the training + validation cars
    def lc(frac, seed, k):
        with threadpool_limits(1):
            d = tv.sample(frac=frac, random_state=seed)
            m = make_model(res[k]['alpha'], **EXPERIMENTS[k]).fit(d, log_price(d))
            return metrics(y, m.predict(test))['r2_log']
    fr = [0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
    curve = {}
    for k in ('5', 'F'):
        v = Parallel(n_jobs=-1)(delayed(lc)(f, s, k) for f in fr for s in range(8))
        curve[k] = np.array(v).reshape(len(fr), 8).mean(1).tolist()
    R['learning'] = dict(n=[int(f * len(tv)) for f in fr], **curve)
    print(R['learning'])

    json.dump(R, open(os.path.join(OUT_DIR, 'final_partial.json'), 'w'), indent=1)

    # ---------------- interpretation with bootstrap 95% intervals
    est = effects(None, tv, res['F']['alpha'], res['C']['alpha'])
    bs = Parallel(n_jobs=-1)(delayed(effects)(s, tv, res['F']['alpha'], res['C']['alpha']) for s in range(200))
    pct = lambda x: 100 * (np.exp(np.asarray(x)) - 1)
    ci = lambda get: [float(x) for x in np.percentile([pct(get(b)) for b in bs], [2.5, 97.5])]
    E = {k: [float(pct(est[k]))] + ci(lambda b: b[k]) for k in ('hp50', 'accident', 'clean_title', 'manual', 'diesel', 'hybrid', 'msrp10')}
    def curve_ci(k):
        rel = lambda e: 100 * np.exp(np.array(e[k]) - e[k][0])
        lo, hi = np.percentile([rel(b) for b in bs], [2.5, 97.5], axis=0)
        return dict(mid=rel(est).tolist(), lo=lo.tolist(), hi=hi.tolist())
    E['curves'] = {k: curve_ci(k) for k in ('path', 'age', 'miles')}
    E['brand_keep'] = {b: [float(100 * np.exp(est['brand'][b]))] + [float(x) for x in 100 * np.exp(np.percentile([q['brand'][b] for q in bs], [2.5, 97.5]))] for b in BRANDS}
    lux = lambda e: np.mean([e['brand'][b] for b in BRANDS if BRANDS[b]]) - np.mean([e['brand'][b] for b in BRANDS if not BRANDS[b]])
    E['lux_minus_main'] = [float(pct(lux(est)))] + ci(lux)
    R['effects'] = E
    print(json.dumps(E, indent=0))
    json.dump(R, open(os.path.join(OUT_DIR, 'final.json'), 'w'), indent=1)

    # ---------------- figures
    plot_pred_vs_actual(y, preds['F'], os.path.join(FIG_DIR, 'pred_vs_actual_final.png'))

    fig, ax = plt.subplots(figsize=(3.6, 2.4)); _style(ax)
    c = E['curves']['path']
    ax.fill_between(AGES, c['lo'], c['hi'], color=BLUE, alpha=.18, lw=0)
    ax.plot(AGES, c['mid'], color=BLUE, lw=1.6, label='Age and mileage (12,000 mi/yr)')
    c = E['curves']['age']
    ax.plot(AGES, c['mid'], '--', color=ORANGE, lw=1.4, label='Age alone (mileage fixed)')
    ax.set(ylim=(0, 105)); ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel('Age (years)', fontsize=9, color=INK); ax.set_ylabel('Price, % of year-1 price', fontsize=9, color=INK)
    ax.legend(fontsize=6.5, frameon=False, loc='upper right')
    _save(fig, os.path.join(FIG_DIR, 'depreciation.png'))

    fig, ax = plt.subplots(figsize=(3.6, 2.4)); _style(ax)
    n = tv['brand'].value_counts()
    ks = sorted([b for b in BRANDS if n[b] >= 75], key=lambda b: E['brand_keep'][b][0])
    for i, b in enumerate(ks):
        m, lo, hi = E['brand_keep'][b]; col = ORANGE if BRANDS[b] else BLUE
        ax.plot([lo, hi], [i, i], color=col, lw=1.2); ax.plot([m], [i], 'o', color=col, ms=3)
    ax.set_yticks(range(len(ks)), ks, fontsize=6.2)
    ax.plot([], [], 'o-', color=BLUE, ms=3, lw=1.2, label='Mainstream'); ax.plot([], [], 'o-', color=ORANGE, ms=3, lw=1.2, label='Luxury')
    ax.legend(fontsize=6.5, frameon=False, loc='lower right'); ax.set_xlabel('Price at age 10, % of age-3 price', fontsize=9, color=INK)
    _save(fig, os.path.join(FIG_DIR, 'brand_depreciation.png'))

    fig, ax = plt.subplots(figsize=FIGSIZE); _style(ax)
    ax.plot(R['learning']['n'], R['learning']['5'], '-o', ms=3, color=BLUE, lw=1.6, label='Row 5 (best baseline)')
    ax.plot(R['learning']['n'], R['learning']['F'], '-o', ms=3, color=ORANGE, lw=1.6, label='Row F (final model)')
    ax.set_xlabel('Number of training cars', fontsize=9, color=INK); ax.set_ylabel(r'Test $R^2$ (log price)', fontsize=9, color=INK)
    ax.legend(fontsize=6.5, frameon=False, loc='lower right')
    _save(fig, os.path.join(FIG_DIR, 'learning_curve.png'))

    fig, ax = plt.subplots(figsize=FIGSIZE); _style(ax)
    ax.scatter(test['price'], 100 * (np.exp(preds['F'] - y) - 1), s=6, alpha=.45, color=BLUE, lw=0)
    ax.axhline(0, ls='--', color=INK, lw=1); ax.set_xscale('log'); ax.set_ylim(-100, 200)
    ax.set_xlabel('Actual price ($)', fontsize=9, color=INK); ax.set_ylabel('Error (% of actual price)', fontsize=9, color=INK)
    _save(fig, os.path.join(FIG_DIR, 'error_vs_price.png'))

    # ---------------- linear vs. nonlinear: F against the GBM with the same data (H)
    fit_tv = lambda m: m.fit(tv, log_price(tv))
    pair = {'F: Ridge (final linear)': fit_tv(make_model(res['F']['alpha'], **EXPERIMENTS['F'])),
            GBM_LABELS['H']: fit_tv(gbm.make_gbm_pipeline(*GBM_EXPERIMENTS['H'], **gbm_tuned['H'][0]))}
    f_val = make_model(res['F']['alpha'], **EXPERIMENTS['F']).fit(train, log_price(train))
    plot_gbm_tuning({GBM_LABELS[n]: curve for n, (_, curve) in gbm_tuned.items()},
                    ('F: Ridge (final linear)', metrics(log_price(val), f_val.predict(val))['rmse_log']),
                    os.path.join(FIG_DIR, 'gbm_tuning.png'))
    # Which columns each model relies on: drop in test R^2 when one is shuffled.
    imp = {n: gbm.permutation_importance(m, test, cols=gbm.SOURCE_COLUMNS + ['log_msrp_any'])
           for n, m in pair.items()}
    plot_importance(imp, os.path.join(FIG_DIR, 'importance.png'))
    # How each prices age and mileage, averaged over the test cars (middle 98% of the range).
    q = lambda col, p: tv[col].quantile(p)
    sweeps = {'Age (years)': ('age', np.arange(int(q('age', 0.01)), int(q('age', 0.99)) + 1)),
              'Mileage': ('miles', np.linspace(q('miles', 0.01), q('miles', 0.99), 40))}
    pdep = {label: (grid, {n: gbm.partial_dependence(m, test, col, grid) for n, m in pair.items()})
            for label, (col, grid) in sweeps.items()}
    plot_partial_dependence(pdep, os.path.join(FIG_DIR, 'partial_dependence.png'))
    R['gbm'] = {'params': {n: p for n, (p, _) in gbm_tuned.items()}, 'importance': imp,
                'partial_dependence': {label: {'grid': [float(x) for x in grid],
                                               **{n: [float(v) for v in pd_] for n, pd_ in curves.items()}}
                                       for label, (grid, curves) in pdep.items()}}
    print(json.dumps(R['gbm']['importance'], indent=0))
    json.dump(R, open(os.path.join(OUT_DIR, 'final.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
