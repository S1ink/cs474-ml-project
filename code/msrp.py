"""
Match each used car to its original sticker price (MSRP) in the Kaggle "Car Features and MSRP" data.

There is no shared ID, so a car is matched by brand and model line, then year, then engine power:
  1. Model line. Names are normalized and the car gets the longest MSRP model name that its own
     name starts with ("Range Rover Sport HSE" -> "Range Rover Sport", not "Range Rover"). BMW and
     Mercedes listings are named by engine ("328 i", "AMG C 63"), so those are first rewritten to
     the line they belong to ("3 series", "c class"). No matching line -> blank.
  2. Model year. The nearest year the line appears, if within `max_gap` years. The MSRP data stops
     at 2017, so max_gap=7 is what lets a 2024 car use the 2017 price of the same model line.
  3. Engine. Among that year's versions, the ones with the horsepower closest to the car's (all of
     them if the car's horsepower is unknown). The result is the median MSRP of those.

Before 2001 most MSRPs in the source are a $2,000 placeholder, so those rows are dropped.
Nothing here uses the used price, so it is safe to do before the train/validation/test split.
"""
import os
import re
import numpy as np
import pandas as pd

MSRP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'new_cars_msrp.csv')
MIN_YEAR, REF_YEAR = 2001, 2024
BODY_WORDS = r'\b(?:coupe|sedan|convertible|wagon|hatchback)\b'


def norm(s):
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', str(s).lower()).split())


def listing_line(brand, model):
    """A listing's model name, rewritten in the MSRP data's naming style."""
    b, s = brand.lower(), norm(model)
    if b == 'bmw':
        m = re.match(r'm?(\d)\d\d\b', s)
        if m:
            body = ' gran coupe' if 'gran coupe' in s else ' gran turismo' if 'gran turismo' in s else ''
            return f'{m.group(1)} series{body} {s}'
    if b == 'mercedes-benz' and not s.startswith('amg gt'):
        s = re.sub(r'^(?:amg )+', '', s)
        m = re.match(r'([a-z]{1,3}) ?(?:amg|\d|$)', s)
        if m and ' class' not in s[:10]:
            return f'{m.group(1)} class {s}'
    if b == 'ram':
        return 'ram pickup ' + s
    if b == 'mazda':
        s = re.sub(r'^mazda ?(?=\d)', '', s)
    return s


def match_msrp(cars, max_gap, path=MSRP_PATH):
    """MSRP (dollars) for each row of `cars`, NaN where there is no match."""
    m = pd.read_csv(path)
    m = m[(m['Year'] >= MIN_YEAR) & (m['MSRP'] > 3000)].copy()
    m['b'] = m['Make'].str.lower()
    m['line'] = [norm(re.sub(BODY_WORDS, ' ', norm(x))) or norm(x) for x in m['Model'].astype(str)]
    lines = {b: sorted(g['line'].unique(), key=len, reverse=True) for b, g in m.groupby('b')}
    out = pd.Series(np.nan, index=cars.index)
    for i, c in cars.iterrows():
        b = 'dodge' if c['brand'] == 'RAM' else c['brand'].lower()
        name = listing_line(c['brand'], c['model'])
        line = next((l for l in lines.get(b, []) if name == l or name.startswith(l + ' ')), None)
        if line is None:
            continue
        v = m[(m['b'] == b) & (m['line'] == line)]
        gap = (v['Year'] - (REF_YEAR - c['age'])).abs()
        if gap.min() > max_gap:
            continue
        v = v[gap == gap.min()]
        if pd.notna(c['hp']) and v['Engine HP'].notna().any():
            d = (v['Engine HP'] - c['hp']).abs()
            v = v[d == d.min()]
        out[i] = v['MSRP'].median()
    return out
