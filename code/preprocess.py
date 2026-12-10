"""
Turn the Kaggle used-car listings (data/used_cars.csv) into the clean, model-ready
CSV data/processed/used_cars_clean.csv that train_used_cars.py and train_final.py read.

The output has one row per car we use (4,008: every listing except one obvious
price typo) and one column per feature any experiment uses, plus the target
`price` in dollars. Three kinds of preprocessing happen here:

  1. String parsing, which every experiment uses. The source columns are free
     text ("51,000 mi.", "300.0HP 3.7L V6 ...", "8-Speed A/T"), and one-hot
     encoding them as-is would give ~3,000 columns for ~2,800 training cars, an
     obvious recipe for overfitting. So we pull out numbers (mileage, horsepower,
     engine size, cylinders, gears), collapse transmissions into a few types,
     fix split brand names, and derive each model's family.
  2. Numeric transformations (log mileage, second-order terms). These are one of
     the things the experiments test, so the parsed values they come from
     (e.g. `miles`) are kept too.
  3. Original sticker price (MSRP), matched by brand, model line, year and
     horsepower to a second Kaggle dataset, data/new_cars_msrp.csv (see msrp.py).

Everything here works on one row at a time or drops rows by a fixed rule.
Nothing is *learned* from the data (no medians, means, category lists...), so
doing it before the train/validation/test split cannot leak information between
them. The steps that do learn from data (filling missing values, scaling,
one-hot encoding) stay inside the scikit-learn pipeline in modeling.py, where
they are fit on training rows only. Missing values are left blank in the output.

Run from the repository root:  python code/preprocess.py
"""

import os
import re
import numpy as np
import pandas as pd

from msrp import NEAR_GAP, match_msrp

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, '..', 'data')
USED_PATH = os.path.join(DATA_DIR, 'used_cars.csv')
OUT_DIR = os.path.join(DATA_DIR, 'processed')
USED_OUT = os.path.join(OUT_DIR, 'used_cars_clean.csv')

USED_REF_YEAR = 2024        # newest model year in the dataset; age = USED_REF_YEAR - model_year
MAX_PRICE = 2_500_000       # drops the $2.95M 2005 Maserati typo, keeps the $1.95M Veyron

# EV listings often have a blank fuel_type / engine field, so brands that only
# make EVs are marked electric directly.
EV_BRANDS = {'Tesla', 'Rivian', 'Lucid', 'Polestar'}

# The source CSV splits three two-word brands across the brand and model
# columns ("Land" + "Rover Range Rover Sport"). Re-join them.
BRAND_FIXES = {'Aston': 'Martin', 'Land': 'Rover', 'Alfa': 'Romeo'}

# Model names whose first word is too generic to be a family on its own
# (Tesla "Model S" vs "Model 3", Jeep "Grand Cherokee" vs "Grand Wagoneer").
# For these the family is the first two words.
TWO_WORD_FAMILIES = {'Model', 'Grand', 'Range', 'Land', 'AMG'}

# Regular expressions for the free-text engine and transmission columns.
HP_PATTERNS = [r'([\d.]+)\s*HP']
LITER_PATTERNS = [r'(\d+\.\d+)\s*L(?:iter)?\b']
CYLINDER_PATTERNS = [r'(\d+)\s*Cylinder', r'\b[VIWH]-?(\d{1,2})\b', r'(?:Straight|Flat)\s*(\d+)']
SPEED_PATTERNS = [r'(\d+)[- ]Speed']


def first_number(s, patterns):
    """Return the first numeric capture that matches any of the regex patterns.

    The engine column is free text written in many styles, e.g.
        "300.0HP 3.7L V6 Cylinder Engine Flex Fuel Capability"
        "3.5 Liter DOHC"
        "5.2L V-10 gasoline direct injection"
    so each value (horsepower, liters, cylinders) is pulled out with a list
    of regular expressions tried in order. If none match, the value is
    recorded as missing (NaN) and filled in later by the imputer.
    """
    for pat in patterns:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return np.nan


def trans_type(t):
    """Collapse the 62 distinct transmission strings into a handful of types.

    "8-Speed A/T", "Automatic", "Transmission w/Dual Shift Mode" all mean an
    automatic; keeping them as separate categories would split the same
    information across many rarely-seen labels.
    """
    t = t.lower()
    if 'cvt' in t or 'variable' in t:
        return 'cvt'
    if 'single-speed' in t or 'fixed gear' in t:
        return 'single'
    if 'm/t' in t or 'manual' in t or re.search(r'\bmt\b', t):
        return 'manual'
    if 'a/t' in t or 'auto' in t or 'dual shift' in t or 'dct' in t or re.search(r'\bat\b', t):
        return 'auto'
    return 'other'


def model_family(model):
    """The model line a trim belongs to: "M3 Competition" -> "M3", "Model S P100D" -> "Model S".

    About 1 in 4 test cars has an exact model string never seen in training
    (trim names are very specific), but almost every car's family has been
    seen, so the family carries most of the "which car is this" information
    to unseen trims.
    """
    words = model.split()
    if not words:
        return ''
    n = 2 if words[0] in TWO_WORD_FAMILIES else 1
    return ' '.join(words[:n])


def build_used_cars(path=USED_PATH):
    """Read used_cars.csv and return one clean row per car."""
    # keep_default_na=False keeps blanks as '' so we can decide per column what a blank means.
    df = pd.read_csv(path, keep_default_na=False)
    # '–' and 'not supported' are the dataset's own placeholders for "unknown".
    df = df.replace({'–': '', 'not supported': ''})

    out = pd.DataFrame()
    out['price'] = df['price'].str.replace(r'[$,]', '', regex=True).astype(float)

    # ------------------------------------------------ 1. string parsing

    # --- categorical features
    # Re-join split brand names: brand "Land", model "Rover Defender SE"
    # becomes brand "Land Rover", model "Defender SE".
    brand, model = df['brand'].copy(), df['model'].copy()
    for first, second in BRAND_FIXES.items():
        rows = (brand == first) & model.str.startswith(second + ' ')
        brand[rows] = f'{first} {second}'
        model[rows] = model[rows].str[len(second) + 1:]
    out['brand'] = brand
    out['model'] = model
    out['family'] = brand + ' ' + model.apply(model_family)

    eng = df['engine']
    # A car is electric if the engine text says electric (but not gas/hybrid),
    # or it's from an EV-only brand. Most blank fuel types turned out to be EVs.
    electric = ((eng.str.contains('electric', case=False)
                 & ~eng.str.contains('gas|hybrid', case=False))
                | df['brand'].isin(EV_BRANDS)).astype(float)
    fuel = df['fuel_type'].where(df['fuel_type'] != '', 'unknown')
    out['fuel'] = fuel.where(electric == 0, 'Electric')
    out['trans_type'] = df['transmission'].apply(trans_type)

    # --- numeric features
    # Age rather than model year. For a linear model with an intercept the two
    # are equivalent (age = 2024 - year just flips the sign of the weight), but
    # "0 = brand new" is easier to read.
    out['age'] = USED_REF_YEAR - df['model_year']
    out['miles'] = df['milage'].str.replace(r'[^0-9]', '', regex=True).astype(float)
    out['hp'] = eng.apply(lambda s: first_number(s, HP_PATTERNS))
    out['liters'] = eng.apply(lambda s: first_number(s, LITER_PATTERNS))
    out['cylinders'] = eng.apply(lambda s: first_number(s, CYLINDER_PATTERNS))
    out['turbo'] = eng.str.contains('turbo', case=False).astype(float)
    out['n_speeds'] = df['transmission'].apply(lambda s: first_number(s, SPEED_PATTERNS))

    # --- 0/1 flags
    # Blank accident / clean_title fields are treated as "not reported" (0).
    # This is an assumption: a blank could also mean "unknown".
    out['accident'] = (df['accident'] == 'At least 1 accident or damage reported').astype(float)
    out['clean_title'] = (df['clean_title'] == 'Yes').astype(float)
    out['electric'] = electric

    # ------------------------------------------------ 2. numeric transformations
    # Mileage is log-transformed: the first 20k miles cost a car much more
    # value than going from 150k to 170k, and log captures that diminishing
    # effect. log1p(x) = log(1 + x) so 0-mile cars don't produce log(0).
    out['log_miles'] = np.log1p(out['miles'])
    # Second-order terms. The model is still linear in its *coefficients*
    # (so this is still linear regression), but it can now bend:
    #   age_sq           depreciation slows down and eventually reverses for
    #                    old/classic cars (median price bottoms out ~25 years)
    #   log_miles_sq     the mileage penalty is not constant either
    #   age_x_log_miles  high mileage hurts a 2-year-old car more than a
    #                    20-year-old one, which everyone expects to be worn
    out['age_sq'] = out['age'] ** 2
    out['log_miles_sq'] = out['log_miles'] ** 2
    out['age_x_log_miles'] = out['age'] * out['log_miles']

    # ------------------------------------------------ 3. original sticker price
    # Log MSRP of the matching new car (see msrp.py), in two versions: a strict
    # one that only trusts matches within NEAR_GAP model years, and a loose one
    # that also lets newer cars use the last (2017) price of their model line.
    # Unmatched cars are left blank, like any other missing number.
    msrp = match_msrp(out, USED_REF_YEAR)
    out['log_msrp_near'] = np.log(msrp['msrp'].where(msrp['gap'] <= NEAR_GAP))
    out['log_msrp_any'] = np.log(msrp['msrp'])

    # Remove the single listing that is clearly a data-entry error (a 2005
    # Maserati at $2.95M). One absurd point like this can drag a linear
    # model's coefficients noticeably.
    n = len(out)
    out = out[out['price'] < MAX_PRICE].reset_index(drop=True)
    print(f"used cars: {n} listings, dropped {n - len(out)} price outlier(s) -> {len(out)} cars")
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cars = build_used_cars()
    print(f"MSRP matched for {cars['log_msrp_near'].notna().mean():.1%} of cars within {NEAR_GAP} years, "
          f"{cars['log_msrp_any'].notna().mean():.1%} in all")
    cars.to_csv(USED_OUT, index=False)
    print(f"wrote {os.path.normpath(USED_OUT)}")


if __name__ == '__main__':
    main()
