"""
Turn the source CSVs in data/ into the clean, model-ready CSVs in data/processed/.

Source files (never modified):
  data/used_cars.csv            Kaggle "Used Car Price Prediction Dataset", 4,009 listings.
  data/used_cars_with_msrp.csv  used_cars.csv row-for-row, plus five columns from an
                                automated (AI-agent) match of each listing against
                                new_cars_msrp.csv. See load_used_msrp() for what those
                                columns contain and which matches we trust.
  data/new_cars_msrp.csv        Kaggle "Car Features and MSRP" dataset, 11,914 new cars.

Outputs (one row per car we actually use, one column per feature we actually use):
  data/processed/used_cars_clean.csv   4,008 cars  -> code/train_used_cars.py
  data/processed/new_cars_clean.csv    9,831 cars  -> code/train_new_cars.py

In both outputs the prediction target is the column `price` (listing price for used
cars, MSRP for new cars), stored in dollars; the training scripts take its log.

Everything in this file works on one row at a time (parsing text, deriving a column
from other columns of the same car) or drops rows by a fixed rule. Nothing here is
*learned* from the data (no medians, means, category lists...), so doing it before the
train/validation/test split cannot leak information between them. The steps that do
learn from data (filling missing values, scaling, one-hot encoding) stay inside the
scikit-learn pipeline in modeling.py, where they are fit on training rows only.
Missing values are therefore left as blanks in the output.

Run from the repository root:  python code/preprocess.py
"""

import os
import re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, '..', 'data')
USED_PATH = os.path.join(DATA_DIR, 'used_cars.csv')
USED_MSRP_PATH = os.path.join(DATA_DIR, 'used_cars_with_msrp.csv')
NEW_PATH = os.path.join(DATA_DIR, 'new_cars_msrp.csv')
OUT_DIR = os.path.join(DATA_DIR, 'processed')
USED_OUT = os.path.join(OUT_DIR, 'used_cars_clean.csv')
NEW_OUT = os.path.join(OUT_DIR, 'new_cars_clean.csv')


# ================================================================ used cars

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

# Only trust the MSRP lookup in used_cars_with_msrp.csv when the model-name
# match is near-certain. Below this, many matches pair a car with a different
# model (e.g. an SL-Class with an SLK-Class).
MSRP_MIN_CONFIDENCE = 90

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


def load_used_msrp(path=USED_MSRP_PATH, min_confidence=MSRP_MIN_CONFIDENCE):
    """log(original MSRP) per listing, from the MSRP-joined copy of the dataset.

    used_cars_with_msrp.csv was produced by an AI agent, not by us. It is
    used_cars.csv row-for-row with five columns added. From checking the file
    against new_cars_msrp.csv:
      * msrp_matched_model_name / _year: the new-car model the listing was
        matched to (same brand, fuzzy model-name match, model year within
        +-2 because new_cars_msrp.csv stops at 2017).
      * match_confidence_pct: a 0-100 name-similarity score for that match.
      * estimated_original_msrp: the MSRP of the *first-listed trim* of the
        matched model and year in new_cars_msrp.csv (true for all 1,720
        matches), so not necessarily the listing's own trim.
      * match_basis: how the year was matched, or why there is no match
        (1,943 no good model match, 346 brand not in the new-car data).
    We keep a match only if confidence >= min_confidence (1,354 cars) and the
    MSRP isn't new_cars_msrp.csv's $2,000 placeholder for old cars (3 more
    dropped). Everything else is NaN and handled by the imputer + missing
    indicator in the pipeline.
    """
    m = pd.read_csv(path, keep_default_na=False)
    msrp = pd.to_numeric(m['estimated_original_msrp'], errors='coerce')
    conf = pd.to_numeric(m['match_confidence_pct'], errors='coerce')
    good = (conf >= min_confidence) & (msrp > 2000)
    return np.log(msrp.where(good)), m


def build_used_cars(path=USED_PATH, msrp_path=USED_MSRP_PATH):
    """Read used_cars.csv (+ the MSRP join) and return one clean row per car."""
    # keep_default_na=False keeps blanks as '' so we can decide per column what a blank means.
    df = pd.read_csv(path, keep_default_na=False)
    # '–' and 'not supported' are the dataset's own placeholders for "unknown".
    df = df.replace({'–': '', 'not supported': ''})

    out = pd.DataFrame()
    out['price'] = df['price'].str.replace(r'[$,]', '', regex=True).astype(float)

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
    out['ext_col'] = df['ext_col'].where(df['ext_col'] != '', 'unknown')
    out['int_col'] = df['int_col'].where(df['int_col'] != '', 'unknown')

    # --- numeric features
    # Age rather than model year: same information, but "0 = brand new" is
    # easier to read in the coefficients.
    out['age'] = USED_REF_YEAR - df['model_year']
    # Mileage is log-transformed: the first 20k miles cost a car much more
    # value than going from 150k to 170k, and log captures that diminishing
    # effect. log1p(x) = log(1 + x) so 0-mile cars don't produce log(0).
    miles = df['milage'].str.replace(r'[^0-9]', '', regex=True).astype(float)
    out['log_miles'] = np.log1p(miles)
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

    # Original MSRP from the joined file. Its first 12 columns must be an
    # exact copy of used_cars.csv, otherwise the rows don't line up.
    log_msrp, joined = load_used_msrp(msrp_path)
    raw = pd.read_csv(path, keep_default_na=False)
    if not joined[raw.columns].equals(raw):
        raise ValueError(f'{msrp_path} does not line up row-for-row with {path}')
    out['log_msrp'] = log_msrp.values

    # Remove the single listing that is clearly a data-entry error (a 2005
    # Maserati at $2.95M). One absurd point like this can drag a linear
    # model's coefficients noticeably.
    n = len(out)
    out = out[out['price'] < MAX_PRICE].reset_index(drop=True)
    print(f"used cars: {n} listings, dropped {n - len(out)} price outlier(s) -> {len(out)} cars; "
          f"original MSRP kept for {out['log_msrp'].notna().sum()}")
    return out


# ================================================================ new cars

NEW_REF_YEAR = 2017             # newest model year in this dataset
NEW_MIN_YEAR = 2001             # earlier years mostly have a $2,000 placeholder MSRP
MARKET_TAGS = ['Luxury', 'Performance', 'High-Performance', 'Exotic', 'Factory Tuner',
               'Crossover', 'Hatchback', 'Flex Fuel', 'Hybrid', 'Diesel']


def tag_column(tag):
    """'High-Performance' -> 'tag_high_performance'."""
    return 'tag_' + tag.lower().replace(' ', '_').replace('-', '_')


def simplify_fuel(f):
    """Collapse the 10 fuel strings ("premium unleaded (required)", ...) into 6 groups."""
    f = str(f).lower()
    for key in ('electric', 'diesel', 'natural gas', 'flex-fuel'):
        if key in f:
            return key
    if 'premium' in f:
        return 'premium'
    if 'regular' in f:
        return 'regular'
    return 'unknown'


def build_new_cars(path=NEW_PATH):
    """Read new_cars_msrp.csv and return one clean row per car. The target `price` is the MSRP.

    Two cleaning steps matter for honest numbers:
      * 715 rows are exact duplicates. With a random split a duplicate can land
        in both train and test, so the model gets "tested" on a car it has
        already seen. They're dropped.
      * For model years <= 2000 the dataset doesn't list the original MSRP;
        most of those rows carry a $2,000 placeholder. They're dropped too, so
        the target is always a real sticker price.
    """
    df = pd.read_csv(path)
    n0 = len(df)
    df = df.drop_duplicates()
    n_dup = n0 - len(df)
    df = df[df['Year'] >= NEW_MIN_YEAR].reset_index(drop=True)

    out = pd.DataFrame()
    out['price'] = df['MSRP'].astype(float)

    # --- categorical features
    out['brand'] = df['Make']
    out['model'] = df['Make'] + ' ' + df['Model']
    out['fuel'] = df['Engine Fuel Type'].apply(simplify_fuel)
    out['transmission'] = df['Transmission Type']
    out['drive'] = df['Driven_Wheels']
    out['size'] = df['Vehicle Size']
    out['style'] = df['Vehicle Style']

    # --- numeric features
    out['age'] = NEW_REF_YEAR - df['Year']
    # HP and popularity are right-skewed (55-1001 hp; 2-5657 popularity), so
    # like mileage for used cars they enter on a log scale.
    out['log_hp'] = np.log(df['Engine HP'])
    out['cylinders'] = df['Engine Cylinders']
    out['doors'] = df['Number of Doors']
    # One Audi A6 lists 354 highway MPG (clearly 34 with a typo). Electric
    # cars legitimately report 80-130 MPGe, so only the impossible value is
    # treated as missing.
    out['highway_mpg'] = df['highway MPG'].where(df['highway MPG'] < 200)
    out['city_mpg'] = df['city mpg']
    out['log_popularity'] = np.log(df['Popularity'])
    out['age_sq'] = out['age'] ** 2
    out['log_hp_sq'] = out['log_hp'] ** 2
    out['age_x_log_hp'] = out['age'] * out['log_hp']

    # --- 0/1 flags
    # Market Category is a comma-separated tag list ("Luxury,High-Performance"),
    # so each tag becomes its own 0/1 column rather than one categorical.
    tags = df['Market Category'].fillna('')
    for tag in MARKET_TAGS:
        out[tag_column(tag)] = tags.str.split(',').apply(lambda ts, tag=tag: float(tag in ts))

    print(f"new cars: {n0} rows, dropped {n_dup} exact duplicates and "
          f"{n0 - n_dup - len(out)} rows with model year < {NEW_MIN_YEAR} -> {len(out)} cars")
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    build_used_cars().to_csv(USED_OUT, index=False)
    build_new_cars().to_csv(NEW_OUT, index=False)
    print(f"wrote {os.path.normpath(USED_OUT)} and {os.path.normpath(NEW_OUT)}")


if __name__ == '__main__':
    main()
