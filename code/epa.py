"""
Add EPA vehicle information (body type, drivetrain, fuel economy) to the clean used cars.

Input:  data/processed/used_cars_clean.csv (made by preprocess.py)
        data/epa_vehicles.csv.zip, the US EPA / DOE fuel economy vehicle table
        (https://www.fueleconomy.gov/feg/download.shtml, downloaded 2026-12-07):
        one row per make / model / year / engine / transmission variant sold in
        the US, model years 1984-2027.
Output: data/processed/used_cars_epa.csv, one row per clean car, same order,
        with the columns below. Load it with load_with_epa().

  body       body type from the EPA size class: small car, midsize car, large car,
             two-seater, wagon, small SUV, SUV, pickup, van, special purpose
  drive      FWD, RWD or AWD/4WD
  mpg        combined fuel economy (MPG; MPG-equivalent for electric cars)
  epa_model, epa_year, match_score
             which EPA vehicle the car was matched to and how similar the names
             were (0-1), for checking the matching; not model features

Why: the listings say what a car is ("Silverado 1500 Custom Trail Boss") but not
what *kind* of car it is. Body type and drivetrain matter for price (pickups and
4WD SUVs hold value differently from sedans), and they let a car whose model
name is rare borrow information from similar vehicles.

How cars are matched
--------------------
There is no shared ID (the listings have no VIN), and the two sources write
model names differently: "AMG C 43 Base 4MATIC" here is "AMG C43 4matic" in the
EPA table, "440 Gran Coupe 440i xDrive" is "440i xDrive Gran Coupe".

1. Names are normalized (normalize()) and drivetrain words (AWD, 4WD, xDrive,
   4MATIC, quattro, ...) are taken out (core_name()), so "Sierra 2WD" and
   "Sierra 4WD" in the EPA table both become "sierra".
2. Within the same brand and model year (+/- 1), the car gets the EPA name most
   similar to its own: TF-IDF cosine similarity of short character sequences
   (2-4 characters), which tolerates reordered words, spacing and trim words,
   plus a bonus if both names start with the same word. Below MIN_SCORE, or
   with no EPA entry at all (pre-1984 cars, heavy-duty trucks and vans, which
   the EPA does not rate), the car is left blank.
3. Drivetrain: from the listing if its name says (xDrive, 4MATIC, AWD, ...),
   otherwise from the EPA if every variant of the model has the same one,
   otherwise blank (unknown).
4. Body type and MPG come from the EPA variant (with that drivetrain, if known)
   whose engine size is closest to the car's.

Like preprocess.py, nothing here is learned from prices, so it is safe to do
before the train / validation / test split.

Run from the repository root:  python code/epa.py
"""

import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocess import USED_OUT, USED_REF_YEAR

HERE = os.path.dirname(os.path.abspath(__file__))
EPA_PATH = os.path.join(HERE, '..', 'data', 'epa_vehicles.csv.zip')
EPA_OUT = os.path.join(HERE, '..', 'data', 'processed', 'used_cars_epa.csv')

# Score = name similarity (0-1) + FIRST_WORD_BONUS if both names start with the
# same word ("mdx 3 7l advance" vs "mdx") - YEAR_PENALTY per year apart.
# The bonus keeps a shared trim word from winning over the model name
# ("MX-5 Miata Sport" is not a "6 Sport Wagon"); the year penalty makes an
# exact-year match win unless another year's name is clearly closer.
FIRST_WORD_BONUS = 0.3
YEAR_PENALTY = 0.02
# Matches scoring below this are treated as "no match" (features left blank).
# Chosen by reading matches around the cut-off: a name that starts with the
# same word needs a similarity of 0.2 (long trim names dilute it), any other
# name 0.5.
MIN_SCORE = 0.5

# Drivetrain words in (normalized) model names. Some are glued to other text
# ("xdrive35i", "4matic"), so these are matched anywhere, not as whole words.
DRIVE_WORDS = {
    'AWD/4WD': r'\b(?:awd|4wd|4x4|shawd|allwheel|quattro|4motion)\b|xdrive|4matic',
    'FWD': r'\bfwd\b',
    'RWD': r'\brwd\b|sdrive',
}
NO_INFO_DRIVE_WORDS = r'\b2wd\b'   # 2WD is RWD for trucks but FWD for Mazdas: says nothing

# Listing brands (lowercase) the EPA table spells differently, or files partly
# under another make (Ram pickups were Dodge Rams before 2011).
BRAND_ALIASES = {'mclaren': ['mclaren automotive'], 'ram': ['ram', 'dodge']}

# The new columns, by kind.
EPA_NUMERIC = ['mpg']
EPA_CATEGORICAL = ['body', 'drive']


def body_type(vclass):
    """EPA size class -> body type ("Small Sport Utility Vehicle 4WD" -> "small SUV")."""
    v = vclass.lower()
    for key, body in [('pickup', 'pickup'), ('van', 'van'), ('special purpose', 'special purpose'),
                      ('small sport utility', 'small SUV'), ('sport utility', 'SUV'),
                      ('wagon', 'wagon'), ('two seater', 'two-seater'), ('large car', 'large car'),
                      ('midsize car', 'midsize car'), ('compact car', 'small car')]:
        if key in v:
            return body
    return np.nan


def drive_type(drive):
    """EPA drive -> FWD, RWD or AWD/4WD. EPA's "2-Wheel Drive" is used for RWD trucks and vans."""
    d = drive.lower() if isinstance(drive, str) else ''
    if 'front' in d:
        return 'FWD'
    if 'rear' in d or '2-wheel' in d:
        return 'RWD'
    if 'all-wheel' in d or '4-wheel' in d:
        return 'AWD/4WD'
    return np.nan


def normalize(name, brand=''):
    """Put a model name in a form both sources share.

      "S-Class S 550"     -> "s550"          drop a Mercedes-style class prefix,
                                             join a short letter code to its number
      "CR-V Touring"      -> "crv touring"   join hyphenated codes (EPA: "CR-V AWD")
      "435 i"             -> "435i"          (EPA: "435i Coupe")
      "Mazda6 Touring"    -> "6 touring"     drop a leading brand name (EPA: "6")
      "MDX 3.7L Advance"  -> "mdx 3 7l advance"   engine sizes are not joined
    """
    s = re.sub(r'^\w+-class\s+', '', str(name).lower())
    if brand:
        s = re.sub(r'^' + re.escape(brand.lower().replace(' ', '')) + r'(?=\d)', '', s)
    s = re.sub(r'(?<=[a-z0-9])-(?=[a-z0-9])', '', s)
    s = re.sub(r'\b([a-z]{1,3}) (\d+)\b(?![.\d])', r'\1\2', s)
    s = re.sub(r'[^a-z0-9]+', ' ', s)
    s = re.sub(r'\b(\d+) ([a-z])\b', r'\1\2', s)
    return s.strip()


def listed_drive(name):
    """The drivetrain a normalized model name states, or None: "x5 xdrive35i" -> "AWD/4WD"."""
    for drive, pattern in DRIVE_WORDS.items():
        if re.search(pattern, name):
            return drive
    return None


def core_name(name):
    """A normalized model name without drivetrain words: "sierra 4wd" -> "sierra"."""
    for pattern in list(DRIVE_WORDS.values()) + [NO_INFO_DRIVE_WORDS]:
        name = re.sub(pattern, ' ', name)
    return ' '.join(name.split())


def load_epa(path=EPA_PATH):
    epa = pd.read_csv(path, low_memory=False,
                      usecols=['make', 'model', 'year', 'VClass', 'drive', 'comb08', 'displ', 'id'])
    epa['body'] = epa['VClass'].apply(body_type)
    epa['drive'] = epa['drive'].apply(drive_type)
    epa['mpg'] = epa['comb08'].astype(float)
    epa['make_key'] = epa['make'].str.lower()
    epa['core'] = [core_name(normalize(m, mk)) for m, mk in zip(epa['model'], epa['make'])]
    return epa.sort_values('id').reset_index(drop=True)


def match_cars(cars, epa):
    """One row per car in `cars`: the EPA features of its best-matching EPA vehicle (blank if none)."""
    out = pd.DataFrame(index=cars.index, columns=EPA_CATEGORICAL + EPA_NUMERIC +
                       ['epa_model', 'epa_year', 'match_score'], dtype=object)
    year = USED_REF_YEAR - cars['age']
    for brand, group in cars.groupby('brand'):
        cand = epa[epa['make_key'].isin(BRAND_ALIASES.get(brand.lower(), [brand.lower()]))]
        if cand.empty:
            continue
        cores = list(cand['core'].unique())
        col = {c: j for j, c in enumerate(cores)}
        vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4)).fit(cores)
        names = [normalize(m, brand) for m in group['model']]
        sims = (vec.transform([core_name(n) for n in names]) @ vec.transform(cores).T).toarray()
        for row, (i, car) in enumerate(group.iterrows()):
            near = cand[(cand['year'] - year[i]).abs() <= 1]
            if near.empty:
                continue
            core = core_name(names[row])
            first = core.split()[0] if core else None
            pairs = near[['core', 'year']].drop_duplicates()
            score = (sims[row, [col[c] for c in pairs['core']]]
                     + FIRST_WORD_BONUS * np.array([c.split()[0] == first if c else False for c in pairs['core']])
                     - YEAR_PENALTY * np.abs(pairs['year'].values - year[i]))
            best = int(np.argmax(score))
            if score[best] < MIN_SCORE:
                continue
            core_best, epa_year = pairs.iloc[best]
            variants = near[(near['core'] == core_best) & (near['year'] == epa_year)]
            drive = listed_drive(names[row])
            if drive is None:
                known = variants['drive'].dropna().unique()
                drive = known[0] if len(known) == 1 else np.nan
            if isinstance(drive, str) and (variants['drive'] == drive).any():
                variants = variants[variants['drive'] == drive]
            if pd.notna(car['liters']):
                variants = variants.iloc[np.argsort((variants['displ'] - car['liters']).abs().fillna(99).values,
                                                    kind='stable')]
            v = variants.iloc[0]
            out.loc[i, EPA_CATEGORICAL + EPA_NUMERIC] = [v['body'], drive, v['mpg']]
            out.loc[i, ['epa_model', 'epa_year', 'match_score']] = [v['model'], int(epa_year), round(score[best], 3)]
    return out


def build_epa_features(clean_path=USED_OUT, epa_path=EPA_PATH):
    cars = pd.read_csv(clean_path, keep_default_na=False, na_values=[''])
    feats = match_cars(cars, load_epa(epa_path))
    # brand and model are kept so load_with_epa can check the rows line up.
    return pd.concat([cars[['brand', 'model']], feats], axis=1)


def load_with_epa(clean_df, path=EPA_OUT):
    """The clean cars with the EPA columns added (rows must be the clean CSV's, in order)."""
    epa = pd.read_csv(path, keep_default_na=False, na_values=[''])
    assert len(epa) == len(clean_df) and (epa['model'].astype(str).values ==
                                          clean_df['model'].astype(str).values).all(), \
        'used_cars_epa.csv is out of date: run python code/epa.py'
    return pd.concat([clean_df, epa[EPA_CATEGORICAL + EPA_NUMERIC]], axis=1)


def main():
    feats = build_epa_features()
    feats.to_csv(EPA_OUT, index=False)
    matched = feats['body'].notna()
    print(f"EPA match: {matched.sum()} of {len(feats)} cars ({matched.mean():.1%}); "
          f"wrote {os.path.normpath(EPA_OUT)}")


if __name__ == '__main__':
    main()
