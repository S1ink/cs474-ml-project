# Used Car Price Prediction: Experiment Notes

Reference notes for `code/train.py`. They cover what the script does, why each choice was made, and what the results mean.
Run it with `../.venv/bin/python code/train.py` from `Project/`. It takes about 70 seconds.

---

## 1. The task in one paragraph

We predict a used car's listing price from its specifications and history. The data is the Kaggle
"Used Car Price Prediction Dataset" (`data/used_cars.csv`): 4,009 listings with brand, model, year,
mileage, fuel type, engine description, transmission, colors, accident history, clean title and price.
The proposal commits to **linear regression**. Every model here is a linear model, but some are
regularized variants (Ridge, Lasso).

---

## 2. Glossary

| Term | Meaning |
|---|---|
| **Feature** | An input column the model uses, such as age or horsepower. |
| **Label / target** | What we predict. Here it's `log(price)`. |
| **OLS** | Ordinary Least Squares, the standard linear regression. It picks the coefficients that minimize squared error on the training data. |
| **Coefficient** | The weight a linear model gives a feature. The prediction is `intercept + Σ coef × feature`. |
| **Overfitting** | The model memorizes quirks of the training data and does worse on new data. It shows up as a training score much better than the validation score. |
| **Regularization** | A penalty on large coefficients that pushes the model toward simpler fits and less overfitting. |
| **Ridge (L2)** | Regularized regression that minimizes `error + α·Σcoef²`. It shrinks all coefficients smoothly toward 0. |
| **Lasso (L1)** | Regularized regression that minimizes `error + α·Σ|coef|`. It can set coefficients to exactly 0, so it also selects features. |
| **α (alpha)** | Regularization strength. α→0 behaves like OLS; larger α gives a simpler model. |
| **Hyperparameter** | A setting chosen *before* training (like α) rather than learned by `.fit()`. |
| **One-hot encoding** | Turns a category into 0/1 columns, one per value. For example, `brand=BMW` becomes `brand_BMW=1` and all other brand columns 0. Each category then gets its own coefficient. |
| **Cardinality** | Number of distinct values in a categorical column. `brand` has 57; `model` has 1,898 (high cardinality). |
| **Imputation** | Filling missing values. Here a missing number is replaced by the training median. |
| **Standardization** | Rescaling a numeric column to mean 0 and standard deviation 1. |
| **Data leakage** | Information from validation or test data reaching training, which makes scores look better than they really are. |
| **Train / validation / test** | Data used to learn coefficients / to make choices such as α / for the final unbiased score. |
| **k-fold cross-validation (CV)** | Split the data into k chunks, train on k−1 and score on the held-out one, then rotate. Averaging the k scores gives a more stable estimate than one split. |
| **Baseline** | A deliberately simple model that gives a reference point to beat. |

---

## 3. Pipeline architecture

```
raw CSV
  │  load_data(): parse text → numbers/categories, drop 1 bad row
  ▼
clean table (4,008 cars)
  │  split(): 70% train / 15% validation / 15% test   (fixed seed 474)
  ▼
sklearn Pipeline  (all statistics learned on training data only)
  ├─ numeric columns ──► median imputation (+ "was missing" flag) ──► standardize
  ├─ categorical cols ─► one-hot encode (rare categories → shared "infrequent" column)
  ▼
regression model (OLS / Ridge / Lasso)  fit to log(price)
  ▼
predictions → exp() back to dollars → metrics
```

### 3.1 Data cleaning and feature engineering (`load_data`)

| Feature | Built from | Why |
|---|---|---|
| `age` | 2024 − model year | Same information as year, but 0 = new is easier to read. |
| `log_miles` | log(1 + mileage) | Value drops fastest in the first miles and flattens later; log captures this diminishing effect. |
| `hp`, `liters`, `cylinders`, `turbo` | Regex on the free-text `engine` column (1,146 distinct strings) | Performance specs are buried in text such as `"300.0HP 3.7L V6 ..."`. HP was found for 80% of cars, liters for 94% and cylinders for 90%. |
| `trans_type`, `n_speeds` | `transmission` (62 strings) | Many strings mean the same thing (`"A/T"`, `"Automatic"`, `"Dual Shift Mode"`), so they're collapsed to auto / manual / cvt / single / other. The number of speeds is found for 54% of cars. |
| `electric`, `fuel` | Engine text and EV-only brands | Most blank `fuel_type` values were Teslas and other EVs, so they're labeled Electric. 47 stay "unknown". |
| `accident`, `clean_title` | 0/1 flags | **Assumption:** a blank field means "not reported" (0). |
| `brand`, `model`, `ext_col`, `int_col` | Used as-is (categorical) | |

**Outlier removed:** one listing, a 2005 Maserati Quattroporte at $2,954,083, is clearly a typo.
The $1.95M Bugatti Veyron is a real price and is kept. A single absurd point can noticeably distort a
linear fit.

### 3.2 Why predict log(price)?

- **Skew.** Prices run from $2k to $1.95M with a median of $31k. On raw dollars, the
  squared-error loss would be dominated by a few supercars: a $100k miss on one Ferrari outweighs
  a hundred $5k misses on ordinary cars.
- **Percentages are what matter.** On the log scale, equal errors are equal *percentage* errors.
- **Car value works multiplicatively.** "Each year of age costs roughly X% of the value" becomes an
  additive effect on log price, which a linear model can represent exactly.
- Correlations with log price: age r ≈ −0.63, log mileage r ≈ −0.69.

### 3.3 Preprocessing details (`make_pipeline`)

- **Everything is learned from training data only.** Medians, means, standard deviations and the list
  of known categories all come from the training rows, then get applied unchanged to validation and
  test data. This prevents data leakage. Wrapping everything in an sklearn `Pipeline` enforces it
  automatically, including inside each CV fold.
- **Imputation with indicator.** Linear regression can't handle missing values. A missing HP becomes
  the median HP, and an extra `missingindicator_hp` column (0/1) lets the model learn whether
  missingness itself matters. It does slightly: cars with no HP listed are about 6% pricier, holding
  the other features fixed.
- **Standardization.** HP (~100–700) and turbo (0/1) are on very different scales. Without
  scaling, coefficients aren't comparable, and Ridge/Lasso would penalize features unevenly because
  the penalty depends on coefficient size.
- **One-hot with `min_frequency`.** Categories seen fewer than 5 times in training (or 1, for the
  experiments that include `model`) go into a shared "infrequent" column. A category never seen in
  training, such as a test car whose model isn't in the training set, also maps there instead of
  causing an error.

### 3.4 Choosing α, and why the final pick uses cross-validation

- **α tuning (`tune_alpha`):** each Ridge/Lasso variant is trained with every α in a grid (spaced
  about ×3 apart). The α with the lowest validation RMSE is kept. The test set is never used for this.
- **5-fold CV (`cv_score`):** every experiment is also scored with 5-fold CV over train + validation
  combined (3,406 cars). The validation set alone is only 601 cars, so a handful of unusual cars can
  swing its score. The CV mean is more stable, and the CV spread (±std) shows when two models are
  effectively tied.
- **Final model:** the experiment with the best CV mean is refit on all of train + validation and
  scored **once** on the test set.

### 3.5 Metrics (`metrics`)

| Metric | Meaning | Notes |
|---|---|---|
| `r2_log` | Fraction of variation in log price explained | 1 = perfect, 0 = no better than guessing the average, < 0 = worse than that |
| `rmse_log` | Root mean squared error on log price | About a typical % error: 0.30 means off by about ×1.35. Penalizes big misses. Used to tune α. |
| `mae_$` | Mean absolute error in dollars | Pulled up by large misses on expensive cars |
| `median_ae_$` | Median absolute error in dollars | Typical miss: half of all predictions are closer than this |
| `mape_%` | Mean absolute % error | A $3k miss on a $10k car counts the same as a $30k miss on a $100k car |

---

## 4. The experiments

The experiments form a ladder: each step changes **one** thing from an earlier step, so the score
change between steps measures the value of that one thing.

| # | Model | Features | What it tests |
|---|---|---|---|
| 0 | Median baseline | none | The floor. How much do features help at all? |
| 1 | OLS | age, log mileage | How far does "old + high mileage = cheap" go? |
| 2 | OLS | + engine specs, accident, title, electric | Value of specs and history |
| 3 | OLS | + brand, fuel, transmission type | Value of knowing who made the car |
| 3b | OLS | + model name (every model its own column) | Can plain OLS use a 1,898-value feature without overfitting? |
| 4 | Ridge | same as 3 | Does regularization help when there are few columns? |
| 5 | Ridge | same as 3b | Does regularization make the model name usable? |
| 6 | Ridge | + exterior/interior color | Do colors carry real signal? |
| 7 | Lasso | same as 3 | L1 vs L2 regularization |
| 8 | Lasso | same as 3b | L1 vs L2 with many columns |

---

## 5. Results

Split sizes: 2,805 train / 601 validation / 602 test.

### 5.1 Train vs. validation vs. CV

| # | Model | Train R² | Val R² | **CV R² (± std)** | Val MAE | Val median AE | Val MAPE |
|---|---|---|---|---|---|---|---|
| 0 | Median baseline | 0.00 | 0.00 | −0.01 ± 0.00 | $26,868 | $16,500 | 87.5% |
| 1 | OLS age+miles | 0.55 | 0.55 | 0.550 ± 0.016 | $21,185 | $9,305 | 47.2% |
| 2 | OLS numeric only | 0.72 | 0.71 | 0.715 ± 0.019 | $17,007 | $6,384 | 35.8% |
| 3 | OLS all features | 0.81 | 0.82 | 0.803 ± 0.014 | $12,704 | $5,553 | 28.8% |
| 3b | OLS + model | **0.97** | 0.81 | 0.798 ± 0.033 | $12,282 | $4,805 | 28.3% |
| 4 | Ridge (α=1) | 0.81 | 0.82 | 0.803 ± 0.013 | $12,652 | $5,605 | 28.8% |
| **5** | **Ridge + model (α=1)** | 0.94 | 0.86 | **0.844 ± 0.015** | $10,483 | $4,614 | 24.7% |
| 6 | Ridge + model + colors (α=0.3) | 0.97 | 0.86 | 0.841 ± 0.018 | $9,756 | $4,892 | 24.2% |
| 7 | Lasso (α=0.0001) | 0.81 | 0.82 | 0.803 ± 0.014 | $12,711 | $5,570 | 28.8% |
| 8 | Lasso + model (α=0.0001) | 0.94 | 0.86 | 0.840 ± 0.021 | $10,765 | $4,796 | 24.5% |

### 5.2 Final test result

Best by CV: **#5 Ridge + model (α=1)**, refit on train + validation and scored once on the test set:

| R² (log) | RMSE (log) | MAE | Median AE | MAPE |
|---|---|---|---|---|
| **0.877** | 0.299 | $10,005 | $3,894 | 22.2% |

The test score is close to (slightly above) the CV estimate of 0.844, so the model selection did not
overfit the validation data.

---

## 6. Interpreting the results

**Each feature group adds real information.** Going down the ladder, CV R² rises
0.55 → 0.72 → 0.80 → 0.84.
Age and mileage alone explain over half the variation. Engine specs add another 17 points, and
brand adds about 9 more.

**Experiment 3b shows overfitting.** Adding the model name to plain OLS lifts the *training*
R² from 0.81 to 0.97 but leaves validation at 0.81, and the CV spread doubles (±0.033). The cause:

- With the model name included there are about 1,600 columns but only 2,805 training cars.
- 979 of the 1,535 models in the training set appear exactly once.
- OLS gives each of those single-car models whatever coefficient exactly explains that one car's
  price. That's memorization, not a general pattern.

**Ridge fixes it (experiment 5).** The same features with an L2 penalty give the best CV R² (0.844).
The penalty only lets a rare model's coefficient grow large when the data really supports it, so
common models (F-150, M3, Corvette) get useful adjustments and rare ones stay near zero. This
contrast between 3b and 5 is the clearest demonstration of why regularization matters here.

**The gain from the model name is capped by unseen models.** About 33% of test cars have a
model name that never appears in training, so for them the model falls back on brand and specs.
More data, or grouping model names into families (e.g. "M3 Base" and "M3 Competition" → "M3"),
could help.

**Without the model name, Ridge = Lasso = OLS (experiments 3, 4, 7).** With only about 75 columns
and 2,800 cars, OLS isn't overfitting, so a penalty has nothing to fix. The tuned α values are
small, and all three are within 0.001 R².

**Lasso ≈ Ridge with the model name (8 vs 5).** The two are statistically tied (0.840 vs 0.844, well
within one std). Ridge is preferred because it's slightly better and more stable. Lasso's tuned α is
tiny, so it isn't zeroing out many features.

**Colors don't help (6 vs 5).** On the single validation split, colors look slightly better
($9.8k vs $10.5k MAE). Under CV they're tied or slightly worse (0.841 vs 0.844). Their
coefficients are noise: one run gave "Dark Gray Metallic" a +490% price effect. That's a rare,
car-specific color name acting as a stand-in for one specific expensive car. **This is the
reason the final model is chosen by CV rather than by the single validation split.**

### 6.1 What drives price (Ridge without the model name, #4)

Coefficients are on log price, so a coefficient c means price × e^c.
Numeric features are per 1 standard deviation, after the other features are accounted for:

| Feature | 1 std ≈ | Effect |
|---|---|---|
| Age | 6.1 years | **−29%** |
| Mileage | ×3.4 miles (e.g. 15k → 51k) | **−23%** |
| Horsepower | 121 hp | **+21%** |
| Engine size | (liters) | +19% |
| Accident reported | yes vs. no | ≈ −9% |
| Clean title | yes vs. no | ≈ +7% |
| Cylinders, turbo, # speeds | | ≈ 0 to +3% (mostly redundant with HP and liters) |

The accident and clean-title rows are converted from per-std to "yes vs. no", so treat them as
approximate.

**Brand effects** (relative to the model's baseline brand mix): Lamborghini +256%,
Ferrari +206%, McLaren +146%, Rolls-Royce +142%, Porsche +88%, Bentley +76%; Chrysler −41%,
Hyundai −36%, Dodge −32%, Kia −26%.

**Caveat about correlated features.** Rivian shows −47%. That doesn't mean Rivians are cheap. EV
brands are also covered by the `electric` flag, and when two features overlap, linear regression
splits their effect between them in ways that can look odd individually. The same applies to HP,
liters and cylinders. Read individual coefficients as "effect holding the other features fixed",
not as standalone truths.

---

## 7. Assumptions and limitations to keep in mind

- Blank `accident` and `clean_title` fields are assumed to mean "not reported".
- Missing engine specs are filled with the median, which is a rough guess for exotic cars.
- `REF_YEAR = 2024` is the newest model year in the data, not the actual listing date (unknown).
- These are listing (asking) prices, not sale prices.
- One random 70/15/15 split with seed 474. CV on train + validation guards against relying on a lucky split.
- `data/used_cars_with_msrp.csv` (original MSRP joined in) isn't used yet: only 43% of rows matched.

## 8. Possible next experiments

- Implement linear regression with gradient descent yourself and check it matches sklearn's OLS.
- Group model names into families to reduce the unseen-model problem.
- Add polynomial/interaction terms (e.g. age × brand: luxury cars may depreciate faster).
- Compare against a nonlinear model (random forest, gradient boosting).
- Add original MSRP as a feature for the matched subset.
- Error analysis: which cars does the model miss worst on? Look at `results/pred_vs_actual.png`.
