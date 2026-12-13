# Planetary Defence Analytics – Problem Statement & Requirements

> Brief link: _(paste here)_
> Due date: _(fill in)_
> Dataset: [pha_dataset.csv on Google Drive](https://drive.google.com/file/d/1yiXEPQl7zGZ592AJT4Hm4cp3oW406dxV/view?usp=sharing)

---

## 1. Problem statement

### From the brief (summary)
Every catalogued asteroid has measurable **orbital** properties (how it moves around the Sun) and **physical** properties
(how big and how reflective it is), plus a measure of **how close its path comes to Earth's orbit**. A small fraction are
formally classified as **Potentially Hazardous Asteroids (PHAs)**, and thousands more are only partially characterized.
With hundreds of thousands of objects and new discoveries arriving all the time, checking each one by hand is not feasible.
The project applies **machine learning** to:
1. **classify** hazard status,
2. **predict** physical properties (diameter),
3. **discover** natural groupings, using only orbital and physical characteristics.

### In my own words
> Nearly a million space rocks have been catalogued, and only a few are dangerous to Earth. Nobody can review them all by hand.
> Can a computer learn to **spot the risky ones**, **estimate the size of the ones never measured**, and **find families of
> similar asteroids**, all from data astronomers already have?

### The three questions
| # | Question | ML type | Analogy |
|---|---|---|---|
| 1 | Is this asteroid hazardous? (Yes/No) | **Classification**: supervised | A spam filter: spam or not spam |
| 2 | How big is it? (km) | **Regression**: supervised | Estimating a house price from its features |
| 3 | Which asteroids belong together? | **Clustering**: unsupervised | Sorting mixed photos into piles without being told the categories |

---

## 2. Real-world use cases

| Use case | Who | How this project helps | Linked case |
|---|---|---|---|
| **Planetary defence and risk triage** | Space agencies | Hazard classification ranks which new objects need telescope tracking first; automatic flagging reduces astronomers' manual review | Case 1 |
| **Characterizing new objects** | Astronomers | Many asteroids have well-known orbits but unknown size (measuring diameter needs special conditions); models estimate size from easier-to-observe features | Case 2 |
| **Orbital family and population studies** | Researchers | Clustering groups asteroids that may share an origin (fragments of one parent body) and can reveal unlabelled structure | Case 3 |
| **Mission planning and observation scheduling** | Observatories | Proximity and classification results help schedule follow-up observations and share tracking resources | All cases |

---

## 3. Dataset

| Item | Details |
|---|---|
| Source | NASA/JPL small-body catalogue, provided via Google Drive (link above) |
| File | `data/pha_dataset.csv` (~458 MB, git-ignored because it exceeds GitHub's 100 MB limit) |
| Format | CSV, one row per catalogued asteroid |
| Shape | **958,524 rows × 45 columns** (confirmed in notebook 01) |

### Feature categories
| Category | Description | Example columns |
|---|---|---|
| Identifiers | Unique designation and name | `full_name`, `id`, `pdes` |
| Orbital elements | Shape and orientation of the orbit | `a`, `e`, `i`, `om`, `w`, `ma` |
| Physical properties | Size and reflectivity | `diameter`, `albedo`, `H` |
| Proximity metrics | How close the orbit comes to Earth | `moid`, `moid_ld` |
| Classification flags | Existing hazard and near-Earth labels | `pha`, `neo`, `class` |

### Column reference
| Column | Meaning | Role in modeling (brief) |
|---|---|---|
| `id`, `spkid`, `pdes`, `full_name`, `name`, `orbit_id` | Designation, catalogue number, name | Identifier: **drop** |
| `neo` | Near-Earth Object flag (Y/N), q < 1.3 AU | Existing label, **not a target** |
| `pha` | Potentially Hazardous flag (Y/N), **MOID ≤ 0.05 AU and H ≤ 22.0** | **Target: Case 1** |
| `H` | Absolute magnitude: brightness, a proxy for size (lower = bigger) | Predictor for diameter |
| `diameter` | Estimated or measured diameter, km | **Target: Case 2** |
| `albedo` | Surface reflectivity (0–1) | Predictor for diameter |
| `e` | Eccentricity: how stretched the orbit is (0 = circle) | Genuine predictor (all cases) |
| `a` | Semi-major axis: average distance from the Sun, AU | Genuine predictor |
| `q` | Perihelion: closest approach to the Sun, AU | Near-duplicate of `moid`, **leakage for Case 1** |
| `i` | Inclination: tilt of the orbit, degrees | Genuine predictor, useful for clustering |
| `om`, `w`, `ma` | Orientation angles, degrees | Predictors, but **cyclic (0–360°)** |
| `ad` | Aphelion: farthest from the Sun = a(1+e) | Can indirectly leak `q` |
| `n` | Mean motion, deg/day (derived from `a`) | Genuine predictor |
| `per`, `per_y` | Orbital period in days / years (derived from `a`) | Genuine predictor |
| `moid` | Minimum Orbit Intersection Distance to Earth, AU | **Strong leakage: exclude for Case 1** |
| `class` | Expert orbital family (MBA, APO, ATE, AMO, TNO, TJN…) | Interpreting clusters only, **not a feature** |

### What notebook 01 found
- PHAs are **2,066 of ~938,600 labelled rows (0.22%)**, which makes the classes heavily imbalanced.
- `pha` is blank for ~2% of rows: exactly the rows where `moid` is missing.
- `diameter` and `albedo` are missing for the **same ~86%** of rows, leaving ~136k rows with a known diameter for Case 2.
- Copies and formulas: `moid_ld` = `moid` × 389, `per_y` = `per` ÷ 365.25, `n` = 360 ÷ `per`, `q` = a(1−e), `ad` = a(1+e);
  epoch columns are one date in three formats.
- The PHA rule (`moid` ≤ 0.05 and `H` ≤ 22) reproduces **2,047 of 2,066** PHA labels, which proves the leakage.
- Columns with no information: `equinox` (one value), `prefix` (~100% empty).
- Not mentioned in the brief: 11 `sigma_*` columns, `rms` and `diameter_sigma` (measurement uncertainty).

---

## 4. Project cases (all three are compulsory)

### Case 1: Classification, predict PHA status
| Requirement | Plan |
|---|---|
| Predict `pha` from orbital and physical parameters | Exclude `moid`, `moid_ld`, `q`, `ad`, `class`, `neo` (leakage) |
| Train and compare **at least 3 classification models** | e.g. Logistic Regression, Decision Tree, Random Forest |
| Apply **class-imbalance handling** | `class_weight='balanced'` and/or **SMOTE** |
| Think about evaluation for a rare class | Judge by **recall, precision, F1 and confusion matrix**, not accuracy |

### Case 2: Regression, predict diameter
| Requirement | Plan |
|---|---|
| Predict `diameter` from brightness and other physical/orbital features | Train only on rows where `diameter` is known (~136k) |
| Train and compare **at least 3 regression models** | e.g. Linear Regression, Random Forest, Gradient Boosting |
| Evaluate | MAE, RMSE, R² |

### Case 3: Clustering, find natural groups
| Requirement | Plan |
|---|---|
| Group asteroids by **orbital elements only**, independent of PHA/NEO labels | Inputs such as `a`, `e`, `i`; scale the features first |
| Run **K-Means** (and optionally **DBSCAN**) and compare **silhouette scores** and interpretations | Use a random sample, since silhouette on 958k rows is too slow |
| Justify **k** for K-Means | Elbow method and/or silhouette score across a range of k |
| DBSCAN (optional): tune `eps` and `min_samples` | k-distance graph, not default values |
| Interpret | What does each cluster mean astronomically? Compare clusters with `class`, `neo`, `pha` |

---

## 5. Approach / workflow

| Step | Brief step | Notebook | Status |
|---|---|---|---|
| 1 | Dataset understanding: shape, types, statistics; identifiers vs predictors vs leakage | `01_dataset_understanding.ipynb` | ✅ |
| 2 | Data cleaning: no target imputation; per-column missing-value decisions; duplicates and impossible values | `02_data_cleaning.ipynb` | ✅ |
| 3 | EDA & visualization: univariate, bivariate vs targets, correlation heatmap, skewness/outliers | `03_eda.ipynb` | ✅ |
| 4 | Data preprocessing: skewness/outliers, scaling, encoding; one prepared file per case | `04_preprocessing.ipynb` | ✅ |
| 5 | Feature selection: leakage/derived checks (AUC, formula, VIF) + RF importance and mutual information | `05_feature_selection.ipynb` | ✅ |
| 6 | Model building – Case 1: Classification (LR, DT, RF + class_weight vs SMOTE) | `06_case1_classification.ipynb` | ✅ |
| 6 | Model building – Case 2: Regression (LinReg, DT, RF, KNN × 2 feature sets) | `07_case2_regression.ipynb` | ✅ |
| 6 | Model building – Case 3: Clustering (K-Means + DBSCAN) | `08_case3_clustering.ipynb` | ✅ |
| 7 | Model evaluation: metric choice and why, PR-AUC vs ROC-AUC, F2, errors by size, internal vs external cluster metrics, cross-validation, stability | `09_model_evaluation.ipynb` | ✅ |
| 8 | Model saving (joblib) + MLflow tracking of every Case 1/Case 2 model + Case 3 settings table (optional step, done) | `11_model_saving_tracking.ipynb` | ✅ |
| 10 | Streamlit app: hazard, size and family for one asteroid with SHAP explanations; deployed on Streamlit Cloud | `12_app_preparation.ipynb`, `app/streamlit_app.py` | ✅ |
| 9 | Explainable AI (SHAP): bar, beeswarm, waterfall, force and dependence plots for the Case 1 and Case 2 winners; comparison with Step 5 | `10_explainable_ai.ipynb` | ✅ |

_Step 6 of the brief (model building) is split into one notebook per case._

---

## 6. Step 2: Data cleaning decisions

### What the brief requires
1. **Never impute the target.** Targets must be real observed values. Drop rows with null `diameter` for Case 2 and null `pha` for Case 1.
   Imputing a target creates made-up labels and misleading metrics.
2. **Decide per column** whether to drop or impute missing values, based on **how much** is missing and **why**.
3. **Check for duplicates** and **inconsistent or invalid values** (e.g. physically impossible orbital parameters).

### Where the cleaning happens
| Notebook | What it does |
|---|---|
| `02_data_cleaning.ipynb` | Fixes problems that are wrong **for every case** (invalid values, useless columns) and saves **one** clean file |
| `04`, `05`, `06` (case notebooks) | Each keeps only the rows **its own target** needs (drop null `pha` in 04, null `diameter` in 05) |

> Why not drop everything in 02? Dropping rows without a diameter at the start would remove 86% of the data from Case 1 for no reason.
> Like a master design file: each screen uses only the components it needs.

### Targets (never imputed)
| Case | Target | Treatment | Rows left (approx.) |
|---|---|---|---|
| Case 1 | `pha` | Drop rows where `pha` is null (~2%, the same rows where `moid` is null) | ~938,600 |
| Case 2 | `diameter` | Drop rows where `diameter` is null (~86%) | ~136,200 |
| Case 3 | *(none)* | Nothing to drop | all |

### Missing values: per-column decisions
Class rule: **under 5–7% → remove rows · 10–25% → impute · over 50% → drop column**, always asking *why* it is missing.

| Column | Missing | Why it's missing | Decision |
|---|---|---|---|
| `prefix` | ~100% | Almost no objects have a prefix | Drop the column (identifier, no information) |
| `name` | ~98% | Most asteroids only get a number, never a name | Drop the column (identifier) |
| `diameter` | ~86% | Size needs special observation conditions | Case 2 target: drop null rows in Case 2 only; never imputed |
| `albedo` | ~86% overall, **under 1% inside Case 2's rows** (135,100 of 136,209) | Measured together with diameter | Case 2: under 1%, so drop those rows (median fill is an acceptable alternative because it's a feature). Case 1: too empty, **not used** |
| `diameter_sigma` | ~86% | Uncertainty of diameter | Drop the column (uncertainty, not a feature) |
| `pha` / `moid` | ~2% | No Earth-distance, so no label can be decided | Case 1: drop null rows. `moid` is excluded from Case 1 anyway (leakage) |
| `sigma_*` (11 columns) | ~2% | Measurement uncertainty | Drop the columns (❓ confirm with guide) |
| `H` | 0.65% | Brightness not recorded | Under 5–7%, so drop rows in the cases that use `H` (median fill is acceptable because it's a feature) |
| `neo`, `ad`, `per_y`, `moid_ld` | a handful of rows | n/a | Tiny, so drop rows if the column is used |

**Why we don't fill `diameter` or `albedo` with the median:** 86% of the column would become one fake value (~4 km),
drowning out the real measurements, the same lesson as TMDB's budget = 0. The **Case 2 model itself** is the proper way
to estimate missing sizes.

**Bias note:** the 14% with a measured size are probably not a random sample. Big, bright objects are easier to measure, so Case 2 results
are most reliable for asteroids similar to the ones it learned from.

### Duplicates
- Notebook 01 found **0 duplicate rows** and **0 repeated `id`s**. Re-check in 02 (identify → treat → check again).

### Invalid and physically impossible values
TMDB rule: **exceptional value → keep · mistake / impossible → treat as missing or remove**.

| Check | Physical rule | Seen in notebook 01 | Planned decision |
|---|---|---|---|
| Eccentricity `e` | 0 ≤ e < 1 for an orbit bound to the Sun | 4 rows with e ≥ 1 (escaping objects) | Remove: not a closed orbit, period is meaningless |
| Semi-major axis `a` | Must be positive | 4 rows negative (the same escaping objects) | Remove (together with e ≥ 1) |
| Period `per` / `per_y` | Must be above 0 | Minimum is 0 | Check and remove impossible rows |
| Inclination `i` | 0–180° | Max 175° (backwards orbit) | **Keep**: rare but real (exceptional) |
| Angles `om`, `w`, `ma` | 0–360° | To check | Remove values outside the range |
| `albedo` | 0–1 | Max exactly 1.0 ("perfect mirror") | Check the extremes; decide keep or remove |
| `diameter` | Above 0 | Min 2.5 m (plausible) | Keep |
| `H` | Brightness scale | −1.1 to 33.2 | Check the extremes |

### Results from notebook 02 (done)

Method follows the class notebook *1.DataCleaning.ipynb*: understanding → unique values → unrealistic values (% then remove, `reset_index`) → outliers (boxplots + IQR) → save.

| Finding | Treatment |
|---|---|
| 26 unused columns (identifiers, constant, dates, uncertainty, copies) | Dropped → **19 columns** kept (`id`, `full_name` kept for reference) |
| Extra spaces in `full_name` | Stripped |
| 0 duplicates | Nothing to do |
| 4 hyperbolic objects (e ≥ 1, a < 0, incl. 'Oumuamua) | **Removed**: not in orbit |
| 93 `ma` values outside 0–360° | **Wrapped** with `% 360`: same angle, correct format |
| 1 `ma` missing (circular orbit, e = 0) | **Removed** |
| 114 retrograde orbits (i > 90°) | **Kept**: rare but real |
| 24 `albedo` = 1.0 | **Set to missing**: a ceiling, not a measurement |
| 25 `albedo` < 0.01 | **Set to missing**: darker than any known asteroid surface |
| Dwarf planets (H < 3), metre-sized NEOs (H > 30), distant objects (a > 100 AU) | **Kept**: real objects |
| Missing `pha`, `diameter`, `albedo`, `H` | **Nothing imputed**: rows dropped per case in 04 |
| IQR outliers: 2–5% per orbital column; **100% of PHAs** are `moid` outliers (99.95% in `q`); the diameter upper bound is ~10 km | **Identified, not capped.** Capping would erase hazardous asteroids, shrink Ceres from 939 km to 10 km, and alter the Case 2 target |

Inside Case 2's rows (136,209): `albedo` missing 1,158 (0.9%), `H` missing 4,164 (3.1%), both under 5–7%, so drop rows.
Inside Case 1's rows (938,599): `H` missing 6,262 (0.67%), so drop rows.

**Result:** 958,524 → **958,519 rows** (5 removed), 45 → **19 columns**.

### Presentation line
> *"I never filled in an answer column. Each case trains only on real, observed labels. I cleaned feature gaps based on how much
> and why they were missing, and removed only values that break physics, like orbits that escape the Sun."*

---

## 7. Step 3: Exploratory Data Analysis & Visualization

### What the brief requires
1. **Univariate analysis**: histograms/KDE for numeric columns (`e`, `a`, `i`, `H`, `diameter`, `moid` …), bar plots for categorical ones (`neo`, `pha`, `class`), showing shape, skewness and class balance.
2. **Bivariate analysis**: each feature against the target (e.g. `moid` vs `pha`, `H` vs `diameter`), looking for predictive power or leakage.
3. **Correlation heatmap**: check for multicollinearity before feature selection.
4. **Skewness and outliers**: decide whether they are genuine extreme objects or data issues.
5. Matplotlib, Seaborn or Plotly (we use Matplotlib + Seaborn, like the class).

### How Step 3 connects to Steps 1 and 2
| Earlier finding | Step 3 result |
|---|---|
| Step 1: PHAs 0.22% | Bar plots: PHA bar almost invisible; NEOs 2.4%, MBA 89% |
| Step 1: `moid`, `q`, `class` leak | `moid` boxes for N/Y don't overlap; PHAs exist only in APO/ATE/AMO/IEO |
| Step 1: `H` ↔ `diameter` −0.57 | `H` ↔ **log10(diameter) −0.83**, an almost straight line on a log axis |
| Step 1: `a`/`ad`/`per_y` are formulas | Heatmap: a–ad 1.00, a–per_y 0.98, q–moid 1.00 |
| Step 2: outliers kept | Skewness up to ~950 (`per_y`), but all extremes are real objects (Sedna, Ceres, dwarf planets) |
| Step 2: diameter bias note | Confirmed: diameter known for 14.6% of MBA vs 3.7% of NEOs; measured median H 15.2 vs 17.1 |

### Results (notebook 03)
| # | Insight | Impact on Step 4 |
|---|---|---|
| 1 | Heavy imbalance: PHA 0.22%, NEO 2.4%, MBA 89% | Case 1: class_weight / SMOTE; recall / F1 |
| 2 | `moid`, `q`, `class` give the PHA answer away | Exclude from Case 1 |
| 3 | `e` is the strongest honest PHA clue (median 0.56 vs 0.14) | Keep `e`, `a`, `i` for Case 1 |
| 4 | `H` → `log10(diameter)` is nearly linear (−0.83); albedo adds the dark/bright effect | Case 2: `H` + `albedo`; predict `log10(diameter)` |
| 5 | Measured diameters are biased towards big main-belt bodies | State the limit of Case 2 for small NEOs |
| 6 | Orbits form visible families (main belt, Kirkwood gaps, Hungarias, Trojans) | Case 3: cluster on `a`, `e`, `i` |
| 7 | `a`/`ad`/`per_y` and `q`/`moid` repeat each other | Keep `a`; drop `ad`, `per_y`, `n` as duplicates |
| 8 | Extreme skew is real astronomy | Log transform + scaling instead of capping |
| 9 | Angles `om`, `w`, `ma` correlate with nothing (~0) | Likely weak predictors (sin/cos if used) |

Scatter plots use a random sample of 20,000 rows (`random_state=42`); skewed columns are shown on a log scale.

---

## 8. Step 4: Data Preprocessing

### What the brief requires
1. **Address skewness and outliers** using a method you can justify.
2. **Scale numeric features** where the planned algorithm requires it.
3. **Encode categorical fields** appropriately for the chosen models.

### How Step 4 connects to Steps 1–3
| Earlier finding | Step 4 decision |
|---|---|
| Steps 1 + 3: `moid`, `q`, `class`, `neo` leak the PHA answer | Not Case 1 features |
| Steps 1 + 3: `ad`, `per_y`, `n` are formulas of `a` | Dropped, keep `a` |
| Step 2: targets never imputed; small feature gaps → drop rows | Case rows: pha + H known (932,336); diameter + albedo + H known (131,188, −3.7%) |
| Step 2: outliers kept | Shrunk with log10, not capped |
| Step 3: skew `a` ≈ 859, `diameter` ≈ 26; H vs log10(diameter) −0.83 | log10 on `a`, `diameter` (target), `albedo` |
| Step 3: angles are cyclic | sin/cos encoding |

### Decisions
| Requirement | Decision | Justification |
|---|---|---|
| Skewness | log10 on `a` (859 → 6.3), `diameter` (26 → 0.7), `albedo` (1.6 → 0.37) | Distances and sizes grow by multiplication |
| | No log on `e`, `i`, `H` | Log over-corrects `e` (→ −1.1) and `i` (→ −0.65); `H` is already logarithmic |
| Outliers | Kept and shrunk by the log (farthest `a`: 931 → 38 std from the mean) | They are the PHAs and real bodies; trees are robust |
| Scaling | StandardScaler for Logistic Regression, KNN, Linear Regression, K-Means, DBSCAN; none for trees | MinMax on raw `a` squeezes 99.6% of asteroids below 0.001 |
| | Scaler fitted on training rows only, inside each case notebook | Prevents test-data leakage |
| Encoding | `pha` Y/N → 1/0; `om`, `w`, `ma` → sin + cos; `class`/`neo` not features (one-hot would be the method) | Models need numbers; angles are cyclic |

### Prepared files (unscaled)
| File | Rows | Features | Target |
|---|---|---|---|
| `data/case1_classification.csv` | 932,336 | `log_a`, `e`, `i`, `H` + 6 sin/cos | `pha` (1/0), 2,066 = 1 |
| `data/case2_regression.csv` | 131,188 | `H`, `log_albedo`, `log_a`, `e`, `i` | `log_diameter` (+ `diameter` in km for reporting) |
| `data/case3_clustering.csv` | 958,519 | `log_a`, `e`, `i` | none (`class`, `neo`, `pha` for comparison only) |

---

## 9. Step 5: Feature Selection

### What the brief requires
1. Investigate which features are genuinely **independent** versus **derived from or correlated with the target**.
2. Apply a **feature selection technique** to identify and select the most important features.

### Techniques
| Requirement | Technique | Plain meaning |
|---|---|---|
| 1 | Single-feature ROC-AUC | How well one column alone separates PHA from non-PHA (0.5 = coin toss, 1.0 = the answer) |
| 1 | Formula check | Can the target be rebuilt from a feature? |
| 1 | VIF | How well the other features predict this one (1 = independent, ∞ = exact formula) |
| 2 | Random Forest importance (main) + Mutual Information (second opinion) | How much each column helps; selection rule: keep if importance > 1% |

Selection uses **training rows only** (80/20 split, `random_state=42`, stratified for Case 1), the same rule as Step 4's scaler.

### How Step 5 connects to Steps 1–4
| Earlier step | Step 5 evidence |
|---|---|
| Step 1: `moid`, `q`, `class`, `neo` should leak | Single-feature AUC: moid 0.994, q 0.994, class/neo 0.989 |
| Steps 1 + 3: `a`, `ad`, `q`, `per_y`, `n` are formulas | VIF: a, ad, q infinite (q + ad = 2a); per_y 49 |
| Step 3: angles correlate with nothing | RF importance: 6 sin/cos columns ~2% together; AUC 0.50–0.51 |
| Step 4: per-case files, fit on train only | Same split reused |

### Results
| Case | Selected features | Removed | Evidence |
|---|---|---|---|
| 1: PHA | `log_a`, `e`, `i`, `H` | `moid`, `q`, `class`, `neo` (leakage); `ad`, `per_y`, `n` (formulas of `a`); 6 angle columns | RF importance: e 46%, H 26%, log_a 23%, i 2.5%; VIF < 2 |
| 2: Diameter (main, honest) | `H`, `log_a`, `e`, `i` | `log_albedo`, which is largely derived from the target | R² (RF) 0.85 |
| 2: Diameter (comparison) | + `log_albedo` | – | R² (RF) 0.97, but partly circular |
| 3: Clustering | `log_a`, `e`, `i` | angles, physical columns | Correlation ~0.1 → independent |

**Key discovery: `albedo` is derived from `diameter`.** Diameter is rebuilt from `H` + `albedo` with the standard formula
D = 1329/√albedo × 10^(−H/5) at correlation **0.98** (68% of asteroids within ~12%). Surveys measure diameter and *calculate* albedo from it.
For new asteroids of unknown size, albedo is also unknown, so the honest model leaves it out. Both sets are trained in Case 2 because the brief lists albedo as a predictor.

**Senior-review addition: ablation of the angle columns (notebook 05, section 3.1b).** Importance said the 6 angle columns are ~2% together.
Testing with and without them (PR-AUC on validation rows taken from the training set):

| Model | 4 features | + orientation `om`, `w` | + position today `ma` (control) |
|---|---|---|---|
| Gradient Boosting | 0.650 | **0.733** | 0.658 |
| Random Forest | 0.558 | 0.513 | 0.470 |

Orientation carries real signal (`moid` depends on how the orbit is turned in space), but only a boosting model can use it; `ma` adds nothing, as physics predicts.
**Decision, scope unchanged:** the main Case 1 features stay `log_a`, `e`, `i`, `H`, because a model with the orientation angles partly re-computes `moid` (the label's definition).
`om`/`w` are used only for a full-orbit comparison in Step 6. Lesson: importance is a hint, ablation is evidence.

---

## 10. Step 6: Model Building

### What the brief requires
1. Case 1 (classification): train and compare **at least 3 models**
2. Case 2 (regression): train and compare **at least 3 models**
3. Case 3 (clustering): run **K-Means or DBSCAN**
4. Compare results across models within each case – don't settle on the first one that runs

### How Step 6 connects to Steps 1–5
| Earlier step | Used in Step 6 |
|---|---|
| Step 1: PHA is 0.22% of rows | Case 1 judged by recall / F1; a do-nothing model has 99.78% accuracy and 0 recall |
| Step 1 + 5: `moid` leaks PHA | Not used → Case 1 precision has an honest ceiling (~30%) |
| Step 2: outliers kept, targets never imputed | Extreme orbits and Ceres stay in training |
| Step 3: families in `a` vs `e` / `i` | DBSCAN rediscovers them in Case 3 |
| Step 4: per-case files, StandardScaler fitted on training rows only | Same files, same rule |
| Step 5: selected features, 80/20 split, `random_state=42` | Same features and split in all three notebooks |

### Results – Case 1: PHA classification (`06_case1_classification.ipynb`, test = 186,468 rows, 413 PHAs)
| Model | Recall | Precision | F1 | PHAs missed | False alarms |
|---|---|---|---|---|---|
| Logistic Regression (balanced) | 0.998 | 0.123 | 0.219 | 1 | 2,937 |
| Decision Tree (balanced, depth 10) | 0.961 | 0.294 | 0.450 | 16 | 953 |
| **Random Forest (balanced, 100 trees, depth 10)** | **0.983** | **0.303** | **0.463** | **7** | **933** |
| Random Forest (no balancing) | 0.305 | 0.750 | 0.434 | 287 | 42 |
| Logistic Regression + SMOTE | 0.995 | 0.127 | 0.226 | 2 | 2,818 |
| Decision Tree + SMOTE | 0.966 | 0.308 | 0.467 | 14 | 897 |
| Gradient Boosting (balanced, senior review) | 0.973 | 0.332 | 0.495 | 11 | 808 |

- **Chosen: Random Forest (balanced)** – ROC-AUC 0.996, fewest PHAs missed at the 0.5 cut-off. DT + SMOTE ties on F1 (0.467 vs 0.463) but misses twice as many PHAs → recall breaks the tie.
- **Gradient Boosting (senior review):** tuning by 3-fold CV on training rows confirmed the defaults (learning_rate 0.1, 31 leaves, PR-AUC 0.597). It has the top F1 at 0.5 but misses 11.
  **Fair comparison at equal recall** (cut-off chosen from out-of-fold training predictions to keep 98.5% of training PHAs): RF recall 0.985 / precision 0.300 / 6 missed / 948 false alarms vs
  GB 0.983 / 0.305 / 7 / 926 → **tied**. GB ranks better at the top (top 500: 252 PHAs vs 195), so it is the better choice only if follow-up capacity is small.
- **Full-orbit comparison (+ `om`, `w`, GB):** PR-AUC 0.676, recall 0.985, precision 0.327, 839 false alarms. Orientation explains part of the precision gap, but this model partly re-computes `moid` → comparison only.
- Balancing is essential (no balancing → 70% of PHAs missed); class_weight and SMOTE give the same effect.
- Cut-off kept at 0.5: raising it to 0.8 lifts F1 to 0.51 but misses 33 PHAs instead of 7.
- Precision ceiling: a hand rule "q ≤ 1.3 AU and H ≤ 22" gives recall 0.978 / precision 0.216. The forest beats it, but only `moid` (removed – leakage) could separate the rest. The model is a **screening tool**: ~1,340 flagged out of 186k, containing 98% of PHAs.

### Results – Case 2: Diameter regression (`07_case2_regression.ipynb`, test = 26,238 rows, target `log_diameter`)
| Model | R² main | R² + albedo | Median % error (km), main |
|---|---|---|---|
| Calculator baseline (formula, albedo 0.14) | 0.533 | – | 35.4% |
| Linear Regression | 0.777 | 0.964 | 22.1% |
| Decision Tree (depth 12) | 0.828 | 0.966 | 14.9% |
| **Random Forest (100 trees, depth 12)** | **0.847** | **0.972** | **14.8%** |
| KNN (k = 10) | 0.839 | 0.966 | 14.7% |
| Gradient Boosting (senior review) | 0.847 | – | 14.8% |
| Physics-informed: predict albedo from orbit → formula (senior review) | 0.779 | – | 18.9% |

- **Chosen: Random Forest on `H`, `log_a`, `e`, `i`** – best R², MAE (0.083 log) and RMSE; KNN is a near tie on median % error.
- With albedo even Linear Regression reaches 0.96 – it re-discovers the size formula (Step 5), so it is reported as a comparison only.
- The honest model's error correlates −0.62 with albedo: dark asteroids are under-estimated, bright ones over-estimated.
- Gradient Boosting ties the forest → the limit is missing information (albedo), not the algorithm. The physics-informed two-step idea **lost** (the orbit predicts albedo with R² only 0.345).

### Results – Case 3: Clustering (`08_case3_clustering.ipynb`, features `log_a`, `e`, `i`, scaled)
| | K-Means (k = 3, all 958,519 rows) | DBSCAN (eps 0.4, min_samples 20, 20k sample) |
|---|---|---|
| Groups | TNOs (a ≈ 44 AU) + main belt split into calm (i ≈ 6°) / stirred-up (i ≈ 15°, 7.3% NEO) | Main belt, Hungarias (a ≈ 1.9 AU, i ≈ 22°), Trojans (a ≈ 5.2 AU, 100% TJN), Hildas (a ≈ 4.0 AU), 3 high-tilt families + 5% noise |
| Silhouette | **0.357** | 0.267 (without noise) |
| ARI vs official class | 0.173 | **0.706** |

- k chosen by silhouette (best at k = 3, 0.357; k = 2 0.355) and the elbow bend at 3–4.
- **DBSCAN is the better fit**: asteroid families are one huge belt plus small odd-shaped groups, not round equal blobs. Silhouette prefers K-Means because it rewards round blobs – the two scores disagree, and ARI shows which grouping is meaningful.
- **All 37 PHAs in the sample are DBSCAN noise** – noise is 47.6% NEOs and 3.74% PHAs (≈ 20× the sample's 0.18%), found without labels or `moid`.
- **Noise as a hazard flag (senior review):** recall 1.0 but precision 0.037 (37 PHAs among 990 flags) vs Case 1 RF ~0.30 → useful as a label-free cross-check, not as the main warning system.

---

## 11. Step 7: Model Evaluation

### What the brief requires
1. Use metrics appropriate to each task: precision/recall/F1 (imbalanced classification), R²/RMSE/MAE (regression), silhouette or similar (clustering)
2. Discuss **why** a metric matters for this problem, not just its value

### How Step 7 connects to Steps 1–6
| Earlier step | Used in Step 7 |
|---|---|
| Step 1: PHA is 0.22% | Accuracy and ROC-AUC flatter the model → PR-AUC and F2 added |
| Step 3: sizes measured mostly for big main-belt asteroids | Case 2 errors split by size group |
| Step 4: diameter log-transformed | Errors judged on the log scale (relative error) |
| Step 5: split 80/20, `random_state=42` | Same split; cross-validation on training rows only |
| Step 6: winners; silhouette vs ARI disagreed | Re-checked with more metrics, train vs test, stability |

### Results (`09_model_evaluation.ipynb`)
**Case 1, Random Forest (balanced):**
| Metric | Value | Why it matters |
|---|---|---|
| Accuracy | 0.995 | Misleading: a "never warn" model scores 0.998 |
| **Recall** | **0.983** (406 of 413) | A missed PHA is the costly mistake → lead metric |
| Precision | 0.303 | The follow-up workload (933 false alarms), capped because `moid` was removed |
| F1 / **F2** | 0.463 / **0.679** | F2 weights recall 2× → matches the real cost; RF best on both (LR F2 0.41, DT 0.66) |
| ROC-AUC vs **PR-AUC** | 0.996 vs **0.480** | False-positive rate is only 0.5% of 186k safe asteroids, but 70% of warnings are false. PR-AUC shows RF ≫ LR (0.48 vs 0.21); ROC-AUC hides it (0.996 vs 0.993) |
| Train vs test F1 | 0.481 vs 0.463 | Small gap (train recall 1.000) |
| 5-fold CV | recall 0.986 ± 0.005, F1 0.481 ± 0.009, PR-AUC 0.505 ± 0.015 | Stable |

**Case 2, Random Forest (`H`, `log_a`, `e`, `i`):**
| Metric | Value | Why it matters |
|---|---|---|
| R² (log) | 0.847 | vs calculator baseline 0.533 → adds real knowledge |
| MAE (log) | 0.083 (= ×1.21) | Sizes span 10 m–939 km → relative error is the fair measure |
| RMSE (log) | 0.109 | Close to MAE → few wild misses |
| MAE / RMSE (km) | 1.08 / 4.08 km | km errors are dominated by a few big asteroids |
| Median % error | 14.8% | Plain-language headline |
| By size | < 1 km: 45.8% (over-estimated +38%) · 1–50 km: 13–15% · > 50 km: 24% (under −17%) · near-Earth: 37.6% (+17%) | Regression to the middle; only 105 test asteroids < 1 km, and most NEOs are small → 15% is a best case |
| Train vs test R² | 0.876 vs 0.847 | Small gap |
| 5-fold CV R² | 0.847 ± 0.0034 | Very stable |

**Case 3, K-Means (k = 3) vs DBSCAN (eps 0.4, min_samples 20), on the 20k sample:**
| Metric | K-Means | DBSCAN | Favours |
|---|---|---|---|
| Silhouette (higher) | 0.357 | 0.267 | K-Means |
| Davies-Bouldin (lower) | 1.079 | 0.632 | DBSCAN |
| Calinski-Harabasz (higher) | 5,692 | 744 | K-Means |
| **ARI vs class** (external) | 0.173 | **0.706** | **DBSCAN** |
| Stability | ARI 0.98 between random starts | 3 new samples: 5–7 clusters, ~4.9% noise, ARI 0.725–0.736, **all PHAs in noise** (36/36, 41/41, 49/49) | both stable |

- Internal metrics measure geometry only and disagree with each other. ARI checks the groups against orbital physics, so it decides.

**Senior-review checks (notebook 09, sections 1.7 and 2.5):**
| Check | Result | Meaning |
|---|---|---|
| Time-aware validation (train on first 80% of rows, test on the newest 20% = provisional designations from 2014 on) | Newest: PHA share 0.322% vs 0.197%, median H 17.8 vs 16.7. Recall **0.988**, precision **0.26**, PR-AUC **0.431** | Distribution shift: recall holds, ~15% more false alarms on new discoveries → retrain regularly |
| Bootstrap 95% range (1,000 resamples of the test set) | Recall **0.969–0.995**, precision **0.279–0.328** | Quote ranges, not single numbers (only 413 test PHAs) |
| Error analysis | 7 missed: borderline H 21.8–22.4, a comet-like orbit (a 17.8 AU, e 0.95), a 58° tilt. 933 false alarms: 97% H ≤ 22, all but 2 are Apollo/Amor/Aten, median moid 0.125 AU, 36% within 0.1 AU | Errors are near-misses at the sharp PHA line, not random |
| Capacity-based cut-off | Top 200 → 113 PHAs · 500 → 195 · 1,000 → 363 (88%) · 1,339 (0.5 cut-off) → 406 · 2,000 → 410 | The cut-off is a follow-up resource decision |
| Case 2 prediction ranges (quantile Gradient Boosting, 10%–90%) | **78.6%** of true diameters inside the 80% range; typical width ×1.82; under 1 km only 57% | Honest uncertainty overall; too narrow for small asteroids |

---

## 12. Step 8: Model Saving & Experiment Tracking (optional – done)

### What the brief requires
1. Save the best Case 1 and Case 2 models in a standard format (.pkl / joblib).
2. MLflow (optional): track every Case 1 and Case 2 model – parameters, metrics, model artifact.
3. Case 3: a comparison table of the settings tried, with silhouette.

### What was done (`11_model_saving_tracking.ipynb`)
| Part | Result |
|---|---|
| **Saved models** | `models/case1_pha_random_forest.joblib` (7 MB) and `models/case2_diameter_random_forest.joblib` (37 MB). Each is a `Pipeline` of the **already-fitted** scaler + Random Forest, so raw values go in |
| **Reload test** | Reloaded files reproduce Step 6 exactly from raw values: Case 1 406 caught / 7 missed / 933 false alarms; Case 2 R² 0.847 |
| **MLflow, Case 1** | 7 runs (experiment `case1_pha_classification`): parameters, accuracy / precision / recall / F1 **+ F2, ROC-AUC, PR-AUC, PHAs missed, false alarms**, model artifact |
| **MLflow, Case 2** | 9 runs (`case2_diameter_regression`, main + albedo sets): R² / RMSE / MAE (log) + median % error, model artifact |
| **Case 3 table** | 9 K-Means (k = 2–10) + 8 DBSCAN settings: clusters, noise %, silhouette, ARI. Also logged to MLflow (`case3_clustering`, 17 runs) and saved as `docs/case3_model_comparison.csv`. Best silhouette K-Means k = 3 (0.357); chosen DBSCAN eps 0.4 / min_samples 20: silhouette 0.267, ARI 0.706, noise 4.95% |
| **Winners tagged** | `chosen = yes` on the Random Forests, K-Means k = 3 and DBSCAN eps 0.4 / 20 |

- **Case 3 lesson:** two DBSCAN settings beat K-Means on silhouette (eps 0.5/10: 0.398; eps 0.2/20: 0.383), but one merges real families (ARI 0.42) and the other puts 11.7% in noise; eps 0.4/10 has the top ARI (0.759) but 11 clusters with tiny ones. The chosen eps 0.4/20 is a trade-off across scores, not the top of one column.
- **Tracking store:** `mlflow.db` (SQLite) + `mlruns/` (~110 MB) – kept out of git; re-running notebook 11 (~7 min) recreates them.
  View with `.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050` → http://localhost:5050.
- **Safe model files:** MLflow 3 stores scikit-learn models in the skops format; only the four scikit-learn building blocks our models use are listed as trusted.
- **Models in git:** both joblib files are under GitHub's 100 MB limit, so an app can load them right after cloning.

---

## 13. Step 9: Explainable AI (SHAP)

### What the brief requires
1. For Case 1 and Case 2, use SHAP to explain the best model: summary plots, feature-importance plots and/or individual-prediction (waterfall/force) plots.
2. Discuss which features SHAP finds most influential, and whether that agrees with Step 5.

### How Step 9 connects to Steps 1–7
| Earlier step | Used in Step 9 |
|---|---|
| Step 3: size formula, slope −0.2 per magnitude of `H` | Physics check of the SHAP effect of `H` |
| Step 5: RF importance and ablation | Compared with SHAP rankings |
| Step 6: chosen Random Forests (same settings and split; unscaled, which gives identical results: 406 caught, 7 missed, 933 false alarms) | The models explained |
| Step 7: error analysis | SHAP waterfalls for a caught PHA, a missed PHA, a false alarm and the worst size error |

### Method (`10_explainable_ai.ipynb`, class Colab pattern: TreeExplainer → bar, beeswarm, waterfall, force)
- `shap.TreeExplainer` (exact for tree models), SHAP 0.54.1. Additivity check: baseline + SHAP = prediction (max difference ~10⁻¹⁴).
- Case 1: 1,000 random test asteroids (only 5 PHAs, so a 200-row sample as in the class demo would hold almost none) **plus all 413 test PHAs**. The values are on the probability scale; the baseline is **0.50** because of `class_weight='balanced'`.
- Case 2: 1,000 random test asteroids; the values are on the log10(diameter) scale; the baseline is 0.628 (= 4.25 km). R² 0.847, as in Step 7.

### Results
| Case | SHAP share of push (mean \|SHAP\|) | Step 5 RF importance | Agree? |
|---|---|---|---|
| 1: PHA | `e` 56% · `log_a` 28% · `H` 15% · `i` 1% | `e` 46% · `H` 26% · `log_a` 23% · `i` 2.5% | Top and bottom agree. Importance called `H`/`log_a` a near-tie; SHAP puts `log_a` clearly ahead |
| 2: Diameter | `H` 60% · `log_a` 32% · `i` 5% · `e` 3% | `H` ~80% · rest small | Same order; `log_a` matters more than importance suggested |

- **`H` is a "second question" in Case 1:** its mean |SHAP| is 0.07 for round orbits (e < 0.3) vs 0.17 for stretched ones. Size matters only once the orbit can reach Earth.
- **Beeswarm directions:** high `e` and small `log_a` push towards PHA. For ~98% of random asteroids both push towards safe; for PHAs, `e` pushes up for 88% and `H` for 79%.
- **Individual cases:**
  - **Caught PHA (2017 RV):** `e` +0.23, `log_a` +0.19, `H` +0.09 → 0.997.
  - **Missed PHA 202683 (2006 US216):** 0.499, missed by 0.001. Its orbit is inside Earth's (a 0.64 AU; only 9% of training PHAs have a < 1 AU), so `log_a` pushes −0.19. It would be caught with the Step 6 section 9.4 cut-off (0.479).
  - **False alarm (2004 QZ1):** `e` = 0.71 alone gives +0.42; only `moid` could clear it.
- **Case 2 physics check:** the SHAP slope of `H` is **−0.16** vs the formula's −0.20 (an OLS fit with albedo gives −0.196). The law is learned but flattened, because only 0.4% of training asteroids are under 1 km. This explains Step 7's +30% over-estimate for small asteroids.
- **Case 2 orbit effect:** a larger `log_a` means a bigger predicted size for the same `H` (corr +0.85). The outer belt is darker, so the orbit stands in for the missing albedo.
- **Worst Case 2 error:** 417634 (2006 XG1), real 0.42 km, predicted 1.4 km. Its albedo is ordinary (0.154); the cause is the flattened `H` effect for a small asteroid, not albedo.

**Presentation line:** *"SHAP shows both models learned real physics, agrees with Step 5 on the most and least important features, and explains each mistake by information the model was not given or rarely saw."*

---

## 14. Step 10: Streamlit App & Deployment

### What the brief requires
1. An app where a user types an asteroid's orbit and physical values and sees: **PHA classification**, **predicted diameter**, **cluster**.
2. A **SHAP explanation** next to the Case 1 and Case 2 predictions.
3. A way to **see** which cluster the input falls into.
4. **Deploy** to Streamlit Cloud with a shareable link.
5. **Decide** the inputs, outputs and visuals ourselves.

### Design decisions (and why)
| Decision | Why |
|---|---|
| **Inputs: a, e, i, H only** (+ optional albedo) | The model inputs from Steps 5–6 – values known for every asteroid. No `moid`/`q` (leakage, Step 1) |
| **Presets: Apophis, Bennu, Didymos, Itokawa, Eros, Ceres, Vesta, Hektor** | One click to try; the real answers are shown next to the prediction, with a note that they were in the training data |
| **Probability shown with its meaning** | The balanced model's 0.9 is *not* 90%: in the 0.95–1 band only 37.8% of test asteroids were real PHAs (Step 7 precision) |
| **Size shown as a range** | 80% of real sizes fall in the shown range; it is widest under 1 km (0.51×–1.91×), the size that matters most |
| **Physics formula next to the model** | Shows dark vs bright surface → about 2× size uncertainty → why R² stops at 0.847 without albedo |
| **DBSCAN as the main family answer, K-Means as second** | K-Means puts near-Earth asteroids in a main-belt group (e.g. Apophis); DBSCAN calls them "unusual", which is more honest |
| **Cluster chart: the input as a ★ among 20,000 real asteroids** | Same a–e / a–i views as Step 6, plus the 5 most similar real asteroids |
| **Warnings** | Outside the training min–max; H > 22 (too small to be a PHA by definition); H < 6 (giants are under-estimated) |

### How the app places a new asteroid in a DBSCAN cluster
DBSCAN has no `predict()`. The app uses DBSCAN's own rule: the input joins the cluster of the nearest **core point** if it is within
`eps` = 0.4 (scaled units), otherwise it is noise. On the 20,000-asteroid sample this matched DBSCAN's labels for **99.96%** (9 of 20,000 differ).

### Tested before claiming (notebook 12 and the app)
| Check | Result |
|---|---|
| K-Means and DBSCAN refits | same cluster sizes as notebook 08 |
| Size-range coverage | 80.0% of test asteroids inside their range |
| Percentile input warning (first idea) | **rejected**: a 1st percentile of 1.55 AU would flag almost every near-Earth orbit; only min–max is used |
| 8 presets + 3 edge cases (`AppTest`) | no errors; the 4 PHAs are flagged, the 4 non-PHAs are not; Didymos 0.78 km predicted vs 0.78 real, Bennu 0.43 vs 0.49 |
| Weakness found | **Ceres 470 km predicted vs 939 km real**: only 14 training rows have H < 6 and a Random Forest cannot predict beyond what it has seen → warning added |
| Fresh install of `app/requirements.txt` | the app runs in a clean Python 3.12 environment (as on Streamlit Cloud) |

### Deployment
`docs/deployment.md`: push to GitHub → share.streamlit.io → main file `app/streamlit_app.py`, Python 3.12.
The app has its own lean `app/requirements.txt` (8 pinned packages).
**Live app:** https://planetary-defence-analytics-nlappqgljcrzdyfn4l8wgas.streamlit.app/ – checked after deploying: same results as locally (score 0.985, 0.29 km for the default asteroid), SHAP plots render.

---

## 15. Key concepts to remember

| Term | Plain meaning |
|---|---|
| **Univariate / bivariate** | Looking at one column alone / two columns together (feature vs target) |
| **Multicollinearity** | Two features that say the same thing (e.g. `a` and `ad`), so keep one |
| **Skewness** | How lopsided a distribution is: 0 = symmetric, > 1 = long right tail. A log transform reduces it. |
| **Log transform** | Replace a value by its power of 10 (100 → 2). It pulls in huge values and reduces skew. |
| **StandardScaler** | Rescales each column to mean 0, std 1, so no feature dominates just because of its units |
| **Fit on train only** | Scalers and models learn only from training rows; otherwise test information leaks in |
| **Cyclic encoding (sin/cos)** | Turns an angle into a point on a circle so 359° and 1° become neighbours |
| **One-hot encoding** | One 0/1 column per category, for categories with no order |
| **ROC-AUC** | How well a score ranks positives above negatives: 0.5 = coin toss, 1.0 = perfect |
| **VIF** | Variance Inflation Factor: 1 / (1 − R²) when a feature is predicted from the others. Above 10 = it repeats others. |
| **Feature importance** | How much each column helps a Random Forest's decisions (sums to 1) |
| **Mutual information** | How much knowing a column reduces uncertainty about the target; catches curved links too |
| **Imputation** | Filling a missing value with a sensible guess (mean, median or mode). OK for a few missing features, **never** for the target. |
| **Data leakage** | Giving the model the answer hidden in the question (e.g. `moid` for PHA). The model scores high but learns nothing. |
| **Class imbalance** | One answer is very rare (0.22% PHA). A model saying "never hazardous" is 99.8% accurate and useless. |
| **SMOTE** | Creates realistic synthetic examples of the rare class so the model sees enough of them |
| **class_weight='balanced'** | Tells the model that missing a rare case is a bigger mistake |
| **Recall** | Of all the real PHAs, how many did we catch? (a smoke alarm that never misses a fire) |
| **Cyclic features** | Angles where 359° and 1° are neighbours, so we convert them with sin/cos |
| **Scaling** | Putting all features on the same range so big numbers don't dominate (needed for K-Means and DBSCAN) |
| **Silhouette score** | How well each point fits its own cluster compared with the next one (−1 bad, +1 great) |
| **Elbow method** | Plot error vs k and pick the "elbow" where more clusters stop helping much |
| **Precision** | Of everything flagged as PHA, how many really are? (low = many false alarms) |
| **F1 score** | One number balancing recall and precision |
| **Confusion matrix** | 2×2 count table: caught, missed, false alarms, correct "safe" |
| **Cut-off (threshold)** | Probability above which the model says "PHA" (default 0.5); higher = fewer alarms, more misses |
| **R²** | Share of the differences in the target a regression model explains (1 = perfect) |
| **MAE / RMSE** | Average size of the error; RMSE punishes big misses more |
| **Baseline** | The simplest sensible prediction (here the textbook size formula) a model must beat |
| **DBSCAN** | Clustering by dense crowds; points in empty space become noise (−1) |
| **ARI (Adjusted Rand Index)** | How well clusters match known labels: 0 = random, 1 = identical |
| **F2 score** | Like F1 but counts recall twice as much as precision, for when a miss is worse than a false alarm |
| **PR-AUC (average precision)** | Area under the precision-recall curve; the honest ranking score for rare events |
| **False-positive rate** | False alarms ÷ all truly safe items; looks tiny when the safe class is huge |
| **Overfitting** | Scoring much better on training rows than on new rows: memorising instead of learning |
| **Cross-validation (k-fold)** | Train/test k times on different parts of the training data to check the score is stable |
| **Davies-Bouldin index** | Cluster overlap relative to cluster size (lower = better separated) |
| **Calinski-Harabasz index** | Spread between clusters ÷ spread within them (higher = better) |
| **Regression to the middle** | Predictions for extreme cases get pulled toward typical values |

### Model saving & tracking terms (Step 8)
| Term | Plain meaning |
|---|---|
| **joblib** | scikit-learn's standard way to save a trained model to a file (a faster `.pkl`) |
| **Pipeline** | Scaler + model packed together, so raw values go in and nobody can forget to scale |
| **MLflow experiment / run** | A folder of related runs (one per case) / one trained model with its settings, scores and file |
| **Artifact** | A file saved with a run, such as the model itself |
| **skops** | A safe saving format that refuses unknown building blocks, unlike a plain pickle |

### Explainable AI terms (Step 9)
| Term | Plain meaning |
|---|---|
| **SHAP value** | How much one feature pushed one prediction above (+) or below (−) the baseline; a fair split of credit from game theory |
| **Baseline E[f(x)]** | The model's average prediction, where every explanation starts (Case 1: 0.50 because of balancing) |
| **Additivity** | Baseline + all SHAP values = the prediction, exactly |
| **TreeExplainer** | The exact, fast SHAP method for tree models |
| **Bar plot** | Mean \|SHAP\| per feature: global importance |
| **Beeswarm** | Every row as a dot: push direction (x) and feature value (colour) |
| **Waterfall / force plot** | One prediction built step by step from the baseline |
| **Dependence (scatter) plot** | How a feature's push changes with its value; reveals interactions |

### Senior-review terms
| Term | Plain meaning |
|---|---|
| **Prediction moment** | What is really known when the prediction is made; `moid` is calculated from the full orbit, so the PHA label is a calculation |
| **Ablation** | Remove or add a group of features, retrain the same model and compare: an A/B test for features. Evidence, where importance is only a hint |
| **Gradient Boosting** | Trees built one after another, each fixing the previous ones' mistakes (`HistGradientBoosting` = fast, binned version) |
| **Out-of-fold prediction** | A score for each training row from a model that did not see that row; used to choose a cut-off without touching the test set |
| **Operating point** | The cut-off you will actually use (here: catch ~98% of PHAs); compare models there, not only by summary scores |
| **Time-aware validation** | Train on older data, test on newer data, as in real use |
| **Distribution shift** | New data differs from training data (newer asteroids are fainter, more often PHAs) |
| **Bootstrap confidence interval** | Resample the test set 1,000 times; the middle 95% of the scores is the honest range |
| **Error analysis** | Looking at the actual missed and false cases, not just counting them |
| **Capacity-based cut-off** | Choosing how many asteroids to flag from how many can be followed up |
| **Prediction range (quantile model)** | A low and a high estimate (10th–90th percentile) instead of one number; honest if ~80% of true values fall inside |

---

## 16. Deliverables checklist

- [x] Dataset understanding notebook (01)
- [x] Cleaned dataset (`data/pha_clean.csv`, 958,519 rows × 19 columns)
- [x] Case 1: 3+ classification models, imbalance handling, comparison (06)
- [x] Case 2: 3+ regression models, comparison (07)
- [x] Case 3: K-Means with justified k + DBSCAN, silhouette and ARI comparison, interpretation (08)
- [x] Model evaluation: metrics and why, trust checks, senior-review checks (09)
- [x] Explainable AI: SHAP for Case 1 and Case 2, comparison with Step 5 (10)
- [x] Saved best models (joblib) + MLflow tracking + Case 3 settings table (11)
- [x] Streamlit app with SHAP explanations and cluster view (12, `app/`)
- [x] Streamlit Cloud deployment: https://planetary-defence-analytics-nlappqgljcrzdyfn4l8wgas.streamlit.app/
- [ ] README with top insights
- [x] GitHub repo: https://github.com/Nareshselvaraj1302/planetary-defence-analytics
- [ ] Presentation / demo
- [ ] _(other deliverables from the brief – to be added)_

---

## 17. Evaluation criteria (from the brief)

- _(not shared yet – to be added)_

---

## 18. Open questions for the course guide

1. `H` is half of the PHA definition (`H` ≤ 22). The brief lists it as a predictor. Should it be **kept or excluded** for Case 1?
2. The `sigma_*`, `rms` and `diameter_sigma` uncertainty columns aren't mentioned in the brief. Is it fine to drop them?
3. ~20k rows have no `pha` label (and no `moid`). Should they be dropped for Case 1, or is there another use for them?
4. Is MySQL / a Streamlit dashboard required for this project, or are notebooks enough?
5. `albedo` is largely calculated from `diameter` (formula correlation 0.98). Is it OK to make the honest model (without albedo) the main Case 2 result and report the with-albedo model as a comparison?
