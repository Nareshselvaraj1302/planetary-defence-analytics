# ☄️ Planetary Defence Analytics

**Working question:** _(to be filled in from the project brief)_

**Domain:** Space / Planetary Defence Analytics (Near-Earth Objects)

---

## 📁 Folder layout

| Path | What lives here |
|---|---|
| `docs/problem_statement.md` | Problem statement, requirements and deliverables checklist |
| `data/` | Raw dataset files (CSV / JSON) |
| `db.py` | MySQL connection helper – reads credentials from `.env` |
| `.env` | Your MySQL login (git-ignored, never shared) |
| `.env.example` | Template showing which values `.env` needs |
| `requirements.txt` | Python libraries for this project |
| `01_dataset_understanding.ipynb` | Step 1: shape, types, leakage, column decisions |
| `02_data_cleaning.ipynb` | Step 2: invalid values, missing values, outliers → `data/pha_clean.csv` |
| `03_eda.ipynb` | Step 3: univariate, bivariate, heatmap, skewness |
| `04_preprocessing.ipynb` | Step 4: log transform, scaling, encoding → one file per case |
| `05_feature_selection.ipynb` | Step 5: leakage checks (AUC, formula, VIF), RF importance + mutual information, ablation test of the angle columns |
| `06_case1_classification.ipynb` | Step 6 – Case 1: PHA yes/no – LR, Decision Tree, Random Forest, Gradient Boosting, class_weight vs SMOTE, equal-recall comparison, full-orbit comparison |
| `07_case2_regression.ipynb` | Step 6 – Case 2: diameter – LinReg, DT, RF, KNN, Gradient Boosting, with and without albedo, physics-informed idea (lost) |
| `08_case3_clustering.ipynb` | Step 6 – Case 3: orbit families – K-Means vs DBSCAN, DBSCAN noise as a hazard flag |
| `09_model_evaluation.ipynb` | Step 7: metric choice and why, PR-AUC vs ROC-AUC, errors by size, cluster metrics, cross-validation, time-aware validation, bootstrap ranges, error analysis, capacity cut-off, prediction ranges |
| `10_explainable_ai.ipynb` | Step 9: SHAP – bar, beeswarm, waterfall, force and dependence plots for Case 1 and Case 2; physics check; comparison with Step 5 |
| `11_model_saving_tracking.ipynb` | Step 8: save best models (joblib, `models/`), MLflow tracking of all Case 1/2 models, Case 3 settings table |
| `12_app_preparation.ipynb` | Step 10 (part 1): Case 3 models for the app, DBSCAN placing rule (tested), size ranges, probability bands, presets |
| `app/streamlit_app.py` | Step 10: the Streamlit app – hazard, size and family for one asteroid, with SHAP explanations |
| `models/` | Saved models: Case 1, Case 2, K-Means, DBSCAN |
| `docs/deployment.md` | How to put the app on Streamlit Cloud |

## 🚀 The app

**Live app:** https://planetary-defence-analytics-nlappqgljcrzdyfn4l8wgas.streamlit.app/  
**Code:** https://github.com/Nareshselvaraj1302/planetary-defence-analytics

Run it locally:

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

## ⚙️ Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In VS Code, pick the kernel **"Planetary Defence Analytics (.venv)"** (it includes scikit-learn and imbalanced-learn).

## 🔑 Top insights

_(added at the end of the project)_
