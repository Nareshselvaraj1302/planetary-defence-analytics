# Deploying the app to Streamlit Cloud

The app is ready. These steps need **your** GitHub and Streamlit accounts, so they are done by you (about 10 minutes).

## What gets deployed
| Item | Size | Why it is in the repo |
|---|---|---|
| `app/streamlit_app.py` | – | the app |
| `app/requirements.txt` | – | a **lean** package list (8 packages, versions pinned to the ones the models were saved with). Streamlit Cloud reads the requirements file next to the app first, so the heavy project list (MySQL, MLflow, Jupyter) is not installed |
| `app/data/*.csv` | ~1 MB | background asteroids, cluster names, error ranges, presets (made in notebook 12) |
| `models/*.joblib` | ~50 MB | the 4 saved models (each under GitHub's 100 MB file limit) |
| `.streamlit/config.toml` | – | colour theme |

Not uploaded (already in `.gitignore`): `.env` (your MySQL password), `data/*.csv` (the big raw files), `mlruns/` and `mlflow.db`.

## Step 1 – Put the project on GitHub
1. Go to https://github.com/new and create a repository, for example `planetary-defence-analytics`.
   Choose **Public** (simplest for Streamlit Cloud) and **do not** add a README (the project has one).
2. In a terminal, inside the project folder:

```bash
cd "/Users/nareshselvaraj/pandas course/Planetary_Defence_Analytics"
```

```bash
git add .
```

```bash
git commit -m "Planetary Defence Analytics: notebooks 01-12 and Streamlit app"
```

```bash
git remote add origin https://github.com/<your-username>/planetary-defence-analytics.git
```

```bash
git push -u origin main
```

(If git asks who you are the first time, run `git config --global user.name "Your Name"` and `git config --global user.email "you@example.com"` once.)

## Step 2 – Deploy on Streamlit Cloud
1. Go to https://share.streamlit.io and **sign in with GitHub**.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   - Repository: `<your-username>/planetary-defence-analytics`
   - Branch: `main`
   - Main file path: **`app/streamlit_app.py`**
   - App URL: choose a name, e.g. `planetary-defence`
4. Open **Advanced settings** → Python version **3.12** (the version the models were built with).
5. Click **Deploy**. The first start installs the packages (2–5 minutes).
6. Copy the link (`https://<name>.streamlit.app`) and paste it into the README under "Live app".

## If something goes wrong
| Symptom | Fix |
|---|---|
| `InconsistentVersionWarning` or the models fail to load | Python must be 3.12 and `app/requirements.txt` unchanged (scikit-learn 1.9.1, numpy 2.5.5) |
| `FileNotFoundError: models/...` | the `models/` folder was not pushed – check `git status` |
| App sleeps after a few days without visitors | normal on the free tier: open the link and click "wake up" |

## Checked before handing over
- Installed `app/requirements.txt` into a **fresh** Python 3.12 environment and ran the app there with no errors (as Streamlit Cloud will).
- All 8 presets and 3 edge cases ran without errors (Streamlit's `AppTest`).
