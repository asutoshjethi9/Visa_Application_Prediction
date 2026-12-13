# Visa Decision Predictor — Streamlit + Saved ML Models

An educational machine-learning project using historical US work-visa application records. It contains four custom NumPy-based classifiers and a Streamlit dashboard that loads persisted models from `saved_models/`.

## Project files

- `main.py`: original model comparison and evaluation workflow
- `train_models.py`: trains all four models and saves them to `saved_models/`
- `app.py`: Streamlit dashboard; loads saved models and does not retrain on every page refresh
- `data.py`: CSV loading, feature engineering and stratified split helpers
- `models.py`: custom Logistic Regression, Decision Tree, Random Forest and Gradient Boosting implementations
- `metrics.py`: classification metrics
- `structures.py`: supporting data structure
- `plots.py`: plots used by the research workflow
- `Visadataset.csv`: dataset

## Windows setup

Open PowerShell in the extracted project folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use:

```powershell
.venv\Scripts\activate.bat
```

## Step 1 — Train and save the models

Run once after installing dependencies:

```powershell
python train_models.py
```

This creates:

```text
saved_models/
    logistic_regression.joblib
    decision_tree.joblib
    random_forest.joblib
    gradient_boosting.joblib
    training_summary.json
```

The saved files contain the trained estimator, fitted feature builder, evaluation metrics and held-out test predictions. Keep the Python source files and `saved_models/` together because the models use custom Python classes from `models.py`.

## Step 2 — Start Streamlit

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`.

The dashboard loads the saved model selected in the sidebar. It does not train models each time the page is refreshed. If you change the dataset, feature engineering, or model code, rerun `python train_models.py` to rebuild the saved models.

## Important limitations

This is a learning demonstration, not an immigration decision tool. The dataset contains historical outcomes and may reflect historical policy, sampling, and societal biases. Do not use predictions to make real visa, hiring, legal, or other high-impact decisions. The output is not legal advice and does not estimate an individual's actual chance of approval.

Only load `.joblib` files that you created or trust. Joblib/pickle files can execute code when loaded.
