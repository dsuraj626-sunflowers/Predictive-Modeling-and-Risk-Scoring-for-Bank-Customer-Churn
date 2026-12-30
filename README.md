# Predictive Modeling and Risk Scoring for Bank Customer Churn
Unified Mentor project 30753 | Suraj Deshmukh

A reproducible educational churn prediction system using the assigned European Bank dataset. Four classifiers, validation-selected thresholds, held-out test evaluation, permutation importance, SHAP, partial dependence, and a Streamlit scenario simulator.

## Run locally (Windows PowerShell)
1. Extract the ZIP. Open the project folder in VS Code or a terminal.
2. Use Python 3.11 or 3.12. Run `python -m venv .venv` then `.venv\Scripts\Activate.ps1` (or use `.venv\Scripts\python.exe` directly if activation is blocked).
3. `python -m pip install -r requirements.txt`
4. `python -m streamlit run app.py`
5. Optional training: `python train.py --data path/to/European_Bank.csv` or `python train.py` to use the bundled identifier-stripped data. Training overwrites outputs.

## Deployment to Streamlit Community Cloud
Create a GitHub repository, upload app.py, features.py, requirements.txt and the entire outputs/ and figures/ directories (preserve folder paths). The app does not need the customer-level dataset or training script to run; do not publish source data without permission. Select that repository and branch in Streamlit Community Cloud (https://share.streamlit.io/), set main file path to app.py, and use Python 3.11 or 3.12. Deploy and check every tab, then copy the generated app URL into the Unified Mentor submission. No live deployment or portal submission was performed here.

## Results
- 10,000 records, churn 20.37%; no missing cells, duplicate rows, or duplicate CustomerId in source.
- Stratified 60/20/20 train/validation/test; random state 42. Selection by validation ROC-AUC; threshold maximizes validation F1 subject to precision >= 60% where feasible.
- Selected Gradient Boosting: test ROC-AUC 0.8669, accuracy 84.60%, precision 61.33%, recall 65.85%, F1 63.51%; threshold 0.29.
- Test confusion matrix: TN 1424, FP 169, FN 139, TP 268. Scores are not externally calibrated. Group diagnostics are included; no operational approval or causal claims.

## Files
- `train.py` and `features.py`: reproducible training and feature engineering.
- `app.py`: dashboard, risk calculator and what-if analysis.
- `data/bank_features.csv`: assigned dataset stripped of direct identifiers and constant Year. Restricted to project use; deletion of identifiers does not guarantee anonymity.
- `outputs/`: fitted model (load only trusted joblib files), metrics, group diagnostics, SHAP, partial dependence and held-out predictions.
- `figures/`: generated visualizations.
- `Research_Paper.pdf` and `Executive_Summary.pdf`: submission documents.

Source: https://projects.unifiedmentor.com/project_instructions?id=30753 and https://drive.google.com/file/d/1TpMEWG4De0sD_P7_VJ7HtjT_89jlJHpQ/view . The provided dataset contains Year=2025 only; it cannot establish prospective performance or trends. XGBoost and k-fold cross-validation are optional and were not performed. No claim of regulatory compliance. Check source rights before publication.
