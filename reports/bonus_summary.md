# Bonus Summary — Bank Customer Churn (3 challenges)

## Verification status

The bonus implementation was re-executed and verified on 2026-12-19 as part
of the final requirements-completion pass. The dynamic threshold is now
selected on validation data, SHAP figures are regenerated from the saved
Decision Tree, and the FastAPI endpoints are covered by the automated tests
in `tests/test_project.py` as well as the bonus notebook.

## 1. Dynamic decision threshold

- **Purpose:** churn is imbalanced (20.4% left), so the default 0.5 cut-off is
  not necessarily the best trade-off between catching leavers (recall) and
  being right when we flag someone (precision).
- **Implementation:** `notebooks/06_bonus.ipynb` and
  `src/complete_requirements.py` generate 5-fold out-of-fold AdaBoost
  probabilities on the 8,000-row training split and sweep thresholds
  0.10-0.90 in steps of 0.05, recording precision, recall, F1, accuracy, and
  confusion-matrix counts (`reports/threshold_validation.csv`). The Streamlit
  bonus slider displays those validation metrics and the confusion matrix for
  the selected threshold; prediction pages default to the chosen threshold.
- **Evaluation (measured):** validation chose **0.45 — precision 0.5498,
  recall 0.6331, F1 0.5885, accuracy 0.8196, confusion
  [[TN=5525, FP=845], [FN=598, TP=1032]]**. Final untouched-test reporting at
  0.45 gives precision 0.5565, recall 0.6413, F1 0.5959, accuracy 0.8230,
  versus precision 0.7635, recall 0.4521, F1 0.5679, accuracy 0.8600 at 0.50.
- **Limitations:** AdaBoost probabilities are compressed, so very low
  thresholds flag almost everyone. The threshold optimises F1; a bank with a
  different cost for false alarms versus missed churners should choose a
  different operating point from the validation table.

## 2. Explainable AI with SHAP

- **Purpose:** show *why* the model thinks a customer will leave, so the bank
  can act on the reason instead of only seeing a probability.
- **Implementation:** `notebooks/06_bonus.ipynb` uses `shap.TreeExplainer` on the
  **tuned Decision Tree classifier** (`models/classification_model.joblib`),
  **not** on AdaBoost — TreeExplainer works cleanly on a single tree.
  The tree is explained on its preprocessed inputs (the pipeline's
  preprocessor is applied first, 200 test rows), and the results are
  `reports/shap_top_features.png` (top 10 features by mean |SHAP value|) and
  `reports/shap_customer.png` (one customer's SHAP values).
- **Evaluation (measured, 200 test rows):** top 5 features by mean |SHAP value| —
  **Age 0.1077, NumOfProducts 0.0821, IsActiveMember 0.0548, Balance 0.0330,
  Geography_Germany 0.0299**. Age matters most, then how many products the
  customer has, then whether they are an active member.
- **Limitations:** the explanation is for the Decision Tree, not for the best
  model (AdaBoost), so it explains a weaker model; SHAP values describe the
  model's reasoning, not real causes; the single-customer chart is a **bar
  plot, not a waterfall plot** — the waterfall's expected-value handling varies
  by shap version, so the simpler bar plot was used deliberately. SHAP on a
  200-row sample is a sample view, not the whole test set.

## 3. REST API with FastAPI

- **Purpose:** let any other program (not only the Streamlit app) ask the model
  for a prediction over HTTP.
- **Implementation:** `src/api.py` (FastAPI). `GET /` returns `{"status": "ok"}`.
  `POST /predict` takes one customer as JSON with the same 10 fields as the
  Streamlit manual entry (CreditScore, Geography, Gender, Age, Tenure, Balance,
  NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary), reuses
  `predict()` from `src/predict.py`, and returns predicted_balance,
  churn_label, churn_probability and cluster. Invalid input (e.g. an unknown
  Geography such as "Italy") returns HTTP 400 with the validation errors.
  Run from `src/`: `uvicorn api:app --reload`, then http://127.0.0.1:8000/docs.
  `notebooks/06_bonus.ipynb` tests it with FastAPI's TestClient
  (`GET /`, `POST /predict` with one valid customer, `POST /predict` with
  one bad customer).
- **Evaluation (measured, TestClient and live uvicorn — identical results):**
  `GET /` → **200** `{"status": "ok"}`; valid `POST /predict` → **200**
  `{"predicted_balance": 91800.89, "churn_label": "Will stay",
  "churn_probability": 0.24, "cluster": 0}`; bad Geography "Italy" →
  **400** with detail `Unknown Geography values: ['Italy'] (use France,
  Germany or Spain).` The Streamlit app smoke test returned **HTTP 200**.
- **Limitations:** the API is local only (no hosting, no authentication), it
  loads the same saved models as the app, and it inherits the models'
  limitations (weak Balance regression, R² 0.32).
