<div align="center">

# 🏦 Bank Customer Churn Prediction System

**End-to-End Machine Learning, Explainable AI & Deployment Pipeline**  
*Benha University — Faculty of Computers & Artificial Intelligence | 4th Year, Scientific Computing Dept.*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipelines-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP%20Explainer-6E40C9?style=for-the-badge)](#bonus-extensions)

[Overview](#-project-overview) • [Results](#-model-benchmarks) • [Experiments](#-controlled-experiments-e01e09) • [Bonus](#-bonus-extensions) • [Quick Start](#-quick-start) • [Docs](DOCUMENTATION.md)

</div>

---

## 📌 Project Overview

Retaining existing banking customers is significantly more cost-effective than acquiring new ones. This project delivers a complete, **leakage-free** machine learning system built on the **Kaggle Bank Customer Churn Modelling** dataset (`10,000` customers, `14` columns, `0` missing values, `0` duplicates).

The pipeline solves **three core ML tasks** alongside **three bonus engineering extensions**:

| Task | Target | Approach | Key Highlight |
| :--- | :--- | :--- | :--- |
| **Classification** | `Exited` (`20.4%` churn) | Logistic Regression, Decision Tree, **AdaBoost** | **86.0%** Accuracy \| **0.8481** ROC-AUC |
| **Regression** | `Balance` (`$0–$250,898`) | Linear Regression, **Tuned Decision Tree**, AdaBoost | **R² 0.3245** with tuned AdaBoost |
| **Clustering** | Customer Segments | **K-Means++ (`k=3`)**, Hierarchical (Ward/Avg/Complete) | Profile-only inputs (**zero target leakage**) |

---

## 🛡️ Data Integrity & Leakage Prevention

* **Dropped Identifiers:** `RowNumber`, `CustomerId`, and `Surname` are removed prior to modeling.
* **Stratified Split:** `80%` Train (`8,000` rows) / `20%` Test (`2,000` rows) with `random_state=42`, stratified on `Exited` to preserve the exact `20.4%` churn ratio, plus **5-fold CV** on training data.
* **Leakage-Free Pipelines:** `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` are encapsulated inside `scikit-learn` `Pipeline` / `ColumnTransformer` objects and fitted **exclusively on the training split**.
* **Clean Clustering:** Both `Balance` and `Exited` are strictly excluded from clustering inputs.
* **Engineered Features:** `products_per_year = NumOfProducts / (Tenure + 1)` and `is_senior = (Age >= 60)` — no features derived from targets.

---

## 🏆 Model Benchmarks

All metrics below are measured on the held-out **2,000-row stratified test set**.

### 1. Churn Classification (`Exited`)

| Model | Accuracy | Precision | Recall | F1-Score | Specificity | ROC-AUC | 5-Fold CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (`balanced`) | 0.7250 | 0.4022 | **0.7224** | 0.5167 | 0.7257 | 0.7906 | 0.5031 |
| Decision Tree (Tuned: `depth=10, leaf=5`) | 0.8345 | 0.6242 | 0.4693 | 0.5358 | 0.9278 | 0.7946 | 0.5466 |
| **🥇 AdaBoost Classifier (50 estimators)** | **0.8600** | **0.7635** | 0.4521 | **0.5679** | **0.9642** | **0.8481** | **0.5562** |

### 2. Balance Regression (`Balance`)

| Model | MAE | RMSE | R² | 5-Fold CV R² |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression | 46,759.23 | 54,384.53 | 0.2495 | 0.2484 |
| **🥇 AdaBoost Regressor (25 estimators, lr=0.05)** | 42,459.69 | **51,595.93** | **0.3245** | **0.3174** |
| Decision Tree (Tuned: `depth=5, leaf=5`) | **41,291.34** | 51,640.31 | 0.3233 | 0.3076 |

> **Why is Balance R² = 0.32?** **36.2%** of customers (3,617 of 10,000) in the dataset hold an exact `$0.00` balance, and account balance is weakly determined by demographic attributes alone. Hyperparameter tuning still made the biggest difference: preventing severe overfitting from `R² = -0.3448` (unpruned tree) up to `+0.3233`.

### 3. Customer Segmentation (`Clustering`)

* **Winner:** **K-Means++ (`k = 3`)** — Silhouette `0.1330` (Train) / `0.1316` (Test).
* Lower inertia than Random Initialization (`52,555.28` vs `53,402.32`) and higher silhouette than Hierarchical clustering (`0.1312` vs `0.1277` Ward).
* Reveals distinct behavioral risk patterns (e.g., `27.0%` observed churn in Cluster 1 vs `13.0%` in Cluster 0 (all customers assigned)).

---

## 🧪 Controlled Experiments (E01–E09)

| ID | Experiment | Measured Outcome | Decision |
| :---: | :--- | :--- | :--- |
| **E01** | Missing Values (10% MCAR) | Drop (`0.2419`) vs Median/Mean (`0.2425` R², same complete test rows) | **Keep Imputation** |
| **E02** | Outlier Clipping (IQR) | Keep (`0.2495`) vs Clip (`0.2496` R²) | **Keep Valid Extremes** |
| **E03** | Feature Scaling (Linear Reg) | None / Standard / MinMax (`0.2495` R²) | **Scale for Logistic & K-Means** |
| **E04** | Feature Engineering | Original (`0.2494`) vs Engineered (`0.2495` R²) | **Honest minimal Balance gain** |
| **E05** | PCA Dimensionality Reduction | Without PCA (`0.2495`) vs With PCA (`0.1385` R²) | **Drop PCA** |
| **E06** | Tree Hyperparameter Tuning | Default Tree (`-0.3448`) vs Tuned (`0.3233` R²) | **Use Tuned Tree** |
| **E07** | Single Tree vs AdaBoost | Reg: depth-5 Tree (`0.3254`) ≈ tuned AdaBoost (`0.3245`)<br>Clf: AdaBoost (`0.5679`) > Tree (`0.5327`) | **Best-per-Task Selection** |
| **E08** | Cluster Initialization | Random (`53,402.32`) vs K-Means++ (`52,555.28`) | **Use K-Means++** |
| **E09** | Clustering Algorithms | K-Means++ (`0.1312`) > Ward (`0.1277`) > Avg (`0.1094`) | **Use K-Means++** |

---

## ✨ Bonus Extensions

### 1. Dynamic Decision Threshold (`0.45` vs `0.50`)
Thresholds (`0.10–0.90`) were swept on **5-fold out-of-fold validation probabilities from the training split**. **`0.45`** maximized validation F1 (`0.5885`, recall `63.3%`). Final untouched-test reporting at `0.45` gives:
* **F1-Score:** `0.5679` at `0.50` → **`0.5959`** at `0.45`
* **Recall (Churners Caught):** `45.2%` → **`64.1%`**
* The app slider updates validation precision/recall/F1 and the confusion matrix.

### 2. Explainable AI with SHAP
Using `shap.TreeExplainer` on the tuned Decision Tree classifier (200-row test sample), the **top 5 churn drivers** by mean `|SHAP value|` are:
1. `Age` (`0.1077`)
2. `NumOfProducts` (`0.0821`)
3. `IsActiveMember` (`0.0548`)
4. `Balance` (`0.0330`)
5. `Geography_Germany` (`0.0299`)

<p align="center">
  <img src="reports/threshold_f1.png" alt="Threshold Tuning Curve" width="48%" />
  <img src="reports/shap_top_features.png" alt="SHAP Top Features" width="48%" />
</p>

### 3. Production REST API (`FastAPI`)
* `GET /` → Health check (`{"status": "ok"}`)
* `POST /predict` → Accepts customer JSON + optional `threshold`, `reg_model`, `clf_model` query parameters; validates input bounds (`400` on invalid values) and returns predicted balance, churn label, churn probability, and cluster.

---

## 📂 Repository Structure

```text
├── app/
│   └── app.py                     # Interactive Streamlit dashboard (Plotly + presets + batch + bonus)
├── data/
│   ├── Churn_Modelling.csv        # Raw dataset (10,000 rows, 14 columns)
│   ├── sample_input.csv           # Valid sample batch input
│   └── sample_input_bad.csv       # Invalid sample to demonstrate input validation
├── models/                        # Pre-trained .joblib pipelines (7 saved models)
├── notebooks/
│   ├── 00_complete_notebook.ipynb # Full end-to-end presentation notebook
│   ├── phase1_bank_churn.ipynb    # Phase 1 exploration
│   ├── 01_preprocessing.ipynb     # Cleaning, splitting & pipelines
│   ├── 02_eda.ipynb               # Exploratory data analysis
│   ├── 03_models.ipynb            # Regression & classification training
│   ├── 04_clustering.ipynb        # Customer segmentation
│   ├── 05_experiments.ipynb       # Controlled experiments (E01–E09)
│   ├── 06_bonus.ipynb             # Validation threshold, SHAP & FastAPI tests
│   └── 07_requirements_completion.ipynb # AdaBoost study, feature selection, efficiency & profiles
├── reports/                       # Metrics CSV/JSON, summaries & SHAP/Threshold figures
├── src/
│   ├── common.py                  # Shared data loading, features & preprocessing pipeline
│   ├── train.py                   # Trains, tunes, evaluates & exports all models
│   ├── predict.py                 # Input validation & inference helpers
│   ├── complete_requirements.py   # Completion analyses, figures & reports
│   └── build_report.py            # Builds the final PDF technical report
│   └── api.py                     # FastAPI REST service
├── DOCUMENTATION.md               # Official project documentation & team table
├── run_demo.ps1 / run_demo.bat    # One-click Windows launchers (Streamlit + FastAPI)
└── requirements.txt               # Project dependencies
```

---

## 🚀 Quick Start

### Option A: One-Click Demo (Windows)
Run both **Streamlit** (`http://localhost:8501`) and **FastAPI Docs** (`http://127.0.0.1:8000/docs`) together:
```powershell
.\run_demo.ps1
# or double-click run_demo.bat
```

### Option B: Manual Setup
```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt

# 2. (Optional) Retrain and regenerate models (pre-trained .joblib models are included)
python src/train.py

# 3. Launch Streamlit Web App
python -m streamlit run app/app.py

# 4. Launch FastAPI REST Server (in another terminal)
cd src
python -m uvicorn api:app --reload
```

---

## 📚 Documentation & Team

* **Official Documentation & Evaluation Table:** [DOCUMENTATION.md](DOCUMENTATION.md)
* **Simple Documentation (PDF):** [reports/Bank_Customer_Churn_Documentation.pdf](reports/Bank_Customer_Churn_Documentation.pdf)
* **Technical Report (PDF):** [reports/Bank_Customer_Churn_Technical_Report.pdf](reports/Bank_Customer_Churn_Technical_Report.pdf)
* **Detailed Results & Bonus Reports:** [reports/results_summary.md](reports/results_summary.md) | [reports/bonus_summary.md](reports/bonus_summary.md)

> **Team Roster:** Team member names, sections, student codes, and roles are included in [DOCUMENTATION.md](DOCUMENTATION.md).


## Final Submission Files

- Simple documentation (PDF): `reports/Bank_Customer_Churn_Documentation.pdf`
- Technical report (PDF): `reports/Bank_Customer_Churn_Technical_Report.pdf`
- Demonstration video: `reports/Bank_Customer_Churn_Demo.mp4`
- Application screenshots: `reports/screenshots/`
- Requirements-completion evidence: `notebooks/07_requirements_completion.ipynb` and `reports/requirements_completion.md`
- Tests: `python -m unittest discover -s tests -v`

> Team names, sections, and student codes are included in `DOCUMENTATION.md` and the PDF report cover.
