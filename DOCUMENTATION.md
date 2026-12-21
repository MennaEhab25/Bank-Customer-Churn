# Bank Customer Churn Prediction System

**Benha University — Faculty of Computers & Artificial Intelligence**  
**Fourth Year — Scientific Computing Department**  
**Course:** Data Science  

---

## Team Members

> *Leave the **Grade** column empty for the instructor.*

| Student Name | Section | Student Code | Grade |
| :--- | :--- | :--- | :--- |
| Mennatullah Ehab Ibrahim | 5 | 23100607 | |
| Hanaa Sameh Mohamed | 5 | 23100648 | |
| Yomna Khaled Mohamed | 5 | 23100661 | |
| Moaaz Sherif Shehata | 5 | 23100593 | |
| Mostafa Akram Mohamed | 4 | 23100581 | |
| Makram Mohamed Makram | 5 | 23100597 | |

---

<div style="page-break-after: always;"></div>

## 1. Project Idea & Objective

Banks lose significant revenue when existing customers close their accounts (customer churn). Retaining an existing customer is much cheaper than acquiring a new one, so identifying at-risk customers early enables targeted retention offers.

**Objectives:**
1. **Classification (Churn Prediction):** Predict whether a customer will leave the bank (`Exited = 1`) or stay (`Exited = 0`).
2. **Regression (Balance Prediction):** Estimate a customer's account `Balance` from their profile features.
3. **Clustering (Customer Segmentation):** Group customers into meaningful segments (excluding target labels) so retention strategies can be tailored per group.
4. **Deployment & Bonus Extensions:** Deliver an interactive **Streamlit** web application, a **FastAPI** REST API, **Dynamic Decision Threshold** tuning, and **SHAP Explainability** to explain *why* a customer is flagged as high risk.

---

## 2. Dataset & Methodology

* **Dataset:** Kaggle Bank Customer Churn Modelling Dataset (`data/Churn_Modelling.csv`).
* **Size:** 10,000 rows, 14 columns, **0 missing values**, **0 duplicates**.
* **Dropped ID Columns:** `RowNumber`, `CustomerId`, `Surname` (identifiers carry no predictive signal and would cause memorization).
* **Data Split:** **Stratified random split** (`80%` train = 8,000 rows, `20%` test = 2,000 rows, `random_state=42`) stratified on `Exited` to preserve the `20.4%` churn rate in both sets, plus **5-fold cross-validation** on training data. *(No date column exists, so a time-aware split is not applicable.)*
* **Preprocessing (`src/common.py`):**
  * Numeric features: `SimpleImputer(strategy="median")` + `StandardScaler()`
  * Categorical features (`Geography`, `Gender`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
  * Fitted **only on the training split** inside a `scikit-learn` `Pipeline` / `ColumnTransformer` to prevent data leakage.
* **Feature Engineering:** Added `products_per_year = NumOfProducts / (Tenure + 1)` and `is_senior = (Age >= 60)`. No features were derived from `Balance` or `Exited` to strictly prevent target leakage.

### Data dictionary, prediction time, and source

**Source and access:** Kaggle “Bank Customer Churn Modelling” dataset, supplied in this repository as `data/Churn_Modelling.csv` for coursework. The original repository did not state a redistribution licence, so the team should confirm the Kaggle dataset page terms before any public redistribution beyond course submission. No confidential bank records are used.

**Prediction time:** predictions are made for an existing customer at a retention-review point, before knowing whether they will exit. At that point the bank knows the customer's current profile and current `Balance`. Therefore `Balance` is an allowed input for churn classification and clustering profiles, but it is excluded from Balance regression inputs and from clustering inputs. `Exited` is never an input. The Balance regressor estimates the expected balance for a similar profile; it is not a forecast of a dated future balance because the dataset has no dates.

| Column | Meaning | Role |
| :--- | :--- | :--- |
| `RowNumber`, `CustomerId`, `Surname` | Record/customer identifiers | Dropped before modelling |
| `CreditScore` | Customer credit score | Input |
| `Geography` | France, Germany, or Spain | Categorical input |
| `Gender` | Female or Male | Categorical input |
| `Age` | Age in years | Input |
| `Tenure` | Years with the bank | Input |
| `Balance` | Current account balance | Regression target; classification input; clustering profile only |
| `NumOfProducts` | Number of bank products used | Input |
| `HasCrCard` | Has a credit card (1/0) | Input |
| `IsActiveMember` | Active member (1/0) | Input |
| `EstimatedSalary` | Estimated annual salary | Input |
| `Exited` | Left the bank (1) or stayed (0) | Classification target; never an input |

**Limitations:** exactly 10,000 rows; no dates or transaction history; no natural missing values; 36.2% zero balances; churn is imbalanced (20.4%); customer segments overlap (Silhouette about 0.13); results describe this Kaggle sample and should not be treated as causal effects or deployed for real banking decisions without fresh validation, fairness review, and monitoring.

---

## 3. Model Comparisons (Who Beat Whom & Why)

All evaluations below were measured on the held-out **2,000-row stratified test set**.

### 3.1 Regression — Predicting `Balance`

| Model | MAE | RMSE | R² | 5-Fold CV R² | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Linear Regression | 46,759.23 | 54,384.53 | 0.2495 | 0.2484 | Baseline linear fit |
| Decision Tree (Tuned: `max_depth=5, min_samples_leaf=5`) | **41,291.34** | 51,640.31 | 0.3233 | 0.3076 | Best MAE; interpretable |
| **AdaBoost Regressor (25 estimators, lr=0.05)** | 42,459.69 | **51,595.93** | **0.3245** | **0.3174** | **Best R²/RMSE after CV hyperparameter study** |

* **Key Insight:** Tuning the Decision Tree was critical — an unpruned default tree severely overfit (`R² = -0.3448`), while tuning (`max_depth=5, min_samples_leaf=5`) achieved `R² = 0.3233`. Overall `R²` is modest because 36.2% of customers (3,617 of 10,000) have an exact `0.0` balance, which is not strongly determined by age or tenure.

### 3.2 Classification — Predicting `Exited` (Churn)

| Model | Accuracy | Precision | Recall | F1-Score | Specificity | ROC-AUC | 5-Fold CV F1 | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Logistic Regression (`class_weight="balanced"`) | 0.7250 | 0.4022 | **0.7224** | 0.5167 | 0.7257 | 0.7906 | 0.5031 | High recall, many false positives |
| Decision Tree (Tuned: `max_depth=10, min_samples_leaf=5`) | 0.8345 | 0.6242 | 0.4693 | 0.5358 | 0.9278 | 0.7946 | 0.5466 | Interpretable, balanced |
| **AdaBoost Classifier (50 estimators)** | **0.8600** | **0.7635** | 0.4521 | **0.5679** | **0.9642** | **0.8481** | **0.5562** | **Best Classification Model** |

* **Key Insight:** Because churn is imbalanced (`20.4%` positive), **F1-Score** and **ROC-AUC** matter more than raw Accuracy. **AdaBoost** outperforms both Logistic Regression and Decision Tree on Accuracy (`0.86`), Precision (`0.7635`), F1 (`0.5679`), and ROC-AUC (`0.8481`).

### 3.3 Clustering — Customer Segmentation

Clustering uses **only** customer profile inputs (`CreditScore, Age, Tenure, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Geography, Gender`) — excluding `Balance` and `Exited`.

| Method | Best k / Setting | Metric | Score | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **K-Means++** | `k = 3` | Silhouette (Train / Test) | **0.1330 / 0.1316** | **Best Clustering Model** |
| K-Means++ vs Random Init (10 runs, E08) | `k = 3` | Mean Inertia | **52,555.28** vs 53,402.32 | K-Means++ converges better |
| K-Means++ vs Hierarchical (2,000 sample, E09) | Ward / Average / Complete | Silhouette | **0.1312** vs 0.1277 / 0.1094 / 0.0768 | K-Means++ beats all linkages |

### 3.4 Controlled Experiments Summary (E01–E09)

| Exp | Question Tested | Comparison & Measured Result | Conclusion |
| :---: | :--- | :--- | :--- |
| **E01** | Missing Values (10% injected MCAR) | Drop (`0.2419`) vs Median (`0.2425`) vs Mean (`0.2425`) R² | Imputation beats dropping rows |
| **E02** | Outlier Handling (IQR clipping) | Keep (`0.2495`) vs Clip (`0.2496`) R² | Keep valid extremes |
| **E03** | Feature Scaling (Linear Reg) | None (`0.2495`) vs Standard (`0.2495`) vs MinMax (`0.2495`) R² | Scale-invariant for Linear Regression |
| **E04** | Feature Engineering | Original (`0.2494`) vs Engineered (`0.2495`) R² | Honest minimal gain on Balance |
| **E05** | PCA Dimensionality Reduction | Without PCA (`0.2495`) vs With PCA (`0.1385`) R² | Do **not** use PCA here |
| **E06** | Hyperparameter Tuning | Default Tree (`-0.3448`) vs Tuned Tree (`0.3233`) R² | Tuning prevents severe overfitting |
| **E07** | Single Tree vs Ensemble | Regression: Tree (`0.3254`) vs AdaBoost (`0.3245`) R²<br>Classification: Tree (`0.5327`) vs AdaBoost (`0.5679`) F1 | AdaBoost wins Classification and is effectively tied with the depth-5 tree on Regression R² |
| **E08** | Cluster Initialization | Random (`53,402.32`) vs K-Means++ (`52,555.28`) Inertia | K-Means++ is more stable |
| **E09** | Clustering Algorithms | K-Means++ (`0.1312`) vs Ward (`0.1277`) vs Average (`0.1094`) vs Complete (`0.0768`) | K-Means++ wins |

---

## 4. Bonus Implementations (3 Challenges)

1. **Dynamic Decision Threshold (`06_bonus.ipynb` & `app/app.py`):**
   * Swept thresholds `0.10–0.90` on 5-fold out-of-fold AdaBoost probabilities from the training split; `0.45` maximized validation F1 (`0.5885`).
   * Final test reporting at `0.45` gives **F1 `0.5959`** and **Recall `0.6413`**, versus F1 `0.5679` and Recall `0.4521` at `0.50`.
   * The Streamlit slider updates validation precision/recall/F1 and the confusion matrix; the API also accepts a threshold query parameter.
2. **Explainable AI with SHAP (`06_bonus.ipynb`):**
   * Applied `shap.TreeExplainer` on the tuned Decision Tree classifier (200-row test sample).
   * **Top 5 Most Influential Features (mean |SHAP|):** `Age` (`0.1077`), `NumOfProducts` (`0.0821`), `IsActiveMember` (`0.0548`), `Balance` (`0.0330`), `Geography_Germany` (`0.0299`).
   * Saved global feature importance (`reports/shap_top_features.png`) and individual customer explanation (`reports/shap_customer.png`).
3. **REST API Deployment (`src/api.py`):**
   * Built with **FastAPI** + **Uvicorn** (`GET /` health check, `POST /predict` JSON prediction with input validation returning HTTP `400` on invalid values).

---

## Requirements completion evidence

Notebook `07_requirements_completion.ipynb` and `src/complete_requirements.py` add the explicit AdaBoost `n_estimators`/`learning_rate` study, feature-selection investigation, One-Hot versus Ordinal encoding comparison, IQR versus Z-score outlier comparison with training-only bounds, scaling comparisons for Logistic Regression and K-Means, before/after preprocessing evidence, correlation heatmap, Linear Regression diagnostics, Logistic/AdaBoost ROC and confusion matrices, cluster profiles with Silhouette/Davies-Bouldin/Calinski-Harabasz, validation-selected dynamic threshold with confusion counts, and per-model training/inference time, saved size, and convergence information. Generated tables and figures are in `reports/` and `reports/figures/`; the narrative summary is `reports/requirements_completion.md`.

The simple documentation is `reports/Bank_Customer_Churn_Documentation.pdf`, the final technical report is `reports/Bank_Customer_Churn_Technical_Report.pdf`, application screenshots are in `reports/screenshots/`, and the short demonstration video is `reports/Bank_Customer_Churn_Demo.mp4`.

## 5. Technologies Used

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python |
| **Data Manipulation** | `pandas`, `numpy` |
| **Machine Learning** | `scikit-learn` (Pipelines, ColumnTransformer, GridSearchCV, Linear/Logistic Regression, Decision Trees, AdaBoost, K-Means++, Hierarchical Clustering, PCA) |
| **Explainability (XAI)** | `shap` (`TreeExplainer`) |
| **Visualization** | `matplotlib`, `seaborn`, `plotly` |
| **Web App & API** | `streamlit`, `fastapi`, `uvicorn`, `pydantic`, `httpx` |
| **Model Persistence** | `joblib` |
| **Version Control** | Git & GitHub |

---

## 6. Team Roles & Responsibilities

| Student Name | Role |
| :--- | :--- |
| Mennatullah Ehab Ibrahim | Data preprocessing and exploratory data analysis |
| Hanaa Sameh Mohamed | Regression and classification models |
| Yomna Khaled Mohamed | Clustering and controlled experiments E01–E09 |
| Moaaz Sherif Shehata | Project coordination, final integration, and documentation |
| Mostafa Akram Mohamed | Streamlit application, FastAPI, and bonus features |
| Makram Mohamed Makram | Testing, technical report, screenshots, and demo video |

---

## 7. How to Run Locally

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. (Optional) Retrain and save all models
python src/train.py

# 3. Run the Streamlit Web App
python -m streamlit run app/app.py

# 4. Run the FastAPI REST API (from src/ folder)
cd src
python -m uvicorn api:app --reload
# Open http://127.0.0.1:8000/docs
```
