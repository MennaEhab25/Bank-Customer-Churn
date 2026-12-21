"""Build the final PDF technical report from generated project evidence.

Run after train.py and complete_requirements.py:
    python src/build_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

BASE = Path(__file__).resolve().parent.parent
REPORTS = BASE / "reports"
FIGURES = REPORTS / "figures"
SCREENSHOTS = REPORTS / "screenshots"
OUTPUT = REPORTS / "Bank_Customer_Churn_Technical_Report.pdf"

NAVY = colors.HexColor("#12355B")
BLUE = colors.HexColor("#2563EB")
LIGHT = colors.HexColor("#EAF1FB")
GREY = colors.HexColor("#475569")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontSize=28,
                          leading=34, textColor=NAVY, alignment=TA_CENTER))
styles.add(ParagraphStyle(name="CoverSub", parent=styles["Normal"], fontSize=14,
                          leading=20, textColor=GREY, alignment=TA_CENTER))
styles.add(ParagraphStyle(name="Body2", parent=styles["Normal"], fontSize=10.5,
                          leading=15, alignment=TA_LEFT, spaceAfter=7))
styles.add(ParagraphStyle(name="TableHeader", parent=styles["Normal"], fontSize=8.5,
                          leading=10, textColor=colors.white))
styles.add(ParagraphStyle(name="Caption2", parent=styles["Normal"], fontSize=9,
                          leading=12, textColor=GREY, alignment=TA_CENTER, spaceAfter=10))
for name, size in (("Heading1", 17), ("Heading2", 13), ("Heading3", 11)):
    styles[name].textColor = NAVY
    styles[name].fontSize = size
    styles[name].spaceBefore = 14
    styles[name].spaceAfter = 7


def p(text, style="Body2"):
    return Paragraph(text, styles[style])


def heading(text, level=1):
    return Paragraph(text, styles[f"Heading{level}"])


def table(frame, widths=None, fontsize=8.5):
    data = [[Paragraph(f"<b>{column}</b>", styles["TableHeader"]) for column in frame.columns]]
    for row in frame.itertuples(index=False):
        data.append([Paragraph(str(value), styles["Normal"]) for value in row])
    result = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTSIZE", (0, 0), (-1, -1), fontsize),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return result


def figure(path, caption, width=16 * cm):
    path = Path(path)
    if not path.exists():
        return [p(f"<i>Figure unavailable: {path.name}</i>")]
    from PIL import Image as PILImage
    with PILImage.open(path) as image:
        ratio = image.height / image.width
    return [Image(str(path), width=width, height=width * ratio),
            p(caption, "Caption2")]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(GREY)
    canvas.setFont("Helvetica", 8)
    if doc.page > 1:
        canvas.drawString(2 * cm, 1.2 * cm, "Bank Customer Churn Prediction System — Data Science Project")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def main():
    results = json.loads((REPORTS / "final_results.json").read_text())
    threshold = json.loads((REPORTS / "threshold_summary.json").read_text())
    story = []

    # Cover
    story += [Spacer(1, 2.2 * cm),
              p("Benha University", "CoverSub"),
              p("Faculty of Computers & Artificial Intelligence", "CoverSub"),
              p("Fourth Year — Scientific Computing Department", "CoverSub"),
              Spacer(1, 1.2 * cm),
              p("Bank Customer Churn<br/>Prediction System", "CoverTitle"),
              Spacer(1, 0.5 * cm),
              p("End-to-End Machine Learning System:<br/>Regression, Classification, Clustering, Explainability and Deployment", "CoverSub"),
              Spacer(1, 0.8 * cm),
              p("Data Science Group Project", "CoverSub"),
              Spacer(1, 1.0 * cm)]
    team = pd.DataFrame({
        "Student name": [
            "Mennatullah Ehab Ibrahim",
            "Hanaa Sameh Mohamed",
            "Yomna Khaled Mohamed",
            "Moaaz Sherif Shehata",
            "Mostafa Akram Mohamed",
            "Makram Mohamed Makram",
        ],
        "Section": [5, 5, 5, 5, 4, 5],
        "Student ID": ["23100607", "23100648", "23100661", "23100593", "23100581", "23100597"],
    })
    story += [table(team, widths=[8 * cm, 4 * cm, 4 * cm]),
              Spacer(1, 0.5 * cm),

              PageBreak()]

    story += [heading("Executive Summary"),
              p("This project builds a leakage-aware machine-learning system for bank customer retention. It predicts whether a customer will leave (<b>Exited</b>), estimates the expected account <b>Balance</b> for a similar customer profile, and segments customers with clustering. A Streamlit application and a FastAPI REST service expose the saved pipelines to non-programmers and other software."),
              p(f"On the held-out 2,000-row stratified test set, AdaBoost is the strongest churn classifier (accuracy {results['classification']['adaboost']['Accuracy']:.3f}, F1 {results['classification']['adaboost']['F1']:.4f}, ROC-AUC {results['classification']['adaboost']['ROC_AUC']:.4f}). Tuned AdaBoost is also the strongest Balance regressor by R² ({results['regression']['adaboost']['R2']:.4f}) and RMSE, while the tuned Decision Tree has the best MAE. K-Means++ with k=3 gives soft, overlapping customer segments (test Silhouette {results['clustering']['silhouette_test']:.4f})."),
              p("Three bonus challenges are implemented: a validation-selected dynamic decision threshold, SHAP explainability, and a documented REST API. Model and preprocessing choices were evaluated on the training split with cross-validation or out-of-fold predictions; the test split was reserved for final reporting.")]

    story += [heading("1. Problem, Users, and Data"),
              p("<b>Problem and value.</b> Retaining an existing bank customer is normally cheaper than acquiring a new one. The intended users are retention analysts who need to identify customers at risk of leaving, understand the drivers, estimate expected balance, and tailor actions by segment."),
              p("<b>Dataset.</b> Kaggle Bank Customer Churn Modelling data, supplied as <font face='Courier'>data/Churn_Modelling.csv</font>: 10,000 rows and 14 columns before cleaning, with numerical and categorical variables, no missing values, and no duplicate rows. The original repository did not state a redistribution licence; the team should confirm the Kaggle dataset-page terms before redistribution beyond course submission."),
              p("<b>Prediction time.</b> Prediction is made at a retention-review point for an existing customer, before the exit outcome is known. Current profile and current Balance are known then. Balance is therefore allowed for churn classification, excluded from Balance-regression inputs, and used only as a clustering profile outcome. Exited is never an input. Because there are no dates, the Balance model estimates expected balance for a similar profile rather than a dated future forecast.")]
    dictionary = pd.DataFrame([
        ["RowNumber, CustomerId, Surname", "Identifiers", "Dropped"],
        ["CreditScore", "Credit score", "Input"],
        ["Geography", "France / Germany / Spain", "Categorical input"],
        ["Gender", "Female / Male", "Categorical input"],
        ["Age", "Age in years", "Input"],
        ["Tenure", "Years with the bank", "Input"],
        ["Balance", "Current account balance", "Regression target; classification input"],
        ["NumOfProducts", "Bank products used", "Input"],
        ["HasCrCard", "Has credit card (1/0)", "Input"],
        ["IsActiveMember", "Active member (1/0)", "Input"],
        ["EstimatedSalary", "Estimated annual salary", "Input"],
        ["Exited", "Left (1) or stayed (0)", "Classification target"],
    ], columns=["Column", "Meaning", "Role"])
    story += [table(dictionary, widths=[5.2 * cm, 5.2 * cm, 5.6 * cm])]

    story += [heading("2. Preprocessing and Exploratory Analysis"),
              p("Identifiers were dropped. Numeric variables use median imputation and standard scaling; Geography and Gender use most-frequent imputation and One-Hot encoding with unknown categories ignored by the pipeline and rejected with a clear message at the application boundary. All learned transformations live inside scikit-learn <b>Pipeline/ColumnTransformer</b> objects fitted on training data only and reused at inference."),
              p("Two engineered features were added: <b>products_per_year = NumOfProducts / (Tenure + 1)</b> and <b>is_senior = Age ≥ 60</b>. No feature is derived from a target. Class imbalance (20.4% churn) is handled with stratified splitting, F1/ROC-AUC evaluation, and balanced class weights for Logistic Regression."),
              p("The EDA notebook answers ten analytical questions and includes line, area, histogram, bar, pie, box, scatter, and bubble plots. Key corrected findings are: Germany has the highest churn; inactive and older customers churn more; 36.2% of customers (3,617) have exactly zero balance; and churn by number of products is non-linear — 27.7% for one product, 7.6% for two, 82.7% for three, and 100% for four, with the last two groups being small.")]
    story += figure(FIGURES / "correlation_heatmap.png", "Figure 1. Correlation heatmap on the training split.")
    story += figure(FIGURES / "before_after_preprocessing.png", "Figure 2. Example distribution before and after standardization.")

    story += [heading("3. Models and Final Results"),
              p("The data were split 80/20 with stratification on Exited and seed 42. Five-fold cross-validation on the training split and GridSearchCV were used for tuning. Regression is reported with MAE, MSE, RMSE, and R²; classification with accuracy, precision, recall, F1, specificity, ROC-AUC, and confusion matrices; clustering with Silhouette, Davies-Bouldin, and Calinski-Harabasz.")]
    regression = pd.DataFrame(results["regression"]).T.reset_index(names="Model")
    classification = pd.DataFrame(results["classification"]).T.reset_index(names="Model")
    story += [heading("Regression: Balance", 2), table(regression),
              heading("Classification: Exited", 2), table(classification)]
    story += figure(FIGURES / "linear_regression_diagnostics.png",
                    "Figure 3. Linear Regression predicted-vs-actual and residual diagnostics. Linear Regression minimises squared error; residuals remain large because 36.2% of balances are exactly zero.")
    story += figure(FIGURES / "adaboost_roc_confusion.png",
                    "Figure 4. AdaBoost ROC curve and confusion matrix at the default 0.50 threshold.")
    story += [p("Decision Trees were tuned over depth and minimum leaf size; an unpruned regression tree overfit severely (test R² −0.3448), while tuning recovered R² 0.3233. AdaBoost hyperparameters were studied explicitly over n_estimators and learning rate for both tasks; the deployed classifier uses 50 estimators at learning rate 1.0 and the deployed regressor uses 25 estimators at learning rate 0.05, following cross-validation.")]
    story += figure(FIGURES / "adaboost_study.png", "Figure 5. AdaBoost hyperparameter study (5-fold CV on training data).")

    experiments = pd.read_csv(REPORTS / "experiments.csv")
    story += [heading("4. Controlled Experiments E01–E09"),
              p("The experiment notebook compares missing-value treatments, outlier handling, scaling, feature engineering, PCA, tuning, single tree versus AdaBoost, K-Means initialization, and K-Means++ versus hierarchical clustering. Corrected E01 scores every strategy on the same complete test rows, and E02 learns IQR bounds from training data only. Completion analyses additionally compare encoding methods, IQR versus Z-score clipping, scaling for Logistic Regression and K-Means, and feature selection."),
              table(experiments, widths=[4 * cm, 6 * cm, 3 * cm, 3 * cm])]
    preprocessing = pd.read_csv(REPORTS / "preprocessing_comparison.csv")
    selection = pd.read_csv(REPORTS / "feature_selection.csv")
    story += [heading("Preprocessing and feature-selection comparisons", 2),
              table(preprocessing), Spacer(1, 0.3 * cm), table(selection)]
    story += figure(FIGURES / "feature_selection.png", "Figure 6. Feature-selection investigation.")

    profiles = pd.read_csv(REPORTS / "cluster_profiles.csv")[
        ["cluster", "customers", "customer_share_%", "Age", "Balance",
         "NumOfProducts", "IsActiveMember", "EstimatedSalary", "churn_rate_%"]
    ].rename(columns={"cluster": "Cluster", "customers": "Customers",
                      "customer_share_%": "Share %", "IsActiveMember": "Active rate",
                      "EstimatedSalary": "Avg salary", "churn_rate_%": "Churn %"})
    clustering = pd.read_csv(REPORTS / "clustering_metrics.csv").fillna("—").rename(columns={
        "method": "Method", "sample": "Sample", "silhouette": "Silhouette",
        "davies_bouldin": "Davies-Bouldin", "calinski_harabasz": "Calinski-Harabasz",
        "convergence_n_iter": "Iterations", "inertia": "Inertia"})
    story += [heading("5. Customer Segmentation"),
              p("Clustering inputs exclude Balance and Exited. K-Means random initialization was compared with K-Means++ over repeated runs; elbow and Silhouette analyses selected k=3. Hierarchical clustering used a justified 2,000-row sample and compared Ward, average, and complete linkage with a dendrogram in the clustering notebook."),
              table(clustering), Spacer(1, 0.3 * cm), table(profiles)]
    story += figure(FIGURES / "cluster_profiles.png", "Figure 7. Cluster sizes and observed churn by segment.")

    story += [heading("6. Application and Deployment"),
              p("The Streamlit application provides project overview, dataset exploration with Plotly, manual prediction, batch CSV prediction, model selection, model/experiment comparison, cluster profiles, dynamic-threshold exploration, and SHAP figures. It validates ranges, unknown categories, missing columns, duplicate columns, and non-numeric text; missing values are imputed by the saved pipelines; reordered and extra CSV columns are handled; batch results can be exported. Saved joblib pipelines are loaded without retraining."),
              p("Run with <font face='Courier'>python -m pip install -r requirements.txt</font>, then <font face='Courier'>python -m streamlit run app/app.py</font>. The API runs from <font face='Courier'>src/</font> with <font face='Courier'>python -m uvicorn api:app --reload</font> and documents itself at <font face='Courier'>/docs</font>.")]
    screenshots = sorted(SCREENSHOTS.glob("*.png")) if SCREENSHOTS.exists() else []
    for shot in screenshots:
        story += figure(shot, f"Application screenshot: {shot.stem.replace('_', ' ').title()}", width=16.5 * cm)

    chosen = threshold["chosen_threshold"]
    val = threshold["validation_at_chosen"]
    test_at = threshold["test_at_chosen"]
    story += [heading("7. Bonus Challenges"),
              heading("Dynamic decision threshold", 2),
              p(f"The threshold was selected from 5-fold out-of-fold probabilities on the training split, not from the test set. The chosen threshold is <b>{chosen:.2f}</b> (validation precision {val['precision']:.4f}, recall {val['recall']:.4f}, F1 {val['f1']:.4f}; confusion TN={val['tn']}, FP={val['fp']}, FN={val['fn']}, TP={val['tp']}). Final test reporting at that threshold gives precision {test_at['precision']:.4f}, recall {test_at['recall']:.4f}, and F1 {test_at['f1']:.4f}. In the app, moving the slider updates validation precision, recall, F1, accuracy, and the confusion matrix."),
              heading("Explainable AI with SHAP", 2),
              p("SHAP TreeExplainer explains the tuned Decision Tree classifier globally and for an individual customer. Age, NumOfProducts, IsActiveMember, Balance, and Geography_Germany are the leading drivers in the saved analysis. The limitation is explicit: SHAP explains the interpretable tree, not the stronger AdaBoost classifier, and SHAP values describe model behaviour rather than proven causes."),
              heading("REST API", 2),
              p("FastAPI exposes GET / for health and POST /predict for one customer, with model and threshold query parameters, documented schemas, successful JSON predictions, and HTTP 400 validation errors. The bonus notebook demonstrates a valid request and an unknown-Geography request.")]
    story += figure(FIGURES / "threshold_validation.png", "Figure 8. Validation-based dynamic threshold selection.")
    story += figure(REPORTS / "shap_top_features.png", "Figure 9. Global SHAP feature importance.")
    story += figure(REPORTS / "shap_customer.png", "Figure 10. Individual-customer SHAP explanation.")

    efficiency = pd.read_csv(REPORTS / "model_efficiency.csv").rename(columns={
        "task": "Task", "model": "Model", "training_time_seconds": "Train (s)",
        "inference_ms_per_1000_rows": "Inference ms/1k",
        "saved_model_size_kb": "Size KB", "convergence": "Convergence"})
    story += [heading("8. Efficiency, Reproducibility, and Limitations"),
              p("Training time, inference time per 1,000 rows, saved model size, and convergence information were measured for every deployed model."),
              table(efficiency),
              p("<b>Reproducibility.</b> Seed 42 is used throughout. Source code is organised under <font face='Courier'>src/</font>, notebooks under <font face='Courier'>notebooks/</font>, saved pipelines under <font face='Courier'>models/</font>, and generated evidence under <font face='Courier'>reports/</font>. Retrain with <font face='Courier'>python src/train.py</font>, regenerate completion evidence with <font face='Courier'>python src/complete_requirements.py</font>, rebuild this report with <font face='Courier'>python src/build_report.py</font>, and run tests with <font face='Courier'>python -m unittest discover -s tests -v</font>."),
              p("<b>Limitations.</b> The dataset is exactly at the 10,000-row minimum, has no dates or transaction history, and contains no natural missing values. Balance regression is intrinsically weak because 36.2% of balances are zero and demographics only partly determine balance. Clusters overlap. The API and app are local demonstrations without authentication or production monitoring. Results are associational, not causal, and real banking use would require fresh data, fairness and privacy review, drift monitoring, and controlled validation."),
              heading("Source-Code Reference", 2),
              p("Repository structure: <font face='Courier'>app/app.py</font> (Streamlit), <font face='Courier'>src/common.py</font> (data/features/preprocessing), <font face='Courier'>src/train.py</font> (training), <font face='Courier'>src/predict.py</font> (validation/inference), <font face='Courier'>src/api.py</font> (FastAPI), <font face='Courier'>src/complete_requirements.py</font> (completion analyses), and notebooks 00–07. A short demonstration video is supplied as <font face='Courier'>reports/Bank_Customer_Churn_Demo.mp4</font>.")]

    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4,
                            leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Bank Customer Churn Prediction System",
                            author="Benha University Data Science Team")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
