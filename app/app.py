"""Bank Customer Churn — Streamlit app.

Run from the project root:
    streamlit run app/app.py

The app loads the saved models from models/ and never retrains.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent.parent
SRC_DIR = BASE / "src"
DATA_PATH = BASE / "data" / "Churn_Modelling.csv"
SAMPLE_GOOD_PATH = BASE / "data" / "sample_input.csv"
REPORTS = BASE / "reports"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(BASE))

from predict import (  # noqa: E402
    CLASSIFICATION_MODELS,
    RAW_COLUMNS,
    REGRESSION_MODELS,
    predict,
    validate,
)

st.set_page_config(page_title="Bank Customer Churn", page_icon="🏦", layout="wide")


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_report_csv(filename):
    return pd.read_csv(REPORTS / filename)


def chosen_threshold():
    """Threshold selected on out-of-fold validation data (never the test set)."""
    try:
        summary = json.loads((REPORTS / "threshold_summary.json").read_text(encoding="utf-8"))
        return float(summary["chosen_threshold"])
    except Exception:
        return 0.45


PRESETS = {
    "high_risk": {
        "credit": 520,
        "geo": "Germany",
        "gender": "Female",
        "age": 54,
        "tenure": 2,
        "balance": 125000.0,
        "products": 3,
        "card": 1,
        "active": 0,
        "salary": 95000.0,
    },
    "loyal": {
        "credit": 760,
        "geo": "France",
        "gender": "Male",
        "age": 34,
        "tenure": 7,
        "balance": 0.0,
        "products": 2,
        "card": 1,
        "active": 1,
        "salary": 115000.0,
    },
    "default": {
        "credit": 650,
        "geo": "France",
        "gender": "Male",
        "age": 40,
        "tenure": 5,
        "balance": 50000.0,
        "products": 1,
        "card": 1,
        "active": 1,
        "salary": 100000.0,
    },
}


def init_preset_state():
    if "preset" not in st.session_state:
        st.session_state["preset"] = PRESETS["default"].copy()


def render_overview():
    st.header("Project Overview")
    st.write(
        "This system predicts whether a bank customer will leave the bank (**churn**), "
        "estimates their expected account **balance**, and assigns them to a customer **segment**."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", "10,000", "0 missing / 0 duplicates")
    c2.metric("Churn Rate", "20.4%", "2,037 left / 7,963 stayed")
    c3.metric("Best Churn Model", "AdaBoost", "ROC-AUC 0.848 | F1 0.596 @ 0.45")
    c4.metric("Best Balance Model", "AdaBoost", "Tuned · R² 0.325")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Core Tasks (Zero Leakage)")
        st.markdown(
            "- **Classification (`Exited`):** Predicts churn probability (`AdaBoost`, `Decision Tree`, `Logistic Regression`).\n"
            "- **Regression (`Balance`):** Predicts account balance (`Tuned Decision Tree`, `AdaBoost`, `Linear Regression`).\n"
            "- **Clustering (`Segment`):** Groups customers into 3 segments (`K-Means++`) without using `Balance` or `Exited`.\n"
            "- **Split:** Stratified 80/20 split (`seed=42`) + 5-fold CV on train."
        )
    with right:
        st.subheader("Bonus & Deployment Highlights")
        st.markdown(
            "- **Dynamic Threshold:** Tuning threshold from `0.50` to `0.45` raises F1 from `0.568` to `0.596` and Recall from `45%` to `64%`.\n"
            "- **Explainable AI (SHAP):** `Age`, `NumOfProducts`, and `IsActiveMember` are the top churn drivers.\n"
            "- **REST API (`FastAPI`):** Live JSON endpoint at `POST /predict` (`src/api.py`).\n"
            "- **Pre-trained Pipelines:** All `.joblib` pipelines load instantly with zero retraining."
        )


def render_explore():
    st.header("Explore the Dataset")
    df = load_dataset()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing Values", int(df.isna().sum().sum()))
    c4.metric("Zero-Balance Customers", f"{(df['Balance'] == 0).mean() * 100:.1f}%")

    col1, col2 = st.columns(2)
    with col1:
        geo_df = df.groupby("Geography", as_index=False)["Exited"].mean()
        geo_df["Churn %"] = (geo_df["Exited"] * 100).round(1)
        fig = px.bar(
            geo_df,
            x="Geography",
            y="Churn %",
            color="Geography",
            text="Churn %",
            title="Churn Rate by Country (%)",
        )
        fig.update_layout(showlegend=False, yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        age_bins = pd.cut(df["Age"], [0, 30, 40, 50, 60, 100], labels=["<=30", "31-40", "41-50", "51-60", "60+"])
        age_df = df.groupby(age_bins, observed=False)["Exited"].mean().reset_index()
        age_df.columns = ["Age Group", "Exited"]
        age_df["Churn %"] = (age_df["Exited"] * 100).round(1)
        fig = px.bar(
            age_df,
            x="Age Group",
            y="Churn %",
            text="Churn %",
            color="Churn %",
            color_continuous_scale="Reds",
            title="Churn Rate by Age Group (%)",
        )
        fig.update_layout(coloraxis_showscale=False, yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig = px.histogram(
            df,
            x="Balance",
            color=df["Exited"].map({0: "Stayed", 1: "Left"}),
            nbins=30,
            barmode="overlay",
            title="Balance Distribution (36.2% Zero-Balance Spike)",
            labels={"color": "Status"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        prod_df = df.groupby(["NumOfProducts", "IsActiveMember"], as_index=False)["Exited"].mean()
        prod_df["Churn %"] = (prod_df["Exited"] * 100).round(1)
        prod_df["Activity"] = prod_df["IsActiveMember"].map({0: "Inactive", 1: "Active"})
        fig = px.bar(
            prod_df,
            x="NumOfProducts",
            y="Churn %",
            color="Activity",
            barmode="group",
            text="Churn %",
            title="Churn Rate by Products & Activity (%)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Summary Statistics"):
        st.dataframe(df.describe().T[["mean", "std", "min", "max"]].round(2), use_container_width=True)


def render_predict_one():
    init_preset_state()
    st.header("Predict One Customer")

    b1, b2, b3, _ = st.columns([1.2, 1.2, 1.0, 2.6])
    if b1.button("Load High-Risk Example"):
        st.session_state["preset"] = PRESETS["high_risk"].copy()
        st.rerun()
    if b2.button("Load Loyal Example"):
        st.session_state["preset"] = PRESETS["loyal"].copy()
        st.rerun()
    if b3.button("Reset Default"):
        st.session_state["preset"] = PRESETS["default"].copy()
        st.rerun()

    p = st.session_state["preset"]
    geos = ["France", "Germany", "Spain"]
    genders = ["Male", "Female"]
    clf_keys = list(CLASSIFICATION_MODELS)
    reg_keys = list(REGRESSION_MODELS)

    with st.form("one_customer_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("Customer Profile")
            credit = st.slider("CreditScore", 300, 850, int(p["credit"]))
            geo = st.selectbox("Geography", geos, index=geos.index(p["geo"]))
            gender = st.selectbox("Gender", genders, index=genders.index(p["gender"]))
            age = st.slider("Age", 18, 100, int(p["age"]))
            active = st.selectbox("IsActiveMember (1 = Yes, 0 = No)", [0, 1], index=int(p["active"]))

        with col2:
            st.subheader("Bank Account")
            tenure = st.slider("Tenure (years with bank)", 0, 10, int(p["tenure"]))
            balance = st.number_input("Current Balance (used for Churn)", 0.0, 250000.0, float(p["balance"]), step=1000.0)
            products = st.slider("NumOfProducts", 1, 4, int(p["products"]))
            card = st.selectbox("HasCrCard (1 = Yes, 0 = No)", [0, 1], index=int(p["card"]))
            salary = st.number_input("EstimatedSalary", 0.0, 200000.0, float(p["salary"]), step=1000.0)

        with col3:
            st.subheader("Model Settings")
            clf_default = clf_keys.index("AdaBoost") if "AdaBoost" in clf_keys else 0
            reg_default = reg_keys.index("AdaBoost") if "AdaBoost" in reg_keys else 0
            clf_name = st.selectbox("Classification model", clf_keys, index=clf_default)
            reg_name = st.selectbox("Regression model", reg_keys, index=reg_default)
            threshold = st.slider(
                "Decision threshold",
                0.10,
                0.90,
                chosen_threshold(),
                0.05,
                help="Default was selected on out-of-fold validation data; see Model Comparison & Bonus.",
            )
            st.caption("Note: Regression estimates expected Balance without using the entered Balance.")

        go_btn = st.form_submit_button("Predict Customer", type="primary", use_container_width=True)

    if go_btn:
        row = pd.DataFrame([{
            "CreditScore": credit,
            "Geography": geo,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": card,
            "IsActiveMember": active,
            "EstimatedSalary": salary,
        }])
        errors = validate(row)
        if errors:
            for e in errors:
                st.error(e)
            return

        out = predict(row, reg_name=reg_name, clf_name=clf_name, threshold=threshold).iloc[0]
        prob = float(out["churn_probability"])
        label = str(out["churn_label"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Churn Prediction", label, f"Probability: {prob:.1%} (thr {threshold:.2f})")
        m2.metric("Estimated Balance", f"${out['predicted_balance']:,.2f}", f"Model: {reg_name}")
        m3.metric("Customer Segment", f"Cluster {int(out['cluster'])}", "K-Means++ (k=3)")

        st.progress(min(max(prob, 0.0), 1.0), text=f"Churn Risk Score: {prob:.2%}")
        if label == "Will leave":
            st.error(f"High Churn Risk: probability ({prob:.2%}) >= threshold ({threshold:.2f}). Recommended for retention offer.")
        else:
            st.success(f"Low Churn Risk: probability ({prob:.2%}) < threshold ({threshold:.2f}). Customer likely to stay.")


def render_batch():
    st.header("Batch Prediction from CSV")
    st.write("Required columns (no `RowNumber`, `CustomerId`, `Surname`, or `Exited` needed):")
    st.code(", ".join(RAW_COLUMNS))

    c1, c2, c3 = st.columns(3)
    reg_keys = list(REGRESSION_MODELS)
    clf_keys = list(CLASSIFICATION_MODELS)
    reg_name = c1.selectbox("Regression model", reg_keys, index=reg_keys.index("AdaBoost"))
    clf_name = c2.selectbox("Classification model", clf_keys, index=clf_keys.index("AdaBoost"))
    threshold = c3.slider("Decision threshold", 0.10, 0.90, chosen_threshold(), 0.05)

    use_sample = st.checkbox("Use built-in `data/sample_input.csv` for quick demo")
    uploaded = st.file_uploader("Or upload a CSV file", type=["csv"])

    data = None
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            return
    elif use_sample:
        data = pd.read_csv(SAMPLE_GOOD_PATH)

    if data is not None:
        errors = validate(data)
        if errors:
            for e in errors:
                st.error(e)
            return

        out = predict(data, reg_name=reg_name, clf_name=clf_name, threshold=threshold)
        leavers = int(out["predicted_churn"].sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Customers Processed", len(out))
        m2.metric("Predicted to Leave", leavers)
        m3.metric("Predicted Churn Rate", f"{(leavers / len(out)) * 100:.1f}%")

        st.dataframe(out, use_container_width=True)
        st.download_button(
            "Download results as CSV",
            out.to_csv(index=False).encode(),
            file_name="batch_predictions.csv",
            mime="text/csv",
        )


def render_comparison():
    st.header("Model Comparison & Bonus Insights")
    st.caption("Evaluated on the held-out 2,000-row stratified test set (seed=42).")

    tab1, tab2, tab3 = st.tabs(["Models: Who Beat Whom", "Experiments (E01–E09)", "Bonus: Threshold & SHAP"])

    with tab1:
        try:
            reg_df = load_report_csv("regression_results.csv").rename(columns={"Unnamed: 0": "Model"})
            clf_df = load_report_csv("classification_results.csv").rename(columns={"Unnamed: 0": "Model"})
            clu_df = load_report_csv("clustering_results.csv")
        except FileNotFoundError:
            st.error("Result files are missing. Run `python src/train.py` first.")
            return

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Regression (Predict Balance)")
            fig = px.bar(reg_df, x="Model", y="R2", text="R2", color="Model", title="R² Score (Higher is Better)")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(reg_df, use_container_width=True, hide_index=True)

        with col2:
            st.subheader("Classification (Predict Exited)")
            clf_melt = clf_df.melt(id_vars="Model", value_vars=["Accuracy", "F1", "ROC_AUC"], var_name="Metric", value_name="Score")
            fig = px.bar(
                clf_melt,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                text="Score",
                title="Classification Metrics (Higher is Better)",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(clf_df, use_container_width=True, hide_index=True)

        st.subheader("Clustering (K-Means++)")
        st.dataframe(clu_df, use_container_width=True, hide_index=True)
        try:
            profiles = load_report_csv("cluster_profiles.csv")
            st.subheader("Cluster Profiles")
            st.dataframe(profiles, use_container_width=True, hide_index=True)
            p1, p2 = st.columns(2)
            fig = px.bar(profiles, x="cluster", y="customers", text="customers",
                         title="Customers per Cluster")
            p1.plotly_chart(fig, use_container_width=True)
            fig = px.bar(profiles, x="cluster", y="churn_rate_%", text="churn_rate_%",
                         title="Observed Churn Rate by Cluster (%)")
            p2.plotly_chart(fig, use_container_width=True)
            st.caption("Churn and Balance are profile outcomes only; neither was a clustering input.")
        except FileNotFoundError:
            st.warning("cluster_profiles.csv not found. Run python src/complete_requirements.py.")

    with tab2:
        try:
            exp_df = load_report_csv("experiments.csv")
            st.dataframe(exp_df, use_container_width=True, hide_index=True)
            st.info(
                "Key takeaways: Imputation beats dropping (E01); PCA hurts R² from 0.25 to 0.14 (E05); "
                "Tuning the Decision Tree fixes severe overfitting from R² -0.34 to +0.32 (E06); "
                "K-Means++ beats Random init (E08) and Hierarchical clustering (E09)."
            )
        except FileNotFoundError:
            st.error("experiments.csv is missing.")

    with tab3:
        st.subheader("1. Dynamic Decision Threshold (AdaBoost)")
        try:
            thr_df = load_report_csv("threshold_results.csv")
            fig = go.Figure()
            for col_name, color in [("f1", "#1f77b4"), ("recall", "#2ca02c"), ("precision", "#ff7f0e")]:
                fig.add_trace(go.Scatter(x=thr_df["threshold"], y=thr_df[col_name], mode="lines+markers", name=col_name.upper(), line=dict(color=color)))
            chosen = chosen_threshold()
            fig.add_vline(x=chosen, line_dash="dash", line_color="red",
                          annotation_text=f"Chosen on validation ({chosen:.2f})")
            fig.update_layout(title="Precision, Recall & F1 across Thresholds (validation)",
                              xaxis_title="Threshold", yaxis_title="Score")
            st.plotly_chart(fig, use_container_width=True)
            selected = st.slider("Explore decision threshold", 0.10, 0.90, chosen, 0.05,
                                 key="bonus_threshold")
            row = thr_df.iloc[(thr_df["threshold"] - selected).abs().argmin()]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Precision", f"{row['precision']:.3f}")
            m2.metric("Recall", f"{row['recall']:.3f}")
            m3.metric("F1", f"{row['f1']:.3f}")
            m4.metric("Accuracy", f"{row['accuracy']:.3f}")
            if {"tn", "fp", "fn", "tp"}.issubset(thr_df.columns):
                matrix = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
                fig = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues",
                                x=["Predicted stay", "Predicted leave"],
                                y=["Actual stay", "Actual leave"],
                                title=f"Validation confusion matrix at threshold {selected:.2f}")
                st.plotly_chart(fig, use_container_width=True)
            st.caption("Metrics are 5-fold out-of-fold validation results on the training split; the test set was not used to choose the threshold.")
        except FileNotFoundError:
            st.warning("threshold_results.csv not found.")

        st.subheader("2. Explainable AI (SHAP Feature Importance)")
        c1, c2 = st.columns(2)
        top_img = REPORTS / "shap_top_features.png"
        one_img = REPORTS / "shap_customer.png"
        if top_img.exists():
            c1.image(str(top_img), caption="Global Top Features (mean |SHAP value|, 200 test rows)")
        if one_img.exists():
            c2.image(str(one_img), caption="Single Customer Explanation (SHAP values)")


# ---------------- Navigation ----------------
st.title("🏦 Bank Customer Churn Prediction")
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Overview", "Explore Data", "Predict One Customer", "Batch Prediction", "Model Comparison & Bonus"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption("Dataset: 10,000 customers (20.4% churn)\nSplit: 80/20 Stratified (seed=42)")

if page == "Overview":
    render_overview()
elif page == "Explore Data":
    render_explore()
elif page == "Predict One Customer":
    render_predict_one()
elif page == "Batch Prediction":
    render_batch()
else:
    render_comparison()
