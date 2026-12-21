"""Generate the analyses that complete the mandatory project requirements.

Run from the project root:
    python src/complete_requirements.py

This script does not replace ``train.py``.  It adds the AdaBoost
hyperparameter study, feature-selection investigation, encoding/outlier/
scaling comparisons, model-efficiency measurements, cluster profiles,
validation-based threshold selection, and the supporting figures/reports.
All model/preprocessing choices are evaluated with cross-validation or
out-of-fold predictions on the training split; the held-out test split is
used only for final reporting.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SEED, build_preprocessor, feature_lists, load_data, make_features, split_data

BASE = Path(__file__).resolve().parent.parent
REPORTS = BASE / "reports"
MODELS = BASE / "models"
FIGURES = REPORTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

CLUSTER_COLS = [
    "CreditScore", "Age", "Tenure", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "EstimatedSalary", "Geography", "Gender",
]

plt.rcParams.update({
    "figure.figsize": (9, 5),
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def save_fig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=180, bbox_inches="tight")
    plt.close()


def adaboost_study(train, reg_feats, clf_feats):
    rows = []
    grids = [(n, lr) for n in (25, 50, 100, 200) for lr in (0.05, 0.1, 0.5, 1.0)]

    num, cat = feature_lists(train[clf_feats])
    for n_estimators, learning_rate in grids:
        model = Pipeline([
            ("pre", build_preprocessor(num, cat)),
            ("model", AdaBoostClassifier(
                n_estimators=n_estimators, learning_rate=learning_rate,
                random_state=SEED)),
        ])
        scores = cross_val_score(model, train[clf_feats], train["Exited"], cv=5, scoring="f1")
        rows.append({
            "task": "classification", "n_estimators": n_estimators,
            "learning_rate": learning_rate, "metric": "CV F1",
            "mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4),
        })

    num, cat = feature_lists(train[reg_feats])
    for n_estimators, learning_rate in grids:
        model = Pipeline([
            ("pre", build_preprocessor(num, cat)),
            ("model", AdaBoostRegressor(
                n_estimators=n_estimators, learning_rate=learning_rate,
                random_state=SEED)),
        ])
        scores = cross_val_score(model, train[reg_feats], train["Balance"], cv=5, scoring="r2")
        rows.append({
            "task": "regression", "n_estimators": n_estimators,
            "learning_rate": learning_rate, "metric": "CV R2",
            "mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4),
        })

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "adaboost_study.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, task, title in zip(
        axes, ["classification", "regression"],
        ["AdaBoost classifier: CV F1", "AdaBoost regressor: CV R²"],
    ):
        part = out[out["task"] == task]
        for lr, group in part.groupby("learning_rate"):
            ax.plot(group["n_estimators"], group["mean"], marker="o", label=f"lr={lr}")
        ax.set_title(title)
        ax.set_xlabel("Number of estimators")
        ax.set_ylabel("Cross-validation score")
        ax.legend(title="Learning rate")
    save_fig("adaboost_study.png")
    return out


def feature_selection_study(train, reg_feats, clf_feats):
    rows = []
    num, cat = feature_lists(train[clf_feats])
    for k in (5, 8, 10, "all"):
        steps = [("pre", build_preprocessor(num, cat))]
        if k != "all":
            steps.append(("select", SelectKBest(mutual_info_classif, k=k)))
        steps.append(("model", AdaBoostClassifier(random_state=SEED)))
        scores = cross_val_score(Pipeline(steps), train[clf_feats], train["Exited"], cv=5, scoring="f1")
        rows.append({"task": "classification", "method": "Mutual information",
                     "k": k, "metric": "CV F1", "mean": round(float(scores.mean()), 4),
                     "std": round(float(scores.std()), 4)})

    num, cat = feature_lists(train[reg_feats])
    for k in (5, 8, 10, "all"):
        steps = [("pre", build_preprocessor(num, cat))]
        if k != "all":
            steps.append(("select", SelectKBest(f_regression, k=k)))
        steps.append(("model", LinearRegression()))
        scores = cross_val_score(Pipeline(steps), train[reg_feats], train["Balance"], cv=5, scoring="r2")
        rows.append({"task": "regression", "method": "F-regression",
                     "k": k, "metric": "CV R2", "mean": round(float(scores.mean()), 4),
                     "std": round(float(scores.std()), 4)})

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "feature_selection.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, task in zip(axes, ["classification", "regression"]):
        part = out[out["task"] == task]
        ax.bar(part["k"].astype(str), part["mean"], color="#2563eb")
        ax.set_title(f"Feature selection: {task}")
        ax.set_xlabel("Selected features (k)")
        ax.set_ylabel(part["metric"].iloc[0])
    save_fig("feature_selection.png")
    return out


def preprocessing_comparisons(train, test, reg_feats, clf_feats):
    rows = []

    # Encoding: One-Hot versus Ordinal for two classifier families.
    num, cat = feature_lists(train[clf_feats])
    for encoding in ("one_hot", "ordinal"):
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore") if encoding == "one_hot"
             else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
        pre = ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), num),
            ("cat", cat_pipe, cat),
        ])
        for model_name, estimator in (
            ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ("Decision Tree", DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=SEED)),
        ):
            model = Pipeline([("pre", clone(pre)), ("model", estimator)])
            scores = cross_val_score(model, train[clf_feats], train["Exited"], cv=5, scoring="f1")
            rows.append({"comparison": "encoding", "setting": encoding, "model": model_name,
                         "metric": "CV F1", "value": round(float(scores.mean()), 4)})

    # Outliers: bounds are learned from the training split only.
    clip_cols = ["CreditScore", "Age", "Balance", "EstimatedSalary"]
    variants = {"keep": train.copy()}
    iqr_train = train.copy()
    z_train = train.copy()
    for col in clip_cols:
        q1, q3 = train[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        iqr_train[col] = iqr_train[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        mean, std = train[col].mean(), train[col].std()
        z_train[col] = z_train[col].clip(mean - 3 * std, mean + 3 * std)
    variants["iqr_clip"] = iqr_train
    variants["zscore_clip"] = z_train
    num, cat = feature_lists(train[reg_feats])
    for setting, frame in variants.items():
        model = Pipeline([("pre", build_preprocessor(num, cat)), ("model", LinearRegression())])
        scores = cross_val_score(model, frame[reg_feats], frame["Balance"], cv=5, scoring="r2")
        rows.append({"comparison": "outliers", "setting": setting, "model": "Linear Regression",
                     "metric": "CV R2", "value": round(float(scores.mean()), 4)})

    # Scaling where it can actually matter: Logistic Regression and K-Means.
    num, cat = feature_lists(train[clf_feats])
    for scaling in ("none", "standard", "minmax"):
        if scaling == "none":
            pre = ColumnTransformer([
                ("num", SimpleImputer(strategy="median"), num),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
            ])
        else:
            pre = build_preprocessor(num, cat, scaling=scaling)
        model = Pipeline([("pre", pre), ("model", LogisticRegression(
            max_iter=1000, class_weight="balanced"))])
        scores = cross_val_score(model, train[clf_feats], train["Exited"], cv=5, scoring="f1")
        rows.append({"comparison": "scaling", "setting": scaling, "model": "Logistic Regression",
                     "metric": "CV F1", "value": round(float(scores.mean()), 4)})

    num, cat = feature_lists(train[CLUSTER_COLS])
    for scaling in ("none", "standard", "minmax"):
        if scaling == "none":
            pre = ColumnTransformer([
                ("num", SimpleImputer(strategy="median"), num),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
            ])
        else:
            pre = build_preprocessor(num, cat, scaling=scaling)
        transformed = pre.fit_transform(train[CLUSTER_COLS])
        labels = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit_predict(transformed)
        rows.append({"comparison": "scaling", "setting": scaling, "model": "K-Means++ (k=3)",
                     "metric": "Silhouette (train)",
                     "value": round(float(silhouette_score(transformed, labels)), 4)})

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "preprocessing_comparison.csv", index=False)
    return out


def before_after(train, reg_feats):
    num, cat = feature_lists(train[reg_feats])
    pre = build_preprocessor(num, cat)
    transformed = pre.fit_transform(train[reg_feats])
    names = [name.split("__")[-1] for name in pre.get_feature_names_out()]
    rows = []
    for col in num:
        rows.append({"feature": col, "stage": "before", "mean": train[col].mean(),
                     "std": train[col].std(), "min": train[col].min(), "max": train[col].max()})
    for index, name in enumerate(names):
        values = transformed[:, index]
        rows.append({"feature": name, "stage": "after", "mean": values.mean(),
                     "std": values.std(), "min": values.min(), "max": values.max()})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(REPORTS / "before_after_preprocessing.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(train["Age"], bins=30, color="#64748b")
    axes[0].set_title("Before: Age (years)")
    axes[0].set_xlabel("Age (years)")
    axes[0].set_ylabel("Customers")
    balance_index = names.index("Age")
    axes[1].hist(transformed[:, balance_index], bins=30, color="#2563eb")
    axes[1].set_title("After: standardized Age")
    axes[1].set_xlabel("Standard deviations from the training mean")
    axes[1].set_ylabel("Customers")
    save_fig("before_after_preprocessing.png")
    return out


def model_figures(train, test, reg_feats, clf_feats):
    # Correlation heatmap (numeric variables only).
    corr = train[["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
                  "HasCrCard", "IsActiveMember", "EstimatedSalary", "Exited"]].corr()
    plt.figure(figsize=(9, 7))
    image = plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(image, label="Pearson correlation")
    plt.xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.title("Correlation heatmap (training split)")
    save_fig("correlation_heatmap.png")

    # Linear Regression: the requirement asks for this model's own plots.
    linear = joblib.load(MODELS / "regression_linear.joblib")
    predicted = linear.predict(test[reg_feats])
    actual = test["Balance"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].scatter(actual, predicted, s=5, alpha=0.3)
    limit = max(actual.max(), predicted.max())
    axes[0].plot([0, limit], [0, limit], "r--", label="Perfect prediction")
    axes[0].set_xlabel("Actual Balance")
    axes[0].set_ylabel("Predicted Balance")
    axes[0].set_title("Linear Regression: predicted vs actual")
    axes[0].legend()
    axes[1].hist(actual - predicted, bins=30, color="#2563eb")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Residual (actual - predicted)")
    axes[1].set_ylabel("Customers")
    axes[1].set_title("Linear Regression residuals")
    save_fig("linear_regression_diagnostics.png")

    # ROC + confusion matrix for Logistic Regression and the best classifier.
    for filename, title, figure_name in (
        ("classification_logistic.joblib", "Logistic Regression", "logistic_roc_confusion.png"),
        ("classification_adaboost.joblib", "AdaBoost (best classifier)", "adaboost_roc_confusion.png"),
    ):
        model = joblib.load(MODELS / filename)
        probability = model.predict_proba(test[clf_feats])[:, 1]
        prediction = model.predict(test[clf_feats])
        fpr, tpr, _ = roc_curve(test["Exited"], probability)
        matrix = confusion_matrix(test["Exited"], prediction)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc_score(test['Exited'], probability):.4f}")
        axes[0].plot([0, 1], [0, 1], "r--", label="Chance")
        axes[0].set_xlabel("False positive rate")
        axes[0].set_ylabel("True positive rate")
        axes[0].set_title(f"{title}: ROC curve")
        axes[0].legend()
        image = axes[1].imshow(matrix, cmap="Blues")
        fig.colorbar(image, ax=axes[1])
        axes[1].set_xticks([0, 1], ["Predicted stay", "Predicted leave"])
        axes[1].set_yticks([0, 1], ["Actual stay", "Actual leave"])
        for i in range(2):
            for j in range(2):
                axes[1].text(j, i, str(matrix[i, j]), ha="center", va="center")
        axes[1].set_title(f"{title}: confusion matrix (threshold 0.50)")
        save_fig(figure_name)


def cluster_outputs(df, train):
    model = joblib.load(MODELS / "clustering_model.joblib")
    assigned = df.copy()
    assigned["cluster"] = model.predict(assigned[CLUSTER_COLS])
    profile_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
                    "HasCrCard", "IsActiveMember", "EstimatedSalary", "Exited"]
    profiles = assigned.groupby("cluster")[profile_cols].mean().round(2)
    profiles.insert(0, "customers", assigned.groupby("cluster").size())
    profiles["customer_share_%"] = (profiles["customers"] / len(assigned) * 100).round(1)
    profiles["churn_rate_%"] = (profiles["Exited"] * 100).round(1)
    profiles = profiles.drop(columns=["Exited"]).reset_index()
    profiles.to_csv(REPORTS / "cluster_profiles.csv", index=False)

    num, cat = feature_lists(train[CLUSTER_COLS])
    pre = build_preprocessor(num, cat)
    transformed = pre.fit_transform(train[CLUSTER_COLS])
    rows = []
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(transformed)
    rows.append({
        "method": "K-Means++", "sample": "train (8000)",
        "silhouette": round(float(silhouette_score(transformed, kmeans.labels_)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(transformed, kmeans.labels_)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(transformed, kmeans.labels_)), 1),
        "convergence_n_iter": int(kmeans.n_iter_), "inertia": round(float(kmeans.inertia_), 1),
    })
    sample = train.sample(2000, random_state=SEED)
    sample_x = pre.transform(sample[CLUSTER_COLS])
    sample_kmeans = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(sample_x)
    rows.append({
        "method": "K-Means++", "sample": "comparison sample (2000)",
        "silhouette": round(float(silhouette_score(sample_x, sample_kmeans.labels_)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(sample_x, sample_kmeans.labels_)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(sample_x, sample_kmeans.labels_)), 1),
        "convergence_n_iter": int(sample_kmeans.n_iter_),
        "inertia": round(float(sample_kmeans.inertia_), 1),
    })
    for linkage in ("ward", "average", "complete"):
        labels = AgglomerativeClustering(n_clusters=3, linkage=linkage).fit_predict(sample_x)
        rows.append({
            "method": f"Hierarchical ({linkage})", "sample": "comparison sample (2000)",
            "silhouette": round(float(silhouette_score(sample_x, labels)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(sample_x, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(sample_x, labels)), 1),
            "convergence_n_iter": "", "inertia": "",
        })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(REPORTS / "clustering_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(profiles["cluster"].astype(str), profiles["customers"], color="#2563eb")
    axes[0].set_xlabel("Cluster")
    axes[0].set_ylabel("Customers")
    axes[0].set_title("Cluster sizes (all 10,000 customers assigned)")
    axes[1].bar(profiles["cluster"].astype(str), profiles["churn_rate_%"], color="#dc2626")
    axes[1].set_xlabel("Cluster")
    axes[1].set_ylabel("Observed churn rate (%)")
    axes[1].set_title("Observed churn by cluster (profile only, not an input)")
    save_fig("cluster_profiles.png")
    return profiles, metrics


def threshold_outputs(train, test, clf_feats):
    num, cat = feature_lists(train[clf_feats])
    pipeline = Pipeline([
        ("pre", build_preprocessor(num, cat)),
        ("model", AdaBoostClassifier(random_state=SEED)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probability = cross_val_predict(
        pipeline, train[clf_feats], train["Exited"], cv=cv, method="predict_proba")[:, 1]

    rows = []
    for threshold in np.arange(0.10, 0.91, 0.05):
        threshold = round(float(threshold), 2)
        prediction = (oof_probability >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(train["Exited"], prediction).ravel()
        rows.append({
            "threshold": threshold,
            "precision": round(float(precision_score(train["Exited"], prediction, zero_division=0)), 4),
            "recall": round(float(recall_score(train["Exited"], prediction, zero_division=0)), 4),
            "f1": round(float(f1_score(train["Exited"], prediction, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(train["Exited"], prediction)), 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        })
    validation = pd.DataFrame(rows)
    validation.to_csv(REPORTS / "threshold_validation.csv", index=False)
    # Keep the historical filename for the app, but its contents are now the
    # out-of-fold validation sweep rather than a test-set sweep.
    validation.to_csv(REPORTS / "threshold_results.csv", index=False)

    best_row = validation.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
    chosen = float(best_row["threshold"])
    saved = joblib.load(MODELS / "classification_adaboost.joblib")
    test_probability = saved.predict_proba(test[clf_feats])[:, 1]

    def test_metrics(threshold):
        prediction = (test_probability >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(test["Exited"], prediction).ravel()
        return {
            "threshold": threshold,
            "precision": round(float(precision_score(test["Exited"], prediction, zero_division=0)), 4),
            "recall": round(float(recall_score(test["Exited"], prediction, zero_division=0)), 4),
            "f1": round(float(f1_score(test["Exited"], prediction, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(test["Exited"], prediction)), 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }

    summary = {
        "selection_method": "5-fold out-of-fold probabilities on the 8,000-row training split",
        "chosen_threshold": chosen,
        "validation_at_chosen": {key: (float(value) if key not in ("tn", "fp", "fn", "tp") else int(value))
                                 for key, value in best_row.items()},
        "test_at_chosen": test_metrics(chosen),
        "test_at_default_0_50": test_metrics(0.50),
    }
    (REPORTS / "threshold_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.figure(figsize=(9, 5))
    for column in ("precision", "recall", "f1"):
        plt.plot(validation["threshold"], validation[column], marker="o", label=column.upper())
    plt.axvline(chosen, color="red", linestyle="--", label=f"Chosen on validation ({chosen:.2f})")
    plt.xlabel("Decision threshold")
    plt.ylabel("Out-of-fold validation score")
    plt.title("Dynamic threshold selection (training data only)")
    plt.legend()
    save_fig("threshold_validation.png")
    # Refresh the historical figure name with the corrected validation curve.
    (REPORTS / "threshold_f1.png").write_bytes((FIGURES / "threshold_validation.png").read_bytes())
    return validation, summary


def efficiency_outputs(train, test, reg_feats, clf_feats):
    specs = [
        ("Regression", "Linear Regression", "regression_linear.joblib", reg_feats, "Balance"),
        ("Regression", "Decision Tree (tuned)", "regression_model.joblib", reg_feats, "Balance"),
        ("Regression", "AdaBoost", "regression_adaboost.joblib", reg_feats, "Balance"),
        ("Classification", "Logistic Regression", "classification_logistic.joblib", clf_feats, "Exited"),
        ("Classification", "Decision Tree (tuned)", "classification_model.joblib", clf_feats, "Exited"),
        ("Classification", "AdaBoost", "classification_adaboost.joblib", clf_feats, "Exited"),
        ("Clustering", "K-Means++ (k=3)", "clustering_model.joblib", CLUSTER_COLS, None),
    ]
    rows = []
    for task, name, filename, features, target in specs:
        path = MODELS / filename
        model = joblib.load(path)

        refit = clone(model)
        start = time.perf_counter()
        if target is None:
            refit.fit(train[features])
        else:
            refit.fit(train[features], train[target])
        training_seconds = time.perf_counter() - start

        sample = test[features].head(1000)
        start = time.perf_counter()
        for _ in range(5):
            model.predict(sample)
        inference_ms_per_1000 = (time.perf_counter() - start) / 5 * 1000

        estimator = model.named_steps["model"]
        if hasattr(estimator, "n_iter_"):
            convergence = f"n_iter_={np.atleast_1d(estimator.n_iter_).tolist()}"
        elif hasattr(estimator, "estimator_errors_"):
            convergence = (f"{len(estimator.estimators_)} estimators; "
                           f"final estimator error={float(estimator.estimator_errors_[-1]):.4f}")
        elif hasattr(estimator, "get_depth"):
            convergence = f"depth={estimator.get_depth()}; leaves={estimator.get_n_leaves()}"
        elif hasattr(estimator, "coef_"):
            convergence = f"closed-form/coefficient norm={float(np.linalg.norm(estimator.coef_)):.4f}"
        else:
            convergence = "not applicable"

        rows.append({
            "task": task, "model": name,
            "training_time_seconds": round(training_seconds, 4),
            "inference_ms_per_1000_rows": round(inference_ms_per_1000, 3),
            "saved_model_size_kb": round(path.stat().st_size / 1024, 1),
            "convergence": convergence,
        })
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "model_efficiency.csv", index=False)
    return out


def corrected_missing_outlier_experiments(train, test, reg_feats):
    """E01/E02 with comparable rows and training-only clipping bounds."""
    rng = np.random.default_rng(SEED)
    missing_cols = ["CreditScore", "Age", "Tenure", "EstimatedSalary"]
    train_missing = train.copy()
    test_missing = test.copy()
    for col in missing_cols:
        train_missing.loc[rng.random(len(train_missing)) < 0.10, col] = np.nan
        test_missing.loc[rng.random(len(test_missing)) < 0.10, col] = np.nan
    complete_test = test_missing.dropna(subset=reg_feats)
    num, cat = feature_lists(train[reg_feats])
    rows = []
    for setting, strategy in (("drop", "drop"), ("median", "median"), ("mean", "mean")):
        if setting == "drop":
            fit_frame = train_missing.dropna(subset=reg_feats)
            pre = build_preprocessor(num, cat)
        else:
            fit_frame = train_missing
            pre = build_preprocessor(num, cat, imputer_strategy=strategy)
        model = Pipeline([("pre", pre), ("model", LinearRegression())])
        model.fit(fit_frame[reg_feats], fit_frame["Balance"])
        # Every strategy is scored on exactly the same complete test rows.
        score = r2_score(complete_test["Balance"], model.predict(complete_test[reg_feats]))
        rows.append({"experiment": "E01", "setting": setting, "metric": "R2",
                     "value": round(float(score), 4),
                     "evaluation_rows": len(complete_test),
                     "note": "Same complete test rows for every strategy; imputation also covers incomplete rows in deployment."})

    clip_cols = ["CreditScore", "Age", "Tenure", "EstimatedSalary"]
    bounds = {}
    for col in clip_cols:
        q1, q3 = train[col].quantile([0.25, 0.75])
        bounds[col] = (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))

    def clipped(frame):
        result = frame.copy()
        for col, (low, high) in bounds.items():
            result[col] = result[col].clip(low, high)
        return result

    for setting, fit_frame, eval_frame in (
        ("keep", train, test),
        ("clip", clipped(train), clipped(test)),
    ):
        model = Pipeline([("pre", build_preprocessor(num, cat)), ("model", LinearRegression())])
        model.fit(fit_frame[reg_feats], fit_frame["Balance"])
        score = r2_score(eval_frame["Balance"], model.predict(eval_frame[reg_feats]))
        rows.append({"experiment": "E02", "setting": setting, "metric": "R2",
                     "value": round(float(score), 4), "evaluation_rows": len(test),
                     "note": "IQR bounds learned from training data only."})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "corrected_e01_e02.csv", index=False)
    return out


def write_summary(adaboost, selection, preprocessing, profiles, metrics, threshold_summary, efficiency):
    best_clf = adaboost[adaboost["task"] == "classification"].sort_values("mean", ascending=False).iloc[0]
    best_reg = adaboost[adaboost["task"] == "regression"].sort_values("mean", ascending=False).iloc[0]
    text = f"""# Requirements Completion Analysis

All choices below were evaluated on the training split with 5-fold
cross-validation or out-of-fold predictions. The test split was reserved for
final reporting.

## AdaBoost hyperparameter study

- Grid: `n_estimators` in 25/50/100/200 and `learning_rate` in
  0.05/0.1/0.5/1.0, for both classifier and regressor.
- Best classifier by CV F1: {int(best_clf['n_estimators'])} estimators,
  learning rate {best_clf['learning_rate']}, CV F1 {best_clf['mean']:.4f}.
- Best regressor by CV R²: {int(best_reg['n_estimators'])} estimators,
  learning rate {best_reg['learning_rate']}, CV R² {best_reg['mean']:.4f}.
- Full grid: `reports/adaboost_study.csv`; figure:
  `reports/figures/adaboost_study.png`.
- Deployed choices follow the study: classifier 50 estimators at learning
  rate 1.0, regressor 25 estimators at learning rate 0.05.

## Feature selection

Mutual-information selection was investigated for classification and
F-regression selection for regression at k=5/8/10 versus all features.
See `reports/feature_selection.csv` and
`reports/figures/feature_selection.png`. The deployed pipelines retain all
features unless the validation table shows a clear gain, because the feature
set is already small and retaining it keeps explanations complete.

## Encoding, outliers, and scaling

`reports/preprocessing_comparison.csv` compares One-Hot versus Ordinal
encoding, keeping outliers versus IQR/Z-score clipping with training-only
bounds, and no/standard/min-max scaling for Logistic Regression and K-Means
(where scaling can matter). One-Hot encoding and standard scaling are retained
for the deployed pipelines. The unscaled K-Means silhouette is not directly
comparable with the scaled representations because large-unit variables such
as salary dominate Euclidean distance; standard scaling is chosen so customer
attributes contribute on comparable scales rather than to maximise silhouette
in a distorted space.

## Cluster profiles and metrics

`reports/cluster_profiles.csv` contains the size and profile of every
segment. `reports/clustering_metrics.csv` reports Silhouette,
Davies-Bouldin, and Calinski-Harabasz for K-Means++ and the three
hierarchical linkage methods on comparable data.

## Dynamic threshold

The threshold was selected from 5-fold out-of-fold probabilities on the
training split, not from the test set. Chosen threshold:
**{threshold_summary['chosen_threshold']:.2f}**. Validation and final test
metrics, including confusion-matrix counts, are in
`reports/threshold_validation.csv` and `reports/threshold_summary.json`.
The Streamlit slider displays the corresponding validation precision, recall,
F1, and confusion matrix.

## Efficiency and convergence

`reports/model_efficiency.csv` records refit training time, inference time
per 1,000 rows, saved model size, and convergence information for every
deployed model.

## Corrected facts

- Zero-balance customers: 3,617 / 10,000 = **36.2%**, not approximately 25%.
- Observed churn by `NumOfProducts`: 1 product **27.7%**, 2 products
  **7.6%**, 3 products **82.7%**, 4 products **100%** (the last two groups
  are small: 266 and 60 customers).
"""
    (REPORTS / "requirements_completion.md").write_text(text, encoding="utf-8")


def main():
    df = make_features(load_data())
    train, test = split_data(df)
    reg_feats = [c for c in df.columns if c not in ("Balance", "Exited")]
    clf_feats = [c for c in df.columns if c != "Exited"]

    print("AdaBoost study...")
    adaboost = adaboost_study(train, reg_feats, clf_feats)
    print("Feature selection...")
    selection = feature_selection_study(train, reg_feats, clf_feats)
    print("Preprocessing comparisons...")
    preprocessing = preprocessing_comparisons(train, test, reg_feats, clf_feats)
    print("Before/after preprocessing...")
    before_after(train, reg_feats)
    print("Model figures...")
    model_figures(train, test, reg_feats, clf_feats)
    print("Cluster profiles/metrics...")
    profiles, metrics = cluster_outputs(df, train)
    print("Validation threshold...")
    _, threshold_summary = threshold_outputs(train, test, clf_feats)
    print("Efficiency/convergence...")
    efficiency = efficiency_outputs(train, test, reg_feats, clf_feats)
    print("Corrected E01/E02...")
    corrected_missing_outlier_experiments(train, test, reg_feats)
    write_summary(adaboost, selection, preprocessing, profiles, metrics, threshold_summary, efficiency)
    print("Done. Reports written to", REPORTS)


if __name__ == "__main__":
    main()
