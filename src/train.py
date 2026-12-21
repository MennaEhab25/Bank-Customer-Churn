"""Train the final models and save them to models/.

Run once from the project root:
    python src/train.py

It uses the shared helpers in common.py, trains on the train split,
evaluates on the independent test split, and saves the results.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SEED, build_preprocessor, feature_lists, load_data, make_features, split_data
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"
REPORTS = BASE / "reports"
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

CLUSTER_COLS = [
    "CreditScore", "Age", "Tenure", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "EstimatedSalary", "Geography", "Gender",
]


def main():
    df = make_features(load_data())
    train, test = split_data(df)

    # ---------- Regression: predict Balance ----------
    reg_features = [c for c in df.columns if c not in ("Balance", "Exited")]
    num, cat = feature_lists(train[reg_features])
    Xtr, Xte = train[reg_features], test[reg_features]
    ytr, yte = train["Balance"], test["Balance"]

    reg_models = {
        "linear": Pipeline([("pre", build_preprocessor(num, cat)), ("model", LinearRegression())]),
        "tree": Pipeline([("pre", build_preprocessor(num, cat)), ("model", DecisionTreeRegressor(random_state=SEED))]),
        "adaboost": Pipeline([("pre", build_preprocessor(num, cat)), ("model", AdaBoostRegressor(n_estimators=25, learning_rate=0.05, random_state=SEED))]),  # selected by CV study in complete_requirements.py
    }
    # Tune the tree (small grid, 5-fold CV on train only)
    grid = GridSearchCV(
        reg_models["tree"],
        {"model__max_depth": [5, 10, 15], "model__min_samples_leaf": [1, 5]},
        cv=5, scoring="r2",
    )
    t0 = time.time()
    grid.fit(Xtr, ytr)
    reg_models["tree"] = grid.best_estimator_
    print("Best tree params:", grid.best_params_)

    reg_results = {}
    for name, model in reg_models.items():
        if name != "tree":
            model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        reg_results[name] = {
            "MAE": round(float(mean_absolute_error(yte, pred)), 2),
            "MSE": round(float(mean_squared_error(yte, pred)), 2),
            "RMSE": round(float(mean_squared_error(yte, pred) ** 0.5), 2),
            "R2": round(float(r2_score(yte, pred)), 4),
            "CV_R2_mean": round(float(cross_val_score(model, Xtr, ytr, cv=5, scoring="r2").mean()), 4),
        }
        joblib.dump(model, MODELS / f"regression_{'model' if name == 'tree' else name}.joblib")
    print("Regression:", reg_results)

    # ---------- Classification: predict Exited ----------
    clf_features = [c for c in df.columns if c != "Exited"]
    num, cat = feature_lists(train[clf_features])
    Xtr, Xte = train[clf_features], test[clf_features]
    ytr, yte = train["Exited"], test["Exited"]

    clf_models = {
        "logistic": Pipeline([("pre", build_preprocessor(num, cat)), ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "tree": Pipeline([("pre", build_preprocessor(num, cat)), ("model", DecisionTreeClassifier(random_state=SEED))]),
        "adaboost": Pipeline([("pre", build_preprocessor(num, cat)), ("model", AdaBoostClassifier(random_state=SEED))]),
    }
    grid = GridSearchCV(
        clf_models["tree"],
        {"model__max_depth": [5, 10, None], "model__min_samples_leaf": [1, 5]},
        cv=5, scoring="f1",
    )
    grid.fit(Xtr, ytr)
    clf_models["tree"] = grid.best_estimator_
    print("Best classifier tree params:", grid.best_params_)

    clf_results = {}
    for name, model in clf_models.items():
        if name != "tree":
            model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        prob = model.predict_proba(Xte)[:, 1]
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        clf_results[name] = {
            "Accuracy": round(float(accuracy_score(yte, pred)), 4),
            "Precision": round(float(precision_score(yte, pred)), 4),
            "Recall": round(float(recall_score(yte, pred)), 4),
            "F1": round(float(f1_score(yte, pred)), 4),
            "Specificity": round(float(tn / (tn + fp)), 4),
            "ROC_AUC": round(float(roc_auc_score(yte, prob)), 4),
            "CV_F1_mean": round(float(cross_val_score(model, Xtr, ytr, cv=5, scoring="f1").mean()), 4),
        }
        joblib.dump(model, MODELS / f"classification_{'model' if name == 'tree' else name}.joblib")
    print("Classification:", clf_results)

    # ---------- Clustering: customer segments ----------
    # Choose k by silhouette (k = 2..6), then save the best model.
    num, cat = feature_lists(train[CLUSTER_COLS])
    pre = build_preprocessor(num, cat)
    Xtr_c = pre.fit_transform(train[CLUSTER_COLS])
    best_k, best_score, best_model = 2, -1, None
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = km.fit_predict(Xtr_c)
        score = silhouette_score(Xtr_c, labels)
        print(f"k={k} silhouette={score:.4f}")
        if score > best_score:
            best_k, best_score, best_model = k, score, km
    cluster_pipe = Pipeline([("pre", pre), ("model", best_model)])
    joblib.dump(cluster_pipe, MODELS / "clustering_model.joblib")
    Xte_c = cluster_pipe.named_steps["pre"].transform(test[CLUSTER_COLS])
    test_labels = cluster_pipe.named_steps["model"].predict(Xte_c)
    cluster_results = {
        "best_k": best_k,
        "silhouette_train": round(float(best_score), 4),
        "silhouette_test": round(float(silhouette_score(Xte_c, test_labels)), 4),
    }
    print("Clustering:", cluster_results)
    print(f"Training time: {time.time() - t0:.1f}s")

    results = {
        "regression": reg_results,
        "classification": clf_results,
        "clustering": cluster_results,
        "test_rows": int(len(test)),
        "train_rows": int(len(train)),
    }
    (REPORTS / "final_results.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(reg_results).T.to_csv(REPORTS / "regression_results.csv")
    pd.DataFrame(clf_results).T.to_csv(REPORTS / "classification_results.csv")
    pd.DataFrame([cluster_results]).to_csv(REPORTS / "clustering_results.csv", index=False)
    print("Saved models to", MODELS, "and results to", REPORTS)


if __name__ == "__main__":
    main()
