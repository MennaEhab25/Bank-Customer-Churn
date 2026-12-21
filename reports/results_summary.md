# Results Summary — Bank Customer Churn

**Dataset:** Kaggle Bank Customer Churn Modelling Dataset, `data/Churn_Modelling.csv` — 10,000 rows, 14 columns.
No missing values, 0 duplicates. RowNumber, CustomerId and Surname are IDs and were dropped.
**Split:** stratified random — train 8,000 rows, test 2,000 rows (20%), seed 42, 5-fold CV on train.
No dates exist in this dataset, so the split is stratified random, not time-aware.

## Final test results (from `src/train.py`, real numbers)

| Task | Best model | Result |
|---|---|---|
| Regression (predict `Balance`) | AdaBoost, tuned (25 estimators, lr=0.05) | R² 0.3245, RMSE 51,595.93, MAE 42,459.69 (Decision Tree has best MAE 41,291.34) |
| Classification (predict `Exited`) | AdaBoost (50 trees) | Accuracy 0.86, F1 0.5679, ROC-AUC 0.8481 |
| Clustering (customer segments) | K-Means++, k=3 | Silhouette 0.133 (train), 0.1316 (test) |

Other models on the same test set (notebook 03):
- Regression: Linear Regression R² 0.2495, RMSE 54,384.53; AdaBoost R² 0.3245, RMSE 51,595.93.
- Classification: Logistic Regression Accuracy 0.725, F1 0.5167, ROC-AUC 0.7906;
  Decision Tree Accuracy 0.8345, F1 0.5358, ROC-AUC 0.7946.

## Experiment highlights (E01–E09, full table in `reports/experiments.csv`)

- **E01 missing values (injected 10% MCAR):** drop R² 0.2419, median 0.2425, mean 0.2425 — imputation beats dropping.
- **E02 outliers:** IQR clipping changes nothing (R² 0.2495 vs 0.2496) — keep the valid extremes.
- **E03 scaling:** no effect on Linear Regression R² (0.2495 for none/standard/min-max) — expected, it is scale-invariant.
- **E04 features:** no gain here (original R² 0.2494, engineered R² 0.2495) — honest result, the two new features add almost nothing for Balance.
- **E05 PCA:** hurts a lot (R² 0.1385 vs 0.2495) — do not use PCA here.
- **E06 tuning:** unpruned tree R² -0.3448 (overfits badly) → tuned tree R² 0.3233.
- **E07 ensemble:** AdaBoost beats a single tree for classification (F1 0.5679 vs 0.5327) and is effectively tied for regression (R² 0.3245 vs 0.3254 for a depth-5 tree).
- **E08 init:** K-Means++ has lower mean inertia (52,555 vs 53,402) than random init over 10 runs.
- **E09 clustering:** K-Means++ silhouette 0.1312 vs Hierarchical (ward) 0.1277 on the same 2,000-row sample.

## Clustering honesty note

Silhouette is low (around 0.13): the customer groups overlap a lot, so the
clusters describe broad patterns, not sharp segments. Cluster 1 has the
highest observed churn rate (27.0%) versus 13.0% in cluster 0 when all customers are assigned.

## Limitations (say these in the discussion)

1. Balance regression is weak (best R² 0.32): 36.2% of customers (3,617 of 10,000) have a
   zero balance, and balance is not strongly determined by age, tenure or
   products. This is a property of the data, not of the models.
2. The data has no natural missing values and no dates: E01 uses injected
   missing values (clearly labelled), and the split is stratified random.
3. The dataset has exactly 10,000 rows, the minimum required.
4. Churn is imbalanced (20% left), so accuracy alone is misleading — see F1 and ROC-AUC.
5. Clustering groups overlap; silhouette ≈ 0.13 means the groups are soft, not sharp.

## What to say in the discussion (one minute)

"We predicted whether a bank customer will leave. AdaBoost classifies churn
with 86% accuracy and ROC-AUC 0.85. Predicting the account balance is hard:
the best model, a tuned decision tree, explains only 32% of the variance,
because 36.2% of customers have a zero balance. Tuning mattered most:
an unpruned tree scored R² -0.34 and the tuned tree scored 0.32. We split
stratified so the 20% churn rate stays the same in train and test, and we
never used customer IDs or the targets as clustering inputs."
