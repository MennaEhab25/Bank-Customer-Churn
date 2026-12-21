# Requirements Completion Analysis

All choices below were evaluated on the training split with 5-fold
cross-validation or out-of-fold predictions. The test split was reserved for
final reporting.

## AdaBoost hyperparameter study

- Grid: `n_estimators` in 25/50/100/200 and `learning_rate` in
  0.05/0.1/0.5/1.0, for both classifier and regressor.
- Best classifier by CV F1: 50 estimators,
  learning rate 1.0, CV F1 0.5562.
- Best regressor by CV R²: 25 estimators,
  learning rate 0.05, CV R² 0.3174.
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
**0.45**. Validation and final test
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
