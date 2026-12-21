# Experiments E01-E09

| experiment | setting | metric | value |
|---|---|---|---|
| E01 | drop | R2 | 0.2419 |
| E01 | median | R2 | 0.2425 |
| E01 | mean | R2 | 0.2425 |
| E02 | keep | R2 | 0.2495 |
| E02 | clip | R2 | 0.2496 |
| E03 | none | R2 | 0.2495 |
| E03 | standard | R2 | 0.2495 |
| E03 | minmax | R2 | 0.2495 |
| E04 | original | R2 | 0.2494 |
| E04 | engineered | R2 | 0.2495 |
| E05 | without_PCA | R2 | 0.2495 |
| E05 | with_PCA | R2 | 0.1385 |
| E06 | default_tree | R2 | -0.3448 |
| E06 | tuned_tree | R2 | 0.3233 |
| E07_regression | single_tree | R2 | 0.3254 |
| E07_regression | adaboost | R2 | 0.3245 |
| E07_classification | single_tree | F1 | 0.5327 |
| E07_classification | adaboost | F1 | 0.5679 |
| E08 | random_mean_inertia | inertia | 53402.318 |
| E08 | k-means++_mean_inertia | inertia | 52555.2806 |
| E09 | kmeans++ | silhouette | 0.1312 |
| E09 | hierarchical_ward | silhouette | 0.1277 |
| E09 | hierarchical_complete | silhouette | 0.0768 |
| E09 | hierarchical_average | silhouette | 0.1094 |

Seed: 42. Same stratified split in every experiment.