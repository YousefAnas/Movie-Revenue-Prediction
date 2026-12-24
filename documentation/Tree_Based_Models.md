# Member 4 — Tree-Based Regression Models

Notebook sections: 13, 14 and 16.

## Decision Tree
A regression tree splits observations to reduce squared error and predicts the mean target in each leaf. The baseline uses maximum depth 12 and minimum leaf size 5. The grid tests depths 4, 6 and 9 and leaf sizes 8 and 24.

## Random Forest
The forest averages predictions from multiple trees trained on bootstrap samples with random feature selection. The baseline uses 180 trees, max_features=0.8 and min_samples_leaf=3. The grid tests max_features values 0.5 and 0.9 and leaf sizes 1 and 5.

## XGBoost
Gradient boosting builds trees sequentially to reduce the ensemble's objective. The notebook uses squared-error regression and histogram-based tree construction. The grid tests depths 3 and 5, boosting rounds 200 and 300, and learning rates 0.05 and 0.1. The recorded execution uses CPU.

## Recorded validation results
Mean validation RMSE (USD millions): tuned Decision Tree 103.84, tuned Random Forest 97.45, tuned XGBoost 97.64. All models use the shared median-imputation pipeline without standardization and are compared on the same chronological folds.
