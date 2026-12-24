# Member 3 — Linear Regression and Support Vector Regression

Notebook sections: 11, 12 and 15.

## Simple Linear Regression
The model uses production budget as its only predictor. Ordinary least squares fits an intercept and slope by minimizing squared errors. Missing budgets are imputed using the training median.

## Multiple Linear Regression
The model uses all 26 engineered features, median imputation and standardization. It estimates a linear combination of the input features. The notebook compares its validation errors with the budget-only model. Neither linear model uses a hyperparameter grid.

## Support Vector Regression
The RBF kernel captures nonlinear relationships. Both input features and the target are standardized, with predictions transformed back to the original revenue scale. The search tests C values 5 and 25, epsilon values 0.05 and 0.15, and gamma values `scale` and 0.018. C controls the penalty for errors, epsilon defines the tolerance region, and gamma controls kernel influence.

## Recorded validation results
Mean validation RMSE (USD millions): Simple Linear 97.89, Multiple Linear 97.04, tuned RBF SVR 101.04. The tuned SVR configuration uses C=5, epsilon=0.15 and gamma=0.018. Multiple Linear Regression achieved the lowest validation RMSE among all six model families.
