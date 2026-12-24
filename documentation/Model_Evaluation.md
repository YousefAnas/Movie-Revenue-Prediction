# Member 5 — Hyperparameter Tuning, Evaluation and Export

Notebook sections: 10 and 17–19.

## Tuning and selection
The shared `evaluate()` function compares baseline configurations and uses GridSearchCV for Decision Tree, Random Forest, SVR and XGBoost. Negative RMSE is used as the search score because scikit-learn maximizes scores. The lowest mean validation RMSE determines the preferred configuration and final model.

## Evaluation
The separate test period contains 1,667 films. R² compares squared prediction errors against predicting the period mean; MSE measures average squared error; RMSE restores the original revenue units; MAE measures average absolute error. Negative predictions are clipped to zero before scoring. Raw negative counts are retained for diagnostics.

## Results and export
Multiple Linear Regression was selected with mean validation RMSE of $97.04 million. The notebook compares model results, plots actual versus predicted revenue and examines residuals (actual minus predicted). The final fitted model, feature names and demonstration inputs are exported to `movie_revenue_model.joblib`. The standalone replay cell loads the bundle and predicts without retraining.

## Limitations
The test period was previously reviewed, financial values are nominal, and marketing expenditure and other external factors are unavailable. Predictions are estimates, not guaranteed outcomes.
