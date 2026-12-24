# Movie Revenue Prediction

Machine Learning Course — Fall 2026  
Faculty of Computers and Information  
Helwan National University

## Project Overview

This project applies supervised machine learning regression techniques to predict movie revenue using production characteristics, release timing, genres, and market information.

The objective is to estimate movie revenue using information available before release while minimizing data leakage.

## Dataset

The project integrates three datasets:

- movies_metadata.csv
- credits.csv
- keywords.csv

After data cleaning and integration, the final dataset contains 7,397 movies.

## Project Workflow

1. Data acquisition and integration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering and selection
5. Chronological cross-validation
6. Regression model training
7. Hyperparameter tuning using GridSearchCV
8. Model evaluation and comparison
9. Model export and desktop GUI

## Machine Learning Models

- Simple Linear Regression
- Multiple Linear Regression
- Decision Tree Regression
- Random Forest Regression
- Support Vector Regression (SVR)
- XGBoost Regression

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## Feature Engineering

The project uses 26 engineered numerical features, including:

- Production budget and runtime
- Logarithmic budget transformation
- Missing-value indicators
- Cyclical release month encoding
- Genre multi-hot encoding
- Genre interaction features
- Production and market characteristics

## Desktop Application

The project includes a desktop GUI developed using CustomTkinter.

The application loads the exported regression model and predicts movie revenue based on user-provided movie characteristics without requiring model retraining.

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook
- CustomTkinter

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Notebook

```bash
jupyter notebook
```

Open the final project notebook and execute its cells in order.

## Running the Desktop Application

```bash
python app.py
```

Ensure that the exported movie_revenue_model.joblib file is available.

## Team Responsibilities

| Member | Responsibility |
|--------|----------------|
| Member 1 — Team Leader | Data acquisition, cleaning, integration and EDA |
| Member 2 | Feature engineering and preprocessing |
| Member 3 | Linear Regression and Support Vector Regression |
| Member 4 | Decision Tree, Random Forest and XGBoost |
| Member 5 | Hyperparameter tuning, evaluation and model export |

## Limitations

- Financial values are not adjusted for inflation.
- Some movie characteristics are unavailable or missing.
- Movie revenue is influenced by external factors not represented in the dataset.
- Predictions are estimates rather than guaranteed financial outcomes.

## Academic Purpose

This project was developed as part of the Machine Learning course at Helwan National University.
