"""
Sales Prediction Machine Learning Pipeline
Provides data loading, preprocessing, model training (via statsmodels and scikit-learn),
evaluation, and prediction utilities.
"""

import os
import pickle
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from typing import Tuple, Dict, Any, List

def load_data(filepath: str) -> pd.DataFrame:
    """Loads the advertising dataset from the specified CSV file path."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    return pd.read_csv(filepath)

def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """Returns the percentage of missing values per column."""
    return df.isnull().sum() * 100 / df.shape[0]

def split_dataset(
    df: pd.DataFrame, 
    predictor_cols: List[str], 
    target_col: str, 
    train_size: float = 0.7, 
    random_state: int = 100
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Splits the dataset into training and testing sets."""
    X = df[predictor_cols]
    y = df[target_col]
    
    # If a single predictor is passed as a string, make sure it is a DataFrame for train_test_split consistency
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, test_size=round(1 - train_size, 4), random_state=random_state
    )
    return X_train, X_test, y_train, y_test

def train_statsmodels_ols(X_train: pd.DataFrame, y_train: pd.Series) -> sm.regression.linear_model.RegressionResultsWrapper:
    """Fits an Ordinary Least Squares (OLS) regression line using statsmodels, adding a constant."""
    X_train_sm = sm.add_constant(X_train)
    model = sm.OLS(y_train, X_train_sm)
    results = model.fit()
    return results

def train_sklearn_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """Fits a linear regression model using scikit-learn."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def evaluate_predictions(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    """Calculates evaluation metrics (RMSE, R-squared)."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {
        "RMSE": rmse,
        "R2": r2
    }

def run_prediction(model: Any, X_input: pd.DataFrame, is_statsmodels: bool = False) -> np.ndarray:
    """Runs predictions on new inputs using the provided model."""
    if is_statsmodels:
        X_input_sm = sm.add_constant(X_input, has_constant='add')
        return model.predict(X_input_sm)
    else:
        return model.predict(X_input)

def main():
    """Runs a demonstration simple linear regression of Sales vs TV budget."""
    print("==================================================")
    print("SALES PREDICTION USING SIMPLE LINEAR REGRESSION (TV)")
    print("==================================================")
    
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "advertising.csv")
    
    # Load and inspect data
    print(f"Loading data from: {data_path}")
    try:
        df = load_data(data_path)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        # Fallback to Downloads directory
        fallback_path = r"C:\Users\Alance Tanwar\Downloads\advertising.csv"
        print(f"Attempting fallback to: {fallback_path}")
        df = load_data(fallback_path)
        
    print(f"Dataset shape: {df.shape}")
    print("\nDataset Info:")
    df.info()
    
    print("\nMissing Value Percentages:")
    print(check_missing_values(df))
    
    # Split
    X_train, X_test, y_train, y_test = split_dataset(df, ["TV"], "Sales", train_size=0.7, random_state=100)
    
    # Train using statsmodels
    print("\nTraining statsmodels OLS model...")
    lr_sm = train_statsmodels_ols(X_train, y_train)
    print("\nStatsmodels Parameters:")
    print(lr_sm.params)
    print("\nStatsmodels OLS Summary:")
    print(lr_sm.summary())
    
    # Predict on test set
    X_test_sm = sm.add_constant(X_test)
    y_test_pred_sm = lr_sm.predict(X_test_sm)
    
    metrics_sm = evaluate_predictions(y_test, y_test_pred_sm)
    print(f"\nStatsmodels Test RMSE: {metrics_sm['RMSE']:.4f}")
    print(f"Statsmodels Test R-squared: {metrics_sm['R2']:.4f}")
    
    # Train using scikit-learn
    print("\nTraining scikit-learn Linear Regression model...")
    lr_sk = train_sklearn_regression(X_train, y_train)
    print(f"Sklearn Coefficient: {lr_sk.coef_[0]:.4f}")
    print(f"Sklearn Intercept: {lr_sk.intercept_:.4f}")
    
    y_test_pred_sk = lr_sk.predict(X_test)
    metrics_sk = evaluate_predictions(y_test, y_test_pred_sk)
    print(f"Sklearn Test RMSE: {metrics_sk['RMSE']:.4f}")
    print(f"Sklearn Test R-squared: {metrics_sk['R2']:.4f}")
    
    # Save the models for Streamlit usage
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    
    with open(os.path.join(models_dir, "model_sm.pkl"), "wb") as f:
        pickle.dump(lr_sm, f)
    with open(os.path.join(models_dir, "model_sk.pkl"), "wb") as f:
        pickle.dump(lr_sk, f)
    print(f"\nModels successfully saved in {models_dir}")

if __name__ == "__main__":
    main()
