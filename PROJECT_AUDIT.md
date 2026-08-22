# Project Audit: Tesla Stock Forecasting

## 1. Notebook Structure
- Executive Summary & Problem Statement
- Dataset Load (`data/tesla.csv` not `tsla.csv`, although prompt mentions `tsla.csv`, actual file is `tesla.csv`)
- Exploratory Data Analysis & Financial Time-Series Analysis (Plots of OHLC, Volume, Daily Return, Volatility, Correlation, Moving Averages)
- Feature Engineering
- Target Definition
- Time-Series Splitting
- Baseline Forecasting (Naive Persistence)
- Traditional Machine Learning Models (Random Forest, Gradient Boosting, Linear Regression)
- Teacher-Style LSTM 
- Enhanced LSTM Model (multi-feature)
- GRU Model (multi-feature)
- Hyperparameter Experiments
- Model Comparison
- Walk-Forward Validation
- Error Analysis (Residuals, Absolute Error, Largest Errors)
- Explainability (Permutation Importance)
- Ablation Study
- Final Model Selection & Saving
- Final Test Evaluation

## 2. Models Found
- Naive Baseline 
- Traditional ML: Linear Regression, Random Forest, Gradient Boosting, etc. (Not saved, but trained)
- Teacher-Style LSTM
- Enhanced LSTM (Multi-feature)
- GRU (Multi-feature)
- Selected Final Model (Saved as `tesla_stock_model.keras`)

## 3. Available Artifacts (Saved vs To Be Saved)
- **Currently Saved:** `tesla_stock_model.keras`
- **To Be Saved (Missing):** 
  - `scaler.joblib` (MinMaxScaler state for features/target used in inference)
  - `feature_list.json` (Exact list of columns)
  - `metrics.json` (Comparison of Validation and Test RMSE, MAE, R2 for all models)
  - `predictions.csv` (Forecast vs Actuals for final model)
  - `explainability.json` (Feature importances from RandomForest/GB)
  - `error_analysis.json` (Distribution of residuals over time)
  - `walk_forward.json` (Walk forward cross validation results)

## 4. Metrics Available
- MAE
- RMSE
- R²
(The notebook evaluates these on both Validation and Test sets).

## 5. Features Available
Derived from `tesla.csv`. The exact columns used as features in the notebook (e.g. `['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_20', 'RSI', 'Volatility', 'MACD', ...]`). The target is `Close`.

## 6. Prediction Inputs
- Lookback window of standard lengths (likely sequence of $N$ previous days' features)
- All selected features from the dataset for sequence slicing

## 7. Prediction Outputs
- Next day predicted `Close` price.

## 8. Missing Application Requirements
- **Saved Scaler**: Essential for inverse transform of predictions on the backend.
- **Unified JSON representations**: The UI requires JSON metrics, comparison data, error distributions, and historical charts. Currently, they are only visual/text outputs enclosed inside the Jupyter Notebook cells. We need to parse/generate them into `artifacts/metrics/`, `artifacts/features/`, `artifacts/predictions/`.
- **Backend/Frontend Structure**: The FastAPI and React directories need to be created from scratch.
