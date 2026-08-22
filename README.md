# Tesla Stock Forecasting System

This project has been completely rebuilt to address critical data leakage and time-sequence alignment bugs present in the original LSTM forecasting architecture.

## The Bug & The Fix

### Original Flaw
The original codebase created sequences using an accidental offset. When creating sequences for time `t`, the code collected features from `[t-lookback : t]`, but associated them with `y[t]`. However, `y[t]` was `Close.shift(-1)` which actually meant `Close[t+1]`.
This left a 1-day temporal gap where the model was asked to predict `t+1` without seeing the features of `t`. The test logic further misaligned inverse transforms, inflating the predictions and leading to impossible metrics.

### Project Fixes
- **Sequence Reconstruction:** Enforced rigorous `[t-lookback+1 : t+1]` feature windows pointing exactly to the un-shifted `t+1` targets.
- **Model Architecture Evaluation:** LSTMs are susceptible to non-stationarity and explosive growth (e.g., TSLA stock jumping 10x past the `MinMaxScaler` bound of the training set), forcing predictions back to 0. 
- **Validation-Driven Selection:** We now run automated walk-forward cross-validation on a pool of models (Linear Regression, Random Forest, LSTMs, and Naive Baseline). The model with the best realistic validation RMSE is strictly written to the final output (currently, `Linear Regression`, handling non-stationary growth better than bounds-limited models).

## Pipeline Execution

To rebuild the data pipeline and re-evaluate all models:

```bash
python full_notebook.py
python artifact_generator.py
```

## Running the Web Dashboard

The web dashboard is fully decoupled from the machine learning code, consuming explicitly serialized `JSON` and `CSV` artifacts.

1. **Start the FastAPI Backend:**
```bash
uvicorn backend.main:app --reload
```
2. **Start the React Frontend:**
```bash
cd frontend
npm install
npm run dev
```

Navigate to `http://localhost:5173/` to view the finalized historical charts, metric comparisons, and the corrected next-trading-day forecast.
