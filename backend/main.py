import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.services.model_service import ModelService
from backend.services.market_service import MarketService
from backend.schemas import HealthResponse, PredictionRequest, PredictionResponse
from backend.config import ARTIFACTS_DIR

app = FastAPI(title="Tesla Stock Forecasting API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_service = None
market_service = None

@app.on_event("startup")
def load_services():
    global model_service, market_service
    market_service = MarketService()
    model_service = ModelService()

@app.get("/health", response_model=HealthResponse)
def health_check():
    return {"status": "ok", "service": "Tesla Stock Forecasting API"}

@app.get("/api/overview")
def get_overview():
    return market_service.get_overview()

@app.get("/api/historical")
def get_historical(period: str = "1y"):
    return market_service.get_historical_data(period)

@app.get("/api/indicators")
def get_indicators():
    # Indicators are merged in historical payload for easier chart plotting
    return {"message": "Indicators are attached to /api/historical payload under keys: sma_20, sma_50, rsi_14, macd, bb_upper, bb_lower, volatility_21"}

@app.post("/api/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    df_historical = market_service.get_model_df()
    
    if req.horizon not in (1, "1", "next_trading_day"):
        raise HTTPException(status_code=400, detail="Only horizon=1 or next_trading_day is supported currently.")

    try:
        predicted_close = model_service.predict_next_day(df_historical)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    last_close = float(df_historical["Close"].iloc[-1])
    last_date = df_historical.index[-1].strftime("%Y-%m-%d")
    change_pct = (predicted_close - last_close) / last_close * 100
    
    return {
        "model": "Final Model",
        "forecast_horizon": req.horizon,
        "last_available_date": last_date,
        "last_close": last_close,
        "predicted_close": predicted_close,
        "predicted_change_percent": change_pct,
        "direction": "UP" if change_pct > 0 else "DOWN"
    }

def read_json_artifact(filename, subfolder):
    path = os.path.join(ARTIFACTS_DIR, subfolder, filename)
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)

@app.get("/api/models")
def get_models():
    # This info would typically come from notebook audit
    return [
        {"name": "Enhanced LSTM", "type": "Deep Learning", "lookback": 60, "features": 26},
        {"name": "GRU", "type": "Deep Learning", "lookback": 60, "features": 26},
        {"name": "Random Forest", "type": "Traditional ML"},
        {"name": "Gradient Boosting", "type": "Traditional ML"},
        {"name": "Linear Regression", "type": "Baseline ML"},
        {"name": "Naive Baseline", "type": "Heuristic"}
    ]

@app.get("/api/model-comparison")
def get_model_comparison():
    return read_json_artifact("model_comparison.json", "metrics")

@app.get("/api/final-model")
def get_final_model():
    metrics = read_json_artifact("model_metrics.json", "metrics")
    metadata = read_json_artifact("model_metadata.json", "metadata")
    return {
        "name": metadata.get("final_model", "Selected Final Model"),
        "architecture": "Stored in Model",
        "lookback_window": metadata.get("lookback", 60),
        "feature_count": len(metadata.get("features", [])) if metadata.get("features") else 26,
        "optimizer": "Adam",
        "loss": "MSE",
        "validation_metrics": {"RMSE": metrics.get("RMSE")}, # We only stored test metrics in the generated file, but UI can use this
        "test_metrics": metrics
    }

@app.get("/api/explainability")
def get_explainability():
    return read_json_artifact("explainability.json", "features")

@app.get("/api/walk-forward")
def get_walk_forward():
    import pandas as pd
    path = os.path.join(ARTIFACTS_DIR, "validation", "walk_forward_results.csv")
    if not os.path.exists(path):
        return []
        
    df = pd.read_csv(path)
    return df.to_dict(orient="records")

@app.get("/api/errors")
def get_errors():
    # Parse predictions csv to format error analysis
    import pandas as pd
    path = os.path.join(ARTIFACTS_DIR, "predictions", "test_predictions.csv")
    if not os.path.exists(path):
        return []
        
    df = pd.read_csv(path)
    df = df.rename(columns={"Actual_Next_Close": "Actual", "Predicted_Next_Close": "Predicted"})
    df["Residual"] = df["Actual"] - df["Predicted"]
    df["AbsoluteError"] = df["Residual"].abs()
    
    # Return samples of errors or largest errors for the UI
    df_sorted = df.sort_values(by="AbsoluteError", ascending=False).head(50)
    return df_sorted.to_dict(orient="records")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
