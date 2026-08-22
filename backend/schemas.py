from pydantic import BaseModel
from typing import List, Optional

class PredictionRequest(BaseModel):
    # Depending on architecture, next_trading_day could be default. We will use the backend state to predict next based on historical.
    horizon: str = "next_trading_day"

class PredictionResponse(BaseModel):
    model: str
    forecast_horizon: str
    last_available_date: str
    last_close: float
    predicted_close: float
    predicted_change_percent: float
    direction: str

class HealthResponse(BaseModel):
    status: str
    service: str
