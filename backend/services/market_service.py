import os
import pandas as pd
import numpy as np
from backend.config import DATA_PATH
import json
from backend.config import ARTIFACTS_DIR

class MarketService:
    def __init__(self):
        self.df = None
        self.model_df = None
        self._load_data()

    def _load_data(self):
        # Load raw
        raw_df = pd.read_csv(DATA_PATH)
        df = raw_df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        self.df = df
        
        # Build features identically to notebook to serve `model_df` for prediction / indicator routes
        feat = df.copy().set_index("Date")
        feat["daily_return"] = feat["Close"].pct_change()
        feat["log_return"] = np.log(feat["Close"] / feat["Close"].shift(1))
        feat["oc_pct_change"] = (feat["Close"] - feat["Open"]) / feat["Open"]
        feat["hl_pct_range"] = (feat["High"] - feat["Low"]) / feat["Close"]
        feat["momentum_5"] = feat["Close"] - feat["Close"].shift(5)
        feat["sma_10"] = feat["Close"].rolling(window=10).mean()
        feat["sma_20"] = feat["Close"].rolling(window=20).mean()
        feat["sma_50"] = feat["Close"].rolling(window=50).mean()
        feat["ema_12"] = feat["Close"].ewm(span=12, adjust=False).mean()
        feat["ema_26"] = feat["Close"].ewm(span=26, adjust=False).mean()
        
        delta = feat["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
        rs = avg_gain / avg_loss
        feat["rsi_14"] = 100 - (100 / (1 + rs))
        
        feat["macd"] = feat["ema_12"] - feat["ema_26"]
        feat["macd_signal"] = feat["macd"].ewm(span=9, adjust=False).mean()
        feat["macd_hist"] = feat["macd"] - feat["macd_signal"]
        
        bb_mid = feat["Close"].rolling(window=20).mean()
        bb_std = feat["Close"].rolling(window=20).std()
        feat["bb_middle"] = bb_mid
        feat["bb_upper"] = bb_mid + 2 * bb_std
        feat["bb_lower"] = bb_mid - 2 * bb_std
        feat["bb_width"] = (feat["bb_upper"] - feat["bb_lower"]) / feat["bb_middle"]
        
        feat["volatility_21"] = feat["daily_return"].rolling(window=21).std()
        feat["volume_change"] = feat["Volume"].pct_change()
        feat["volume_avg_10"] = feat["Volume"].rolling(window=10).mean()
        
        # We don't dropna entirely for historical viewing, but for model passing we do.
        self.model_df = feat.dropna().copy()
        # For historical API, keep everything but replace NaNs with None for JSON serialize
        feat.replace({np.nan: None}, inplace=True)
        self.feat_df = feat

    def get_historical_data(self, period: str = "1y"):
        # period could be 1m, 6m, 1y, 3y, all
        # To make it simple, we return last N days
        df = self.feat_df.reset_index()
        last_date = df["Date"].max()
        
        if period == "1m":
            start_date = last_date - pd.DateOffset(months=1)
        elif period == "6m":
            start_date = last_date - pd.DateOffset(months=6)
        elif period == "1y":
            start_date = last_date - pd.DateOffset(years=1)
        elif period == "3y":
            start_date = last_date - pd.DateOffset(years=3)
        else:
            start_date = df["Date"].min()
            
        filtered = df[df["Date"] >= start_date].copy()
        filtered["Date"] = filtered["Date"].dt.strftime("%Y-%m-%d")
        
        # Select basic OHLCV + indicators
        cols = ["Date", "Open", "High", "Low", "Close", "Volume", "daily_return", "volatility_21", "sma_20", "sma_50", "rsi_14", "macd", "bb_upper", "bb_lower"]
        return filtered[cols].to_dict(orient="records")

    def get_model_df(self):
        return self.model_df
    
    def get_overview(self):
        last_row = self.feat_df.iloc[-1]
        last_date = self.feat_df.index[-1].strftime("%Y-%m-%d")
        return {
            "latest_available_date": last_date,
            "latest_close": last_row["Close"],
            "daily_return": last_row["daily_return"],
            "volatility": last_row["volatility_21"],
            "selected_model": "Enhanced LSTM",
            "forecast_horizon": "next_trading_day"
        }
