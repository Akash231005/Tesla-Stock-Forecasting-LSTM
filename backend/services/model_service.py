import os
import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from backend.config import ARTIFACTS_DIR, LOOKBACK

class ModelService:
    def __init__(self):
        self.model = None
        self.feature_scaler = None
        self.target_scaler = None
        self.feature_list = []
        self._load_artifacts()

    def _load_artifacts(self):
        # Load Scalers
        self.feature_scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "preprocessing", "feature_scaler.joblib"))
        self.target_scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "preprocessing", "target_scaler.joblib"))
        
        # Load Features
        with open(os.path.join(ARTIFACTS_DIR, "features", "feature_list.json"), "r") as f:
            self.feature_list = json.load(f)
            
        # Load Metadata
        try:
            with open(os.path.join(ARTIFACTS_DIR, "metadata", "model_metadata.json"), "r") as f:
                self.metadata = json.load(f)
        except FileNotFoundError:
            self.metadata = {}
            
        # Load Model
        final_model_name = self.metadata.get("final_model")
        if final_model_name == "Naive Baseline":
            self.model = "Naive Baseline"
        elif final_model_name in ["Linear Regression", "Random Forest", "Gradient Boosting"]:
            self.model = joblib.load(os.path.join(ARTIFACTS_DIR, "model", "final_model.joblib"))
        else:
            try:
                self.model = tf.keras.models.load_model(os.path.join(ARTIFACTS_DIR, "model", "final_model.keras"))
            except Exception:
                self.model = "None"

    def predict_next_day(self, df_historical):
        """ Runs prediction using the selected model. """
        if self.model == "Naive Baseline":
            return float(df_historical["Close"].iloc[-1])
            
        last_window_df = df_historical[self.feature_list]
        final_model_name = self.metadata.get("final_model")
        
        if final_model_name in ["Linear Regression", "Random Forest", "Gradient Boosting"]:
            last_window_X = last_window_df.tail(1).values
            out_pred = self.model.predict(last_window_X)[0]
            return float(out_pred)
            
        # Default DL handling
        last_window_df = last_window_df.tail(LOOKBACK)
        if len(last_window_df) < LOOKBACK:
            raise ValueError(f"Not enough data points! Required: {LOOKBACK}, Available: {len(last_window_df)}")
        
        last_window_X = last_window_df.values
        last_window_X_scaled = self.feature_scaler.transform(last_window_X)
        inp = np.array([last_window_X_scaled])
        
        out_scaled = self.model.predict(inp, verbose=0)
        out_pred = self.target_scaler.inverse_transform(out_scaled).ravel()[0]
        
        return float(out_pred)
