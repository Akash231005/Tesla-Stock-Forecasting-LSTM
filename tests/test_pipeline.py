import os
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
DATA_PATH = os.path.join(BASE_DIR, "data", "tesla.csv")

def test_data_leaks():
    with open(os.path.join(ARTIFACTS_DIR, "features", "feature_list.json"), "r") as f:
        import json
        features = json.load(f)
    assert "target_next_close" not in features, "Target leakage detected!"
    
def test_prediction_output():
    # Load model and scaler to predict on a single zero array
    model = tf.keras.models.load_model(os.path.join(ARTIFACTS_DIR, "model", "final_model.keras"))
    scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "preprocessing", "target_scaler.joblib"))
    
    shape = model.input_shape
    test_input = np.zeros((1, shape[1], shape[2]))
    pred_scaled = model.predict(test_input, verbose=0)
    pred = scaler.inverse_transform(pred_scaled)
    
    assert np.isfinite(pred[0, 0]), "Prediction is not finite!"

def test_prediction_artifact():
    df = pd.read_csv(os.path.join(ARTIFACTS_DIR, "predictions", "test_predictions.csv"))
    assert "Actual_Next_Close" in df.columns, "Missing Actual_Next_Close"
    assert "Predicted_Next_Close" in df.columns, "Missing Predicted_Next_Close"
    
def test_scaler_compatibility():
    with open(os.path.join(ARTIFACTS_DIR, "features", "feature_list.json"), "r") as f:
        import json
        features = json.load(f)
        
    scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "preprocessing", "feature_scaler.joblib"))
    assert scaler.n_features_in_ == len(features)

def test_model_compatibility():
    with open(os.path.join(ARTIFACTS_DIR, "features", "feature_list.json"), "r") as f:
        import json
        features = json.load(f)
    model = tf.keras.models.load_model(os.path.join(ARTIFACTS_DIR, "model", "final_model.keras"))
    
    assert model.input_shape[-1] == len(features), "Model feature count mismatch!"
