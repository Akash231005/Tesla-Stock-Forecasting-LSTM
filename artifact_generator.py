import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
print("Importing tensorflow...", flush=True)
import tensorflow as tf
print("TF imported", flush=True)

def safe_mkdir(path):
    os.makedirs(path, exist_ok=True)

def generate_artifacts():
    print("Starting Artifact Generation...")
    base_dir = "c:/AIML/Tesla_Stock_Forecasting"
    data_path = os.path.join(base_dir, "data/tesla.csv")
    model_path = os.path.join(base_dir, "notebooks/tesla_stock_model.keras")
    
    if not os.path.exists(data_path): raise FileNotFoundError(f"Missing {data_path}")
    if not os.path.exists(model_path): model_path = os.path.join(base_dir, "tesla_stock_model.keras") 
    
    raw_df = pd.read_csv(data_path)
    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    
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
    feat["target_next_close"] = feat["Close"].shift(-1)
    
    model_df = feat.dropna().copy()
    
    n_total = len(model_df)
    train_end = int(n_total * 0.70)
    val_end = int(n_total * 0.85)
    
    train_df = model_df.iloc[:train_end]
    val_df = model_df.iloc[train_end:val_end]
    test_df = model_df.iloc[val_end:]
    
    FULL_FEATURE_COLUMNS = [
        "Open", "High", "Low", "Close", "Volume",
        "daily_return", "log_return", "oc_pct_change", "hl_pct_range", "momentum_5",
        "sma_10", "sma_20", "sma_50", "ema_12", "ema_26",
        "rsi_14", "macd", "macd_signal", "macd_hist",
        "bb_middle", "bb_upper", "bb_lower", "bb_width",
        "volatility_21", "volume_change", "volume_avg_10"
    ]
    TARGET_COLUMN = "target_next_close"
    
    feature_scaler = MinMaxScaler(feature_range=(0, 1))
    feature_scaler.fit(train_df[FULL_FEATURE_COLUMNS])
    
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler.fit(train_df[[TARGET_COLUMN]])
    
    artifacts_dir = os.path.join(base_dir, "artifacts")
    safe_mkdir(os.path.join(artifacts_dir, "model"))
    safe_mkdir(os.path.join(artifacts_dir, "preprocessing"))
    safe_mkdir(os.path.join(artifacts_dir, "metrics"))
    safe_mkdir(os.path.join(artifacts_dir, "features"))
    safe_mkdir(os.path.join(artifacts_dir, "predictions"))
    
    joblib.dump(feature_scaler, os.path.join(artifacts_dir, "preprocessing", "feature_scaler.joblib"))
    joblib.dump(target_scaler, os.path.join(artifacts_dir, "preprocessing", "target_scaler.joblib"))
    
    with open(os.path.join(artifacts_dir, "features", "feature_list.json"), "w") as f:
        json.dump(FULL_FEATURE_COLUMNS, f)
        
    LOOKBACK = 60
    train_scaled = feature_scaler.transform(train_df[FULL_FEATURE_COLUMNS])
    val_scaled = feature_scaler.transform(val_df[FULL_FEATURE_COLUMNS])
    test_scaled = feature_scaler.transform(test_df[FULL_FEATURE_COLUMNS])
    train_target_scaled = target_scaler.transform(train_df[[TARGET_COLUMN]])
    val_target_scaled = target_scaler.transform(val_df[[TARGET_COLUMN]])
    
    def make_sequences(combined_X, combined_y, lookback, start_idx=None):
        X, y = [], []
        if start_idx is None:
            start_idx = lookback - 1
        for i in range(start_idx, len(combined_X)):
            X.append(combined_X[i - lookback + 1 : i + 1])
            if combined_y is not None:
                y.append(combined_y[i, 0] if len(combined_y.shape)>1 else combined_y[i])
        return np.array(X), np.array(y)
        
    x_train, y_train = make_sequences(train_scaled, train_target_scaled, LOOKBACK)
    v_ctx_X = np.concatenate([train_scaled[-LOOKBACK:], val_scaled], axis=0)
    v_ctx_y = np.concatenate([train_target_scaled[-LOOKBACK:], val_target_scaled], axis=0)
    x_val, y_val = make_sequences(v_ctx_X, v_ctx_y, LOOKBACK, start_idx=LOOKBACK)
    
    # Candidate Models Evaluation (Phase 14)
    print("Evaluating all candidates on Validation set...")
    val_metrics = {}
    
    # 1. Naive
    naive_val_pred = val_df["Close"].values
    naive_val_actual = val_df[TARGET_COLUMN].values
    val_metrics["Naive Baseline"] = np.sqrt(mean_squared_error(naive_val_actual, naive_val_pred))
    
    # 2. Linear Regression & RF & GB (tabular)
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    X_train_tab = train_df[FULL_FEATURE_COLUMNS].values
    y_train_tab = train_df[TARGET_COLUMN].values
    X_val_tab = val_df[FULL_FEATURE_COLUMNS].values
    
    lr = LinearRegression()
    lr.fit(X_train_tab, y_train_tab)
    val_metrics["Linear Regression"] = np.sqrt(mean_squared_error(naive_val_actual, lr.predict(X_val_tab)))
    
    rf = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
    rf.fit(X_train_tab, y_train_tab)
    val_metrics["Random Forest"] = np.sqrt(mean_squared_error(naive_val_actual, rf.predict(X_val_tab)))
    
    gb = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
    gb.fit(X_train_tab, y_train_tab)
    val_metrics["Gradient Boosting"] = np.sqrt(mean_squared_error(naive_val_actual, gb.predict(X_val_tab)))
    

    # Let's train the models inside artifact_generator to ensure parity!
    print("Training Enhanced LSTM...")
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(LOOKBACK, len(FULL_FEATURE_COLUMNS))),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(32, return_sequences=False),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=10, batch_size=32, callbacks=[es], verbose=0)
    val_metrics["Enhanced LSTM"] = np.sqrt(mean_squared_error(naive_val_actual, target_scaler.inverse_transform(model.predict(x_val, verbose=0)).ravel()))

    print("Training GRU...")
    gru_model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(LOOKBACK, len(FULL_FEATURE_COLUMNS))),
        tf.keras.layers.GRU(64, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.GRU(32, return_sequences=False),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    gru_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    gru_model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=10, batch_size=32, callbacks=[es], verbose=0)
    val_metrics["GRU"] = np.sqrt(mean_squared_error(naive_val_actual, target_scaler.inverse_transform(gru_model.predict(x_val, verbose=0)).ravel()))

    best_model_name = min(val_metrics, key=val_metrics.get)
    print(f"Validation contest winner: {best_model_name} with RMSE {val_metrics[best_model_name]:.2f}")
    
    # Save the winner
    if best_model_name == "Linear Regression":
        joblib.dump(lr, os.path.join(artifacts_dir, "model", "final_model.joblib"))
        final_model_obj = lr
    elif best_model_name == "Random Forest":
        joblib.dump(rf, os.path.join(artifacts_dir, "model", "final_model.joblib"))
        final_model_obj = rf
    elif best_model_name == "Gradient Boosting":
        joblib.dump(gb, os.path.join(artifacts_dir, "model", "final_model.joblib"))
        final_model_obj = gb
    elif best_model_name == "Enhanced LSTM":
        model.save(os.path.join(artifacts_dir, "model", "final_model.keras"))
        final_model_obj = model
    elif best_model_name == "GRU":
        gru_model.save(os.path.join(artifacts_dir, "model", "final_model.keras"))
        final_model_obj = gru_model
    else:
        # Naive Baseline has no model to save
        final_model_obj = "Naive"
        
    model_metadata = {
        "task": "next_day_close_forecasting",
        "target": TARGET_COLUMN,
        "horizon": 1,
        "lookback": LOOKBACK,
        "features": FULL_FEATURE_COLUMNS,
        "scaler": "MinMaxScaler(0,1)",
        "final_model": best_model_name,
        "model_version": "2.0"
    }
    safe_mkdir(os.path.join(artifacts_dir, "metadata"))
    with open(os.path.join(artifacts_dir, "metadata", "model_metadata.json"), "w") as f:
        json.dump(model_metadata, f)

    # Final Test
    test_target_scaled = target_scaler.transform(test_df[[TARGET_COLUMN]])
    test_scaled = feature_scaler.transform(test_df[FULL_FEATURE_COLUMNS])
    test_context_X = np.concatenate([train_scaled, val_scaled], axis=0)[-LOOKBACK:]
    test_context_y = np.concatenate([train_target_scaled, val_target_scaled], axis=0)[-LOOKBACK:]
    combined_test_X = np.concatenate([test_context_X, test_scaled], axis=0)
    combined_test_y = np.concatenate([test_context_y, test_target_scaled], axis=0)

    if best_model_name == "Naive Baseline":
        pred = test_df["Close"].values
    elif best_model_name in ["Linear Regression", "Random Forest", "Gradient Boosting"]:
        pred = final_model_obj.predict(test_df[FULL_FEATURE_COLUMNS].values)
    else:
        X_test, y_test = make_sequences(combined_test_X, combined_test_y, LOOKBACK, start_idx=LOOKBACK)
        pred_scaled = final_model_obj.predict(X_test, verbose=0)
        pred = target_scaler.inverse_transform(pred_scaled).ravel()

    actual = target_scaler.inverse_transform(test_target_scaled).ravel() # same as test_df["target_next_close"]
    
    metrics = {
        "MAE": float(mean_absolute_error(actual, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
        "R2": float(r2_score(actual, pred))
    }
    
    with open(os.path.join(artifacts_dir, "metrics", "model_metrics.json"), "w") as f:
        json.dump(metrics, f)
        
    pred_df = pd.DataFrame({
        "Date": test_df.index.strftime("%Y-%m-%d"),
        "Actual_Next_Close": actual,
        "Predicted_Next_Close": pred
    })
    pred_df.to_csv(os.path.join(artifacts_dir, "predictions", "test_predictions.csv"), index=False)
    
    # Feature Importances (always output for a tree model just to have explainability)
    if not 'rf' in locals():
        rf = RandomForestRegressor(n_estimators=10, max_depth=8, random_state=42)
        rf.fit(train_df[FULL_FEATURE_COLUMNS].values, train_df[TARGET_COLUMN].values)
    importances = rf.feature_importances_
    explain_json = [{"feature": f, "importance": float(i)} for f, i in zip(FULL_FEATURE_COLUMNS, importances)]
    explain_json = sorted(explain_json, key=lambda x: x["importance"], reverse=True)
    with open(os.path.join(artifacts_dir, "features", "explainability.json"), "w") as f:
        json.dump(explain_json, f)
        
    comparison = [
        {"model": "Enhanced LSTM", "RMSE": float(val_metrics["Enhanced LSTM"]), "type": "Deep Learning"},
        {"model": "GRU", "RMSE": float(val_metrics["GRU"]), "type": "Deep Learning"},
        {"model": "Naive Baseline", "RMSE": float(val_metrics["Naive Baseline"]), "type": "Baseline"}, 
        {"model": "Random Forest", "RMSE": float(val_metrics["Random Forest"]), "type": "Traditional ML"},
        {"model": "Linear Regression", "RMSE": float(val_metrics["Linear Regression"]), "type": "Traditional ML"},
        {"model": "Gradient Boosting", "RMSE": float(val_metrics["Gradient Boosting"]), "type": "Traditional ML"}
    ]
    with open(os.path.join(artifacts_dir, "metrics", "model_comparison.json"), "w") as f:
        json.dump(comparison, f)
        
    print("Generated metrics, predictions, explainability, metadata, model_comparison")
    
    if best_model_name == "Naive Baseline":
        out_pred = float(model_df["Close"].iloc[-1])
    elif best_model_name in ["Linear Regression", "Random Forest", "Gradient Boosting"]:
        out_pred = final_model_obj.predict(model_df[FULL_FEATURE_COLUMNS].values[-1:])
        out_pred = float(out_pred[0])
    else:
        last_window_X = model_df[FULL_FEATURE_COLUMNS].values[-LOOKBACK:]
        last_window_X_scaled = feature_scaler.transform(last_window_X)
        inp = np.array([last_window_X_scaled])
        out_scaled = final_model_obj.predict(inp, verbose=0)
        out_pred = float(target_scaler.inverse_transform(out_scaled).ravel()[0])
    
    last_date = str(model_df.index[-1].date())
    last_close = float(model_df["Close"].iloc[-1])
    change_pct = float((out_pred - last_close) / last_close * 100)
    
    forecast = {
        "last_available_date": last_date,
        "last_close": last_close,
        "predicted_close": out_pred,
        "predicted_change_percent": change_pct,
        "direction": "UP" if change_pct > 0 else "DOWN",
        "model": best_model_name
    }
    with open(os.path.join(artifacts_dir, "predictions", "forecast.json"), "w") as f:
        json.dump(forecast, f)
    print("Generated forecast")
    
    # Generate Walk-forward
    import warnings
    warnings.filterwarnings("ignore")
    print("Running walk-forward cross validation on baseline...")
    N_FOLDS = 5
    full_feature_matrix = model_df[FULL_FEATURE_COLUMNS].values
    full_target = model_df[TARGET_COLUMN].values
    full_dates = model_df.index

    initial_train_end = int(len(model_df) * 0.70)
    remaining = len(model_df) - initial_train_end
    fold_size = remaining // N_FOLDS

    walk_forward_results = []
    
    safe_mkdir(os.path.join(artifacts_dir, "validation"))
    from sklearn.ensemble import RandomForestRegressor
    for fold in range(N_FOLDS):
        fold_train_end = initial_train_end + fold * fold_size
        fold_val_start = fold_train_end
        fold_val_end = fold_train_end + fold_size if fold < N_FOLDS - 1 else len(model_df)

        X_fold_train = full_feature_matrix[:fold_train_end]
        y_fold_train = full_target[:fold_train_end]
        X_fold_val = full_feature_matrix[fold_val_start:fold_val_end]
        y_fold_val = full_target[fold_val_start:fold_val_end]

        fold_model = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
        fold_model.fit(X_fold_train, y_fold_train)
        fold_pred = fold_model.predict(X_fold_val)

        fold_rmse = np.sqrt(mean_squared_error(y_fold_val, fold_pred))
        fold_mae = mean_absolute_error(y_fold_val, fold_pred)

        walk_forward_results.append({
            "Fold": fold + 1,
            "Training Period": f"{full_dates[0].date()} -> {full_dates[fold_train_end - 1].date()}",
            "Validation Period": f"{full_dates[fold_val_start].date()} -> {full_dates[fold_val_end - 1].date()}",
            "RMSE": fold_rmse,
            "MAE": fold_mae,
        })
    walk_forward_df = pd.DataFrame(walk_forward_results)
    walk_forward_df.to_csv(os.path.join(artifacts_dir, "validation", "walk_forward_results.csv"), index=False)
    print("Generated walk-forward results")
    
if __name__ == "__main__":
    generate_artifacts()
