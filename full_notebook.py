# Core data handling
import os
import sys
import warnings
import platform

import numpy as np
import pandas as pd

# Visualization
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

# Traditional ML
import sklearn
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Deep learning
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------
# Reproducibility: fix random seeds wherever randomness is used
# ---------------------------------------------------------------
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Plot styling
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (14, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12

print("Python version     :", sys.version.split()[0])
print("Pandas version      :", pd.__version__)
print("NumPy version       :", np.__version__)
print("Scikit-learn version:", sklearn.__version__)
print("TensorFlow version  :", tf.__version__)
print("Keras version       :", tf.keras.__version__)
# Robust dataset path resolution - checks the most likely locations
CANDIDATE_PATHS = [
    "tesla.csv",
    "./tesla.csv",
    "data/tesla.csv",
    "../data/tesla.csv",
    "/mnt/user-data/uploads/tesla.csv",
]

DATA_PATH = None
for candidate in CANDIDATE_PATHS:
    if os.path.exists(candidate):
        DATA_PATH = candidate
        break

if DATA_PATH is None:
    raise FileNotFoundError(
        "Could not locate tesla.csv. Place it next to this notebook, "
        "in a 'data/' subfolder, or update CANDIDATE_PATHS."
    )

print("Using dataset at:", DATA_PATH)

raw_df = pd.read_csv(DATA_PATH)
print("Raw shape:", raw_df.shape)
print("Raw columns:", list(raw_df.columns))
raw_df.head()
raw_df.dtypes
# Parse the Date column and sort chronologically (never assume it is already sorted)
df = raw_df.copy()
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

print("Date range:", df["Date"].min().date(), "to", df["Date"].max().date())
print("Number of trading days:", len(df))
df.head()
df.tail()
df.shape
df.info()
df.describe()
print("Missing values per column:")
print(df.isna().sum())
print()
print("Total duplicate rows:", df.duplicated().sum())
print("Duplicate Date values:", df["Date"].duplicated().sum())
# Chronological ordering check
assert df["Date"].is_monotonic_increasing, "Dates are not sorted in increasing order!"
print("Chronological order: OK")

# Infinite value check
numeric_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
n_inf = np.isinf(df[numeric_cols].to_numpy()).sum()
print("Infinite values across numeric columns:", n_inf)
assert n_inf == 0, "Infinite values found!"

# Negative / zero price checks (price and volume should be strictly positive)
for col in ["Open", "High", "Low", "Close", "Adj Close"]:
    n_bad = (df[col] <= 0).sum()
    print(f"Non-positive values in {col}: {n_bad}")
    assert n_bad == 0, f"Non-positive values found in {col}!"

n_bad_volume = (df["Volume"] < 0).sum()
print(f"Negative Volume rows: {n_bad_volume}")
assert n_bad_volume == 0, "Negative volume found!"

# Sanity check: High should be >= Low, Open, Close on each day; Low should be <= Open, Close
inconsistent_hl = (df["High"] < df["Low"]).sum()
inconsistent_high = ((df["High"] < df["Open"]) | (df["High"] < df["Close"])).sum()
inconsistent_low = ((df["Low"] > df["Open"]) | (df["Low"] > df["Close"])).sum()
print(f"Rows where High < Low: {inconsistent_hl}")
print(f"Rows where High is below Open/Close: {inconsistent_high}")
print(f"Rows where Low is above Open/Close: {inconsistent_low}")

print("\nAll data validation checks passed.")
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(df["Date"], df["Close"], color="#1f77b4", linewidth=1.2)
ax.set_title("Tesla Closing Price Over Time (2010-2023)")
ax.set_xlabel("Date")
ax.set_ylabel("Close Price (USD)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(df["Date"], df["Open"], label="Open", linewidth=0.9, alpha=0.8)
ax.plot(df["Date"], df["High"], label="High", linewidth=0.9, alpha=0.8)
ax.plot(df["Date"], df["Low"], label="Low", linewidth=0.9, alpha=0.8)
ax.plot(df["Date"], df["Close"], label="Close", linewidth=0.9, alpha=0.8)
ax.set_title("Tesla OHLC Price Trend")
ax.set_xlabel("Date")
ax.set_ylabel("Price (USD)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(df["Date"], df["Volume"], color="#555555", linewidth=0.7)
ax.set_title("Tesla Trading Volume Over Time")
ax.set_xlabel("Date")
ax.set_ylabel("Volume (shares)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
daily_return_preview = df["Close"].pct_change().dropna()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(daily_return_preview, bins=100, color="#2ca02c", alpha=0.8)
axes[0].set_title("Distribution of Daily Returns")
axes[0].set_xlabel("Daily Return")
axes[0].set_ylabel("Frequency")

axes[1].plot(df["Date"].iloc[1:], daily_return_preview, linewidth=0.5, color="#d62728")
axes[1].set_title("Daily Return Over Time")
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Daily Return")

plt.tight_layout()
plt.show()

print("Daily return statistics:")
print(daily_return_preview.describe())
print("Skewness:", daily_return_preview.skew().round(3))
print("Kurtosis:", daily_return_preview.kurt().round(3))
rolling_vol_preview = daily_return_preview.rolling(window=21).std()

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(df["Date"].iloc[1:], rolling_vol_preview, color="#9467bd", linewidth=1.0)
ax.set_title("21-Trading-Day Rolling Volatility of Daily Returns")
ax.set_xlabel("Date")
ax.set_ylabel("Rolling Std. Dev. of Daily Return")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
fig, ax = plt.subplots(figsize=(8, 6))
corr_matrix = df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="Blues", cbar=True, ax=ax)
ax.set_title("Correlation Matrix: OHLCV Features")
plt.tight_layout()
plt.show()
sma_20_preview = df["Close"].rolling(window=20).mean()
sma_50_preview = df["Close"].rolling(window=50).mean()
sma_200_preview = df["Close"].rolling(window=200).mean()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(df["Date"], df["Close"], label="Close", linewidth=0.9, alpha=0.6)
ax.plot(df["Date"], sma_20_preview, label="SMA-20", linewidth=1.2)
ax.plot(df["Date"], sma_50_preview, label="SMA-50", linewidth=1.2)
ax.plot(df["Date"], sma_200_preview, label="SMA-200", linewidth=1.4)
ax.set_title("Tesla Close Price with Moving Averages")
ax.set_xlabel("Date")
ax.set_ylabel("Price (USD)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
abs_return_preview = daily_return_preview.abs()
volume_aligned = df["Volume"].iloc[1:]

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(volume_aligned, abs_return_preview, alpha=0.25, s=10, color="#ff7f0e")
ax.set_title("Trading Volume vs. Absolute Daily Return")
ax.set_xlabel("Volume")
ax.set_ylabel("Absolute Daily Return")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

vol_return_corr = np.corrcoef(volume_aligned, abs_return_preview)[0, 1]
print(f"Correlation between Volume and |Daily Return|: {vol_return_corr:.3f}")
df_yearly = df.copy()
df_yearly["Year"] = df_yearly["Date"].dt.year
yearly_close = df_yearly.groupby("Year")["Close"].agg(["first", "last"])
yearly_close["Yearly Return (%)"] = (
    (yearly_close["last"] - yearly_close["first"]) / yearly_close["first"] * 100
).round(2)

fig, ax = plt.subplots(figsize=(12, 5))
colors = ["#2ca02c" if v >= 0 else "#d62728" for v in yearly_close["Yearly Return (%)"]]
ax.bar(yearly_close.index.astype(str), yearly_close["Yearly Return (%)"], color=colors)
ax.set_title("Tesla Approximate Yearly Return (%)")
ax.set_xlabel("Year")
ax.set_ylabel("Return (%)")
ax.axhline(0, color="black", linewidth=0.8)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.show()

yearly_close
feat = df.copy().set_index("Date")

# 1-2. Returns
feat["daily_return"] = feat["Close"].pct_change()
feat["log_return"] = np.log(feat["Close"] / feat["Close"].shift(1))

# 3-4. Intraday features
feat["oc_pct_change"] = (feat["Close"] - feat["Open"]) / feat["Open"]
feat["hl_pct_range"] = (feat["High"] - feat["Low"]) / feat["Close"]

# 5. Momentum (5-day price change)
feat["momentum_5"] = feat["Close"] - feat["Close"].shift(5)

# 6-8. Simple Moving Averages
feat["sma_10"] = feat["Close"].rolling(window=10).mean()
feat["sma_20"] = feat["Close"].rolling(window=20).mean()
feat["sma_50"] = feat["Close"].rolling(window=50).mean()

# 9-10. Exponential Moving Averages
feat["ema_12"] = feat["Close"].ewm(span=12, adjust=False).mean()
feat["ema_26"] = feat["Close"].ewm(span=26, adjust=False).mean()

# 11. RSI (14-day, Wilder's smoothing via EMA approximation)
delta = feat["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
rs = avg_gain / avg_loss
feat["rsi_14"] = 100 - (100 / (1 + rs))

# 12-14. MACD
feat["macd"] = feat["ema_12"] - feat["ema_26"]
feat["macd_signal"] = feat["macd"].ewm(span=9, adjust=False).mean()
feat["macd_hist"] = feat["macd"] - feat["macd_signal"]

# 15-18. Bollinger Bands (20-day, 2 std)
bb_mid = feat["Close"].rolling(window=20).mean()
bb_std = feat["Close"].rolling(window=20).std()
feat["bb_middle"] = bb_mid
feat["bb_upper"] = bb_mid + 2 * bb_std
feat["bb_lower"] = bb_mid - 2 * bb_std
feat["bb_width"] = (feat["bb_upper"] - feat["bb_lower"]) / feat["bb_middle"]

# 19. Rolling volatility (21-day std of daily returns)
feat["volatility_21"] = feat["daily_return"].rolling(window=21).std()

# 20-21. Volume features
feat["volume_change"] = feat["Volume"].pct_change()
feat["volume_avg_10"] = feat["Volume"].rolling(window=10).mean()

print("Engineered feature columns added. New shape:", feat.shape)
feat.tail()
feat["target_next_close"] = feat["Close"].shift(-1)
feat["target_next_return"] = (feat["Close"].shift(-1) - feat["Close"]) / feat["Close"]
feat["target_direction"] = (feat["target_next_return"] > 0).astype(int)

print("Targets created.")
feat[["Close", "target_next_close", "target_next_return", "target_direction"]].tail()
# Drop rows with NaNs caused by rolling-window warm-up and the final row with no target
model_df = feat.dropna().copy()
print("Rows before dropping NaNs (warm-up + final row):", len(feat))
print("Rows after dropping NaNs:", len(model_df))
print("First usable date:", model_df.index.min().date())
print("Last usable date :", model_df.index.max().date())
n_total = len(model_df)
train_end = int(n_total * 0.70)
val_end = int(n_total * 0.85)

train_df = model_df.iloc[:train_end]
val_df = model_df.iloc[train_end:val_end]
test_df = model_df.iloc[val_end:]

print(f"Train : {len(train_df):4d} rows  |  {train_df.index.min().date()}  ->  {train_df.index.max().date()}")
print(f"Val   : {len(val_df):4d} rows  |  {val_df.index.min().date()}  ->  {val_df.index.max().date()}")
print(f"Test  : {len(test_df):4d} rows  |  {test_df.index.min().date()}  ->  {test_df.index.max().date()}")
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(train_df.index, train_df["Close"], label="Train (past)", color="#1f77b4")
ax.plot(val_df.index, val_df["Close"], label="Validation (more recent)", color="#ff7f0e")
ax.plot(test_df.index, test_df["Close"], label="Test (future, untouched until final eval)", color="#d62728")
ax.set_title("Chronological Train / Validation / Test Split")
ax.set_xlabel("Date")
ax.set_ylabel("Close Price (USD)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
# Diagnostic: how different are price LEVELS across the three splits?
for name, split in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
    print(f"{name:11s} Close range: ${split['Close'].min():7.2f}  ->  ${split['Close'].max():7.2f}")
FULL_FEATURE_COLUMNS = [
    "Open", "High", "Low", "Close", "Volume",
    "daily_return", "log_return", "oc_pct_change", "hl_pct_range", "momentum_5",
    "sma_10", "sma_20", "sma_50", "ema_12", "ema_26",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_middle", "bb_upper", "bb_lower", "bb_width",
    "volatility_21", "volume_change", "volume_avg_10",
]
TARGET_COLUMN = "target_next_close"

print(f"Number of engineered/raw input features: {len(FULL_FEATURE_COLUMNS)}")

# Scaler fit ONLY on training data (leakage-safe)
feature_scaler = MinMaxScaler(feature_range=(0, 1))
feature_scaler.fit(train_df[FULL_FEATURE_COLUMNS])

train_scaled = feature_scaler.transform(train_df[FULL_FEATURE_COLUMNS])
val_scaled = feature_scaler.transform(val_df[FULL_FEATURE_COLUMNS])
test_scaled = feature_scaler.transform(test_df[FULL_FEATURE_COLUMNS])

# Target scaler - also fit ONLY on training targets
target_scaler = MinMaxScaler(feature_range=(0, 1))
target_scaler.fit(train_df[[TARGET_COLUMN]])

train_target_scaled = target_scaler.transform(train_df[[TARGET_COLUMN]])
val_target_scaled = target_scaler.transform(val_df[[TARGET_COLUMN]])
test_target_scaled = target_scaler.transform(test_df[[TARGET_COLUMN]])

print("train_scaled shape:", train_scaled.shape)
print("val_scaled shape  :", val_scaled.shape)
print("test_scaled shape :", test_scaled.shape)
def evaluate_regression(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"Model": model_name, "MAE": mae, "RMSE": rmse, "R2": r2}

results = []

# Naive baseline: predicted next Close = today's Close, evaluated on the TEST period
naive_preds = test_df["Close"].values  # predicting Close_t as Close_{t+1}
naive_actual = test_df[TARGET_COLUMN].values

results.append(evaluate_regression(naive_actual, naive_preds, "Naive Baseline (Persistence)"))
results[-1]
X_train_tab = train_df[FULL_FEATURE_COLUMNS].values
y_train_tab = train_df[TARGET_COLUMN].values
X_val_tab = val_df[FULL_FEATURE_COLUMNS].values
y_val_tab = val_df[TARGET_COLUMN].values
X_test_tab = test_df[FULL_FEATURE_COLUMNS].values
y_test_tab = test_df[TARGET_COLUMN].values

tabular_models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=8, random_state=RANDOM_SEED, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05, random_state=RANDOM_SEED
    ),
}

tabular_val_predictions = {}
tabular_test_predictions = {}

for name, model in tabular_models.items():
    model.fit(X_train_tab, y_train_tab)
    val_pred = model.predict(X_val_tab)
    test_pred = model.predict(X_test_tab)
    tabular_val_predictions[name] = val_pred
    tabular_test_predictions[name] = test_pred
    print(f"Trained: {name}")

print("\nAll traditional ML models trained on the TRAIN split.")
for name in tabular_models:
    metrics = evaluate_regression(y_test_tab, tabular_test_predictions[name], name)
    results.append(metrics)

pd.DataFrame(results)
TARGET_RETURN_COLUMN = "target_next_return"
y_train_ret = train_df[TARGET_RETURN_COLUMN].values
y_val_ret = val_df[TARGET_RETURN_COLUMN].values
y_test_ret = test_df[TARGET_RETURN_COLUMN].values

return_results = []
for name, model_class in [
    ("Linear Regression (returns)", LinearRegression()),
    ("Random Forest (returns)", RandomForestRegressor(n_estimators=300, max_depth=8, random_state=RANDOM_SEED, n_jobs=-1)),
]:
    model_class.fit(X_train_tab, y_train_ret)
    pred_ret = model_class.predict(X_test_tab)
    r2_ret = r2_score(y_test_ret, pred_ret)
    return_results.append({"Model": name, "Test R2 on next-day RETURN": r2_ret})

pd.DataFrame(return_results)
# --- Teacher-style: single feature (Close), leakage-safe chronological split, SAME TARGET ---
LOOKBACK_TEACHER = 60
TEACHER_FEATURE = "Close"

teacher_series_train = train_df[[TEACHER_FEATURE]].values
teacher_series_val = val_df[[TEACHER_FEATURE]].values
teacher_series_test = test_df[[TEACHER_FEATURE]].values

# Scaler fit ONLY on training data (this is the key leakage fix)
teacher_scaler = MinMaxScaler(feature_range=(0, 1))
teacher_scaler.fit(teacher_series_train)

teacher_train_scaled = teacher_scaler.transform(teacher_series_train)
teacher_val_scaled = teacher_scaler.transform(teacher_series_val)
teacher_test_scaled = teacher_scaler.transform(teacher_series_test)

def make_sequences(scaled_X, scaled_y, lookback, start_idx=None):
    X, y = [], []
    if start_idx is None:
        start_idx = lookback - 1
    for i in range(start_idx, len(scaled_X)):
        X.append(scaled_X[i - lookback + 1 : i + 1])
        if scaled_y is not None:
            y.append(scaled_y[i, 0] if len(scaled_y.shape)>1 else scaled_y[i])
    return np.array(X), np.array(y)

def make_sequences_with_context(ctx_X, ctx_y, split_X, split_y, lookback):
    combined_X = np.concatenate([ctx_X, split_X], axis=0)
    combined_y = np.concatenate([ctx_y, split_y], axis=0)
    return make_sequences(combined_X, combined_y, lookback, start_idx=lookback)

x_train_teacher, y_train_teacher = make_sequences(teacher_train_scaled, train_target_scaled, LOOKBACK_TEACHER)

val_context_X = teacher_train_scaled[-LOOKBACK_TEACHER:]
val_context_y = train_target_scaled[-LOOKBACK_TEACHER:]
x_val_teacher, y_val_teacher = make_sequences_with_context(val_context_X, val_context_y, teacher_val_scaled, val_target_scaled, LOOKBACK_TEACHER)

test_context_X = np.concatenate([teacher_train_scaled, teacher_val_scaled], axis=0)[-LOOKBACK_TEACHER:]
test_context_y = np.concatenate([train_target_scaled, val_target_scaled], axis=0)[-LOOKBACK_TEACHER:]
x_test_teacher, y_test_teacher = make_sequences_with_context(test_context_X, test_context_y, teacher_test_scaled, test_target_scaled, LOOKBACK_TEACHER)

# Reshape to (samples, timesteps, features) as required by Keras LSTM layers
x_train_teacher = x_train_teacher.reshape((x_train_teacher.shape[0], x_train_teacher.shape[1], 1))
x_val_teacher = x_val_teacher.reshape((x_val_teacher.shape[0], x_val_teacher.shape[1], 1))
x_test_teacher = x_test_teacher.reshape((x_test_teacher.shape[0], x_test_teacher.shape[1], 1))

print("x_train_teacher:", x_train_teacher.shape, " y_train_teacher:", y_train_teacher.shape)
print("x_val_teacher  :", x_val_teacher.shape,   " y_val_teacher  :", y_val_teacher.shape)
print("x_test_teacher :", x_test_teacher.shape,  " y_test_teacher :", y_test_teacher.shape)

assert x_train_teacher.shape == (len(train_df) - LOOKBACK_TEACHER + 1, LOOKBACK_TEACHER, 1)
assert x_val_teacher.shape[1:] == (LOOKBACK_TEACHER, 1)
assert x_test_teacher.shape[1:] == (LOOKBACK_TEACHER, 1)
print("\nShape assertions passed: (samples, 60, 1) as expected.")
tf.random.set_seed(RANDOM_SEED)

teacher_model = Sequential([
    Input(shape=(LOOKBACK_TEACHER, 1)),
    LSTM(50, return_sequences=True),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(1),
])

teacher_model.compile(optimizer="adam", loss="mse", metrics=["mae"])
teacher_model.summary()
early_stop_teacher = EarlyStopping(
    monitor="val_loss", patience=8, restore_best_weights=True
)

teacher_history = teacher_model.fit(
    x_train_teacher, y_train_teacher,
    validation_data=(x_val_teacher, y_val_teacher),
    epochs=60,
    batch_size=32,
    callbacks=[early_stop_teacher],
    verbose=1,
)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(teacher_history.history["loss"], label="Training Loss")
ax.plot(teacher_history.history["val_loss"], label="Validation Loss")
ax.set_title("Teacher-Style LSTM: Training vs Validation Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss (scaled space)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
# Predict on the TEST set and inverse-transform back to real price units
teacher_test_pred_scaled = teacher_model.predict(x_test_teacher, verbose=0)
teacher_test_pred = target_scaler.inverse_transform(teacher_test_pred_scaled)
teacher_test_actual = target_scaler.inverse_transform(y_test_teacher.reshape(-1, 1))

teacher_metrics = evaluate_regression(
    teacher_test_actual.ravel(), teacher_test_pred.ravel(), "Teacher-Style LSTM (Close, univariate)"
)
results.append(teacher_metrics)
teacher_metrics
fig, ax = plt.subplots(figsize=(14, 6))
test_dates_teacher = test_df.index[:len(teacher_test_actual)]
ax.plot(test_dates_teacher, teacher_test_actual, label="Actual Open Price", linewidth=2)
ax.plot(test_dates_teacher, teacher_test_pred, label="Predicted Open Price", linewidth=2)
ax.set_title("Teacher-Style LSTM: Actual vs Predicted Open Price (Test Period)")
ax.set_xlabel("Date")
ax.set_ylabel("Open Price (USD)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
LOOKBACK_ENHANCED = 60

x_train_enh, y_train_enh = make_sequences(train_scaled, train_target_scaled, LOOKBACK_ENHANCED)

val_context_X = train_scaled[-LOOKBACK_ENHANCED:]
val_context_y = train_target_scaled[-LOOKBACK_ENHANCED:]
x_val_enh, y_val_enh = make_sequences_with_context(
    val_context_X, val_context_y, val_scaled, val_target_scaled, LOOKBACK_ENHANCED
)

test_context_X = np.concatenate([train_scaled, val_scaled], axis=0)[-LOOKBACK_ENHANCED:]
test_context_y = np.concatenate([train_target_scaled, val_target_scaled], axis=0)[-LOOKBACK_ENHANCED:]
x_test_enh, y_test_enh = make_sequences_with_context(
    test_context_X, test_context_y, test_scaled, test_target_scaled, LOOKBACK_ENHANCED
)

print("x_train_enh:", x_train_enh.shape, " y_train_enh:", y_train_enh.shape)
print("x_val_enh  :", x_val_enh.shape,   " y_val_enh  :", y_val_enh.shape)
print("x_test_enh :", x_test_enh.shape,  " y_test_enh :", y_test_enh.shape)

n_features = x_train_enh.shape[2]
assert x_train_enh.shape[1:] == (LOOKBACK_ENHANCED, n_features)
print(f"\nShape assertions passed: (samples, {LOOKBACK_ENHANCED}, {n_features}) as expected.")
def build_lstm_model(lookback, n_features, units1=64, units2=32, dropout=0.2, learning_rate=0.001):
    model = Sequential([
        Input(shape=(lookback, n_features)),
        LSTM(units1, return_sequences=True),
        Dropout(dropout),
        LSTM(units2, return_sequences=False),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model

tf.random.set_seed(RANDOM_SEED)
enhanced_lstm_model = build_lstm_model(LOOKBACK_ENHANCED, n_features)
enhanced_lstm_model.summary()
early_stop_enh = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)

enhanced_history = enhanced_lstm_model.fit(
    x_train_enh, y_train_enh,
    validation_data=(x_val_enh, y_val_enh),
    epochs=60,
    batch_size=32,
    callbacks=[early_stop_enh],
    verbose=1,
)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(enhanced_history.history["loss"], label="Training Loss")
ax.plot(enhanced_history.history["val_loss"], label="Validation Loss")
ax.set_title("Enhanced LSTM: Training vs Validation Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss (scaled space)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
enh_test_pred_scaled = enhanced_lstm_model.predict(x_test_enh, verbose=0)
enh_test_pred = target_scaler.inverse_transform(enh_test_pred_scaled)
enh_test_actual = target_scaler.inverse_transform(y_test_enh.reshape(-1, 1))

enh_metrics = evaluate_regression(enh_test_actual.ravel(), enh_test_pred.ravel(), "Enhanced LSTM (multi-feature)")
results.append(enh_metrics)
enh_metrics
def build_gru_model(lookback, n_features, units1=64, units2=32, dropout=0.2, learning_rate=0.001):
    model = Sequential([
        Input(shape=(lookback, n_features)),
        GRU(units1, return_sequences=True),
        Dropout(dropout),
        GRU(units2, return_sequences=False),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model

tf.random.set_seed(RANDOM_SEED)
gru_model = build_gru_model(LOOKBACK_ENHANCED, n_features)
gru_model.summary()
early_stop_gru = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)

gru_history = gru_model.fit(
    x_train_enh, y_train_enh,
    validation_data=(x_val_enh, y_val_enh),
    epochs=60,
    batch_size=32,
    callbacks=[early_stop_gru],
    verbose=1,
)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(gru_history.history["loss"], label="Training Loss")
ax.plot(gru_history.history["val_loss"], label="Validation Loss")
ax.set_title("GRU: Training vs Validation Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss (scaled space)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
gru_test_pred_scaled = gru_model.predict(x_test_enh, verbose=0)
gru_test_pred = target_scaler.inverse_transform(gru_test_pred_scaled)
gru_test_actual = target_scaler.inverse_transform(y_test_enh.reshape(-1, 1))

gru_metrics = evaluate_regression(gru_test_actual.ravel(), gru_test_pred.ravel(), "GRU (multi-feature)")
results.append(gru_metrics)
gru_metrics
lstm_gru_compare = pd.DataFrame([enh_metrics, gru_metrics]).set_index("Model")
print(f"Enhanced LSTM parameters: {enhanced_lstm_model.count_params():,}")
print(f"GRU parameters          : {gru_model.count_params():,}")
lstm_gru_compare
def build_sequences_for_lookback(lookback):
    x_tr, y_tr = make_sequences(train_scaled, train_target_scaled, lookback)
    ctx_X = train_scaled[-lookback:]
    ctx_y = train_target_scaled[-lookback:]
    x_va, y_va = make_sequences_with_context(ctx_X, ctx_y, val_scaled, val_target_scaled, lookback)
    return x_tr, y_tr, x_va, y_va

def run_lstm_experiment(lookback, units1=64, units2=32, dropout=0.2, learning_rate=0.001,
                         batch_size=32, epochs=25, patience=5, label=""):
    x_tr, y_tr, x_va, y_va = build_sequences_for_lookback(lookback)
    tf.random.set_seed(RANDOM_SEED)
    model = build_lstm_model(lookback, n_features, units1, units2, dropout, learning_rate)
    es = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va),
                      epochs=epochs, batch_size=batch_size, callbacks=[es], verbose=0)
    val_pred_scaled = model.predict(x_va, verbose=0)
    val_pred = target_scaler.inverse_transform(val_pred_scaled)
    val_actual = target_scaler.inverse_transform(y_va.reshape(-1, 1))
    rmse = np.sqrt(mean_squared_error(val_actual, val_pred))
    mae = mean_absolute_error(val_actual, val_pred)
    print(f"{label:45s} | lookback={lookback:3d} units=({units1},{units2}) dropout={dropout} "
          f"lr={learning_rate} batch={batch_size} -> Val RMSE={rmse:.3f}  Val MAE={mae:.3f}  epochs_ran={len(hist.history['loss'])}")
    return {
        "Experiment": label, "Lookback": lookback, "Units": f"{units1}/{units2}",
        "Dropout": dropout, "Learning Rate": learning_rate, "Batch Size": batch_size,
        "Validation RMSE": rmse, "Validation MAE": mae,
    }

hyperparam_results = []
print("Running lookback experiments (architecture fixed)...")
for lb in [30, 60, 90]:
    hyperparam_results.append(run_lstm_experiment(lb, label=f"Lookback={lb}"))
print("Running architecture/optimization experiments (lookback fixed at 60)...")
config_grid = [
    dict(units1=32, units2=16, dropout=0.1, learning_rate=0.001, label="Small net, low dropout"),
    dict(units1=128, units2=64, dropout=0.3, learning_rate=0.001, label="Large net, high dropout"),
    dict(units1=64, units2=32, dropout=0.2, learning_rate=0.0005, label="Baseline net, lower LR"),
]
for cfg in config_grid:
    label = cfg.pop("label")
    hyperparam_results.append(run_lstm_experiment(lookback=60, label=label, **cfg))
hyperparam_df = pd.DataFrame(hyperparam_results).sort_values("Validation RMSE").reset_index(drop=True)
hyperparam_df
results_df = pd.DataFrame(results).set_index("Model")
results_df = results_df.sort_values("RMSE")
results_df
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
metrics_to_plot = ["RMSE", "MAE", "R2"]
colors_bar = sns.color_palette("Blues_r", len(results_df))

for ax, metric in zip(axes, metrics_to_plot):
    sorted_df = results_df.sort_values(metric, ascending=(metric != "R2"))
    ax.barh(sorted_df.index, sorted_df[metric], color=colors_bar[:len(sorted_df)])
    ax.set_title(f"{metric} by Model")
    ax.set_xlabel(metric)
    ax.grid(True, alpha=0.3, axis="x")

plt.tight_layout()
plt.show()
N_FOLDS = 5
full_feature_matrix = model_df[FULL_FEATURE_COLUMNS].values
full_target = model_df[TARGET_COLUMN].values
full_dates = model_df.index

# Use the same 70% starting point as the main split as the first fold's training cutoff,
# then walk forward through the remaining 30% in N_FOLDS equal chunks.
initial_train_end = int(len(model_df) * 0.70)
remaining = len(model_df) - initial_train_end
fold_size = remaining // N_FOLDS

walk_forward_results = []
for fold in range(N_FOLDS):
    fold_train_end = initial_train_end + fold * fold_size
    fold_val_start = fold_train_end
    fold_val_end = fold_train_end + fold_size if fold < N_FOLDS - 1 else len(model_df)

    X_fold_train = full_feature_matrix[:fold_train_end]
    y_fold_train = full_target[:fold_train_end]
    X_fold_val = full_feature_matrix[fold_val_start:fold_val_end]
    y_fold_val = full_target[fold_val_start:fold_val_end]

    fold_model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_SEED, n_jobs=-1)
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
walk_forward_df
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(walk_forward_df["Fold"], walk_forward_df["RMSE"], marker="o", label="RMSE")
ax.plot(walk_forward_df["Fold"], walk_forward_df["MAE"], marker="s", label="MAE")
ax.set_title("Walk-Forward Validation: Error by Fold (Random Forest)")
ax.set_xlabel("Fold")
ax.set_ylabel("Error (USD)")
ax.set_xticks(walk_forward_df["Fold"])
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"Mean RMSE across folds: {walk_forward_df['RMSE'].mean():.3f}  (std: {walk_forward_df['RMSE'].std():.3f})")
print(f"Mean MAE across folds : {walk_forward_df['MAE'].mean():.3f}  (std: {walk_forward_df['MAE'].std():.3f})")
# Pick whichever of Enhanced LSTM / GRU had the lower test RMSE for the error-analysis walkthrough
if enh_metrics["RMSE"] <= gru_metrics["RMSE"]:
    analysis_pred, analysis_actual, analysis_name = enh_test_pred.ravel(), enh_test_actual.ravel(), "Enhanced LSTM"
else:
    analysis_pred, analysis_actual, analysis_name = gru_test_pred.ravel(), gru_test_actual.ravel(), "GRU"

analysis_dates = test_df.index[-len(analysis_actual):]
residuals = analysis_actual - analysis_pred
abs_errors = np.abs(residuals)

print(f"Running error analysis on: {analysis_name}")
print(f"Mean residual: {residuals.mean():.3f}  (positive = model under-predicts on average)")
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(residuals, bins=40, color="#e377c2", alpha=0.85)
ax.axvline(0, color="black", linestyle="--")
ax.set_title(f"{analysis_name}: Residual Distribution (Actual - Predicted)")
ax.set_xlabel("Residual (USD)")
ax.set_ylabel("Frequency")
plt.tight_layout()
plt.show()
fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
axes[0].plot(analysis_dates, abs_errors, color="#8c564b", linewidth=1.0)
axes[0].set_title(f"{analysis_name}: Absolute Error Over Time")
axes[0].set_ylabel("Absolute Error (USD)")
axes[0].grid(True, alpha=0.3)

axes[1].plot(analysis_dates, residuals, color="#17becf", linewidth=1.0)
axes[1].axhline(0, color="black", linestyle="--")
axes[1].set_title(f"{analysis_name}: Prediction Error (Actual - Predicted) Over Time")
axes[1].set_ylabel("Residual (USD)")
axes[1].set_xlabel("Date")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
error_table = pd.DataFrame({
    "Date": analysis_dates,
    "Actual": analysis_actual,
    "Predicted": analysis_pred,
    "Absolute Error": abs_errors,
}).sort_values("Absolute Error", ascending=False)

error_table.head(10)
vol_on_test = test_df["volatility_21"].iloc[-len(analysis_actual):].values
err_vol_corr = np.corrcoef(abs_errors, vol_on_test)[0, 1]

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(vol_on_test, abs_errors, alpha=0.4, s=15, color="#bcbd22")
ax.set_title(f"{analysis_name}: Absolute Error vs. 21-Day Rolling Volatility")
ax.set_xlabel("Rolling Volatility (21-day std of returns)")
ax.set_ylabel("Absolute Error (USD)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"Correlation between absolute error and rolling volatility: {err_vol_corr:.3f}")
rf_model = tabular_models["Random Forest"]
gb_model = tabular_models["Gradient Boosting"]

importance_df = pd.DataFrame({
    "Feature": FULL_FEATURE_COLUMNS,
    "Random Forest Importance": rf_model.feature_importances_,
    "Gradient Boosting Importance": gb_model.feature_importances_,
}).sort_values("Random Forest Importance", ascending=False)

importance_df
fig, ax = plt.subplots(figsize=(10, 8))
top_features = importance_df.head(15).set_index("Feature")
top_features[["Random Forest Importance", "Gradient Boosting Importance"]].plot(kind="barh", ax=ax)
ax.invert_yaxis()
ax.set_title("Top 15 Feature Importances (Random Forest vs Gradient Boosting)")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.show()
perm_result = permutation_importance(
    rf_model, X_val_tab, y_val_tab, n_repeats=10, random_state=RANDOM_SEED, n_jobs=-1
)

perm_df = pd.DataFrame({
    "Feature": FULL_FEATURE_COLUMNS,
    "Permutation Importance (mean)": perm_result.importances_mean,
    "Permutation Importance (std)": perm_result.importances_std,
}).sort_values("Permutation Importance (mean)", ascending=False)

perm_df.head(10)
ablation_feature_sets = {
    "1. Raw OHLCV": ["Open", "High", "Low", "Close", "Volume"],
    "2. OHLCV + Returns": ["Open", "High", "Low", "Close", "Volume",
                            "daily_return", "log_return", "oc_pct_change", "hl_pct_range", "momentum_5"],
    "3. OHLCV + Technical Indicators": ["Open", "High", "Low", "Close", "Volume",
                                          "sma_10", "sma_20", "sma_50", "ema_12", "ema_26",
                                          "rsi_14", "macd", "macd_signal", "macd_hist",
                                          "bb_middle", "bb_upper", "bb_lower", "bb_width", "volatility_21"],
    "4. Full Feature Set": FULL_FEATURE_COLUMNS,
}

ablation_results = []
for exp_name, cols in ablation_feature_sets.items():
    model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_SEED, n_jobs=-1)
    model.fit(train_df[cols].values, y_train_tab)
    val_pred = model.predict(val_df[cols].values)
    rmse = np.sqrt(mean_squared_error(y_val_tab, val_pred))
    mae = mean_absolute_error(y_val_tab, val_pred)
    ablation_results.append({"Experiment": exp_name, "Num Features": len(cols),
                              "Validation RMSE": rmse, "Validation MAE": mae})

ablation_df = pd.DataFrame(ablation_results)
ablation_df
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(ablation_df["Experiment"], ablation_df["Validation RMSE"], color="#17becf")
ax.set_title("Ablation Study: Validation RMSE by Feature Set (Random Forest)")
ax.set_ylabel("Validation RMSE (USD)")
ax.tick_params(axis="x", rotation=20)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.show()
# Validation RMSE for each deep-learning model (recomputed cleanly here for the selection decision)
enh_val_pred_scaled = enhanced_lstm_model.predict(x_val_enh, verbose=0)
enh_val_pred = target_scaler.inverse_transform(enh_val_pred_scaled)
enh_val_actual = target_scaler.inverse_transform(y_val_enh.reshape(-1, 1))
enh_val_rmse = np.sqrt(mean_squared_error(enh_val_actual, enh_val_pred))

gru_val_pred_scaled = gru_model.predict(x_val_enh, verbose=0)
gru_val_pred = target_scaler.inverse_transform(gru_val_pred_scaled)
gru_val_actual = target_scaler.inverse_transform(y_val_enh.reshape(-1, 1))
gru_val_rmse = np.sqrt(mean_squared_error(gru_val_actual, gru_val_pred))

teacher_val_pred_scaled = teacher_model.predict(x_val_teacher, verbose=0)
teacher_val_pred = teacher_scaler.inverse_transform(teacher_val_pred_scaled)
teacher_val_actual = teacher_scaler.inverse_transform(y_val_teacher.reshape(-1, 1))
teacher_val_rmse = np.sqrt(mean_squared_error(teacher_val_actual, teacher_val_pred))

best_hyperparam_row = hyperparam_df.iloc[0]

selection_summary = pd.DataFrame([
    {"Model": "Teacher-Style LSTM (univariate)", "Validation RMSE": teacher_val_rmse,
     "Params": enhanced_lstm_model.count_params()},
    {"Model": "Enhanced LSTM (multi-feature)", "Validation RMSE": enh_val_rmse,
     "Params": enhanced_lstm_model.count_params()},
    {"Model": "GRU (multi-feature)", "Validation RMSE": gru_val_rmse,
     "Params": gru_model.count_params()},
    {"Model": f"Best hyperparameter config ({best_hyperparam_row['Experiment']})",
     "Validation RMSE": best_hyperparam_row["Validation RMSE"], "Params": "see Section 20"},
]).sort_values("Validation RMSE")

selection_summary
candidate_models = {
    "Enhanced LSTM (multi-feature)": (enhanced_lstm_model, enh_val_rmse, x_test_enh, y_test_enh),
    "GRU (multi-feature)": (gru_model, gru_val_rmse, x_test_enh, y_test_enh),
}
FINAL_MODEL_NAME = min(candidate_models, key=lambda k: candidate_models[k][1])
final_model, final_val_rmse, x_test_final, y_test_final = candidate_models[FINAL_MODEL_NAME]

print(f"Selected final model (by validation RMSE): {FINAL_MODEL_NAME}")
print(f"Validation RMSE of selected model: {final_val_rmse:.3f}")
MODEL_SAVE_PATH = "tesla_stock_model.keras"
final_model.save(MODEL_SAVE_PATH)
print(f"Final model ({FINAL_MODEL_NAME}) saved to: {MODEL_SAVE_PATH}")

# Verify it reloads correctly
from tensorflow.keras.models import load_model
reloaded_model = load_model(MODEL_SAVE_PATH)
print("Reload check - model summary:")
reloaded_model.summary()
final_test_pred_scaled = final_model.predict(x_test_final, verbose=0)
final_test_pred = target_scaler.inverse_transform(final_test_pred_scaled)
final_test_actual = target_scaler.inverse_transform(y_test_final.reshape(-1, 1))

final_test_metrics = evaluate_regression(
    final_test_actual.ravel(), final_test_pred.ravel(), f"FINAL MODEL: {FINAL_MODEL_NAME}"
)
print(f"Final Test MAE : {final_test_metrics['MAE']:.3f}")
print(f"Final Test RMSE: {final_test_metrics['RMSE']:.3f}")
print(f"Final Test R2  : {final_test_metrics['R2']:.4f}")

naive_rmse = results_df.loc["Naive Baseline (Persistence)", "RMSE"]
print(f"\nFor reference, naive persistence baseline Test RMSE: {naive_rmse:.3f}")
if final_test_metrics["RMSE"] < naive_rmse:
    print("-> The final model BEATS the naive baseline on test RMSE.")
else:
    print("-> The final model does NOT beat the naive baseline on test RMSE.")
final_test_dates = test_df.index[-len(final_test_actual):]

fig, ax = plt.subplots(figsize=(15, 6))
ax.plot(final_test_dates, final_test_actual, label="Actual Close Price", linewidth=2, color="#1f77b4")
ax.plot(final_test_dates, final_test_pred, label="Predicted Close Price", linewidth=2, color="#d62728")
ax.set_title(f"Final Model ({FINAL_MODEL_NAME}): Actual vs Predicted Close Price - Test Period", fontsize=15)
ax.set_xlabel("Date")
ax.set_ylabel("Close Price (USD)")
ax.legend()
ax.grid(True, alpha=0.3)
fig.autofmt_xdate()
plt.tight_layout()
plt.show()
# Zoomed view: final 60 trading days of the test period
zoom_n = 60
fig, ax = plt.subplots(figsize=(15, 6))
ax.plot(final_test_dates[-zoom_n:], final_test_actual[-zoom_n:], label="Actual Close Price",
        linewidth=2.2, marker="o", markersize=3, color="#1f77b4")
ax.plot(final_test_dates[-zoom_n:], final_test_pred[-zoom_n:], label="Predicted Close Price",
        linewidth=2.2, marker="o", markersize=3, color="#d62728")
ax.set_title(f"Final Model ({FINAL_MODEL_NAME}): Actual vs Predicted - Last {zoom_n} Test Days (Zoomed)", fontsize=15)
ax.set_xlabel("Date")
ax.set_ylabel("Close Price (USD)")
ax.legend()
ax.grid(True, alpha=0.3)
fig.autofmt_xdate()
plt.tight_layout()
plt.show()
last_window_X = model_df[FULL_FEATURE_COLUMNS].values[-LOOKBACK_ENHANCED:]
last_window_X_scaled = feature_scaler.transform(last_window_X)
last_window_X_scaled = last_window_X_scaled.reshape(1, LOOKBACK_ENHANCED, n_features)

next_step_pred_scaled = final_model.predict(last_window_X_scaled, verbose=0)
next_step_pred_price = target_scaler.inverse_transform(next_step_pred_scaled)[0, 0]

last_actual_date = model_df.index[-1]
last_actual_close = model_df["Close"].iloc[-1]
implied_next_trading_day = last_actual_date + pd.tseries.offsets.BDay(1)
pct_change_forecast = (next_step_pred_price - last_actual_close) / last_actual_close * 100

print("Illustrative next-step model forecast based on historical data (NOT a real market prediction)")
print("-" * 90)
print(f"Last available date       : {last_actual_date.date()}")
print(f"Last available actual Close: ${last_actual_close:.2f}")
print(f"Next trading day (implied) : {implied_next_trading_day.date()}")
print(f"Model forecast for Close   : ${next_step_pred_price:.2f}")
print(f"Implied forecast change    : {pct_change_forecast:+.2f}%")
