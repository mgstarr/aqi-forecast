"""Step 2: build and test 4 models - Baseline, ARIMA (SARIMAX), LSTM, Hybrid (ARIMA + LSTM on residuals)."""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # turn off a CPU speed-up that changes results slightly
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"    # hide TensorFlow log messages
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU only: stops TensorFlow searching for a GPU

import itertools
import warnings

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.settings import SEED, WINDOW, HORIZON, VAL_FRACTION, TARGET, SEASON
from src.step1_prepare_data import make_windows, unscale_aqi

tf.config.experimental.enable_op_determinism()  # same inputs -> exactly the same outputs


# ---------------- 1. Baseline ----------------
def baseline_forecast(aqi, origins):
    """Every one of the next 7 days = AQI on the origin day."""
    return np.repeat(aqi[origins][:, None], HORIZON, axis=1)


# ---------------- 2. ARIMA ----------------
def fit_arima(aqi, exog, order):
    """Fit SARIMAX on AQI with sin/cos as outside inputs. Constant only when d = 0."""
    trend = "c" if order[1] == 0 else "n"  # with d = 1 the series is differenced, so no constant
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # silence convergence/frequency warnings
        return SARIMAX(aqi, exog=exog, order=order, trend=trend).fit(disp=False)


def select_arima_order(aqi, exog):
    """Try every (p,d,q) with p,q in {0,1,2} and d in {0,1}; keep the lowest AIC."""
    best_order, best_aic = None, np.inf
    for p, d, q in itertools.product([0, 1, 2], [0, 1], [0, 1, 2]):
        aic = fit_arima(aqi, exog, (p, d, q)).aic
        if aic < best_aic:
            best_order, best_aic = (p, d, q), aic
    return best_order, best_aic


def arima_walk_forward(res, aqi, exog, origins):
    """For each origin t (consecutive days): forecast t+1..t+7, then add day t+1's real value.
    res must already contain data up to origins[0]. Parameters are never re-estimated."""
    forecasts = []
    for k, t in enumerate(origins):
        if k > 0:  # add the newly observed day (t) without refitting
            res = res.append(aqi[t:t + 1], exog=exog[t:t + 1], refit=False)
        # future sin/cos come from the calendar, so they are known in advance
        forecasts.append(res.forecast(HORIZON, exog=exog[t + 1:t + 1 + HORIZON]))
    return np.array(forecasts)


def arima_insample_multistep(res, origins):
    """ARIMA 7-day forecast from each training origin, using only data up to that origin."""
    # dynamic=True: day t+1 uses real data up to t; days t+2..t+7 use ARIMA's own forecasts
    return np.array([res.get_prediction(start=t + 1, end=t + HORIZON, dynamic=True).predicted_mean
                     for t in origins])


# ---------------- 3. LSTM ----------------
def train_lstm(X, y):
    """Train LSTM(64) -> Dropout(0.2) -> Dense(7). Last 20% of windows = validation."""
    tf.keras.utils.set_random_seed(SEED)  # seeds Python, NumPy and TensorFlow together
    n_val = int(len(X) * VAL_FRACTION)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=X.shape[1:]),           # (14 days, n features)
        tf.keras.layers.LSTM(64),                    # reads the 14 days in order
        tf.keras.layers.Dropout(0.2),                # randomly drops 20% of units to reduce overfitting
        tf.keras.layers.Dense(HORIZON),              # one output per future day
    ])
    model.compile(optimizer="adam", loss="mse")
    # Stop when validation loss has not improved for 10 epochs; keep the best weights
    stop = tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    hist = model.fit(X[:-n_val], y[:-n_val], validation_data=(X[-n_val:], y[-n_val:]),
                     epochs=100, batch_size=32, callbacks=[stop], verbose=0)
    # Epoch with the lowest validation loss (these are the weights kept)
    best_epoch = int(np.argmin(hist.history["val_loss"])) + 1
    return model, best_epoch


# ---------------- 4. Hybrid helpers ----------------
def train_hybrid(aqi, scaled, resid, arima_res, train_origins, last):
    """Train the residual LSTM on training origins only.
    resid = one-step residuals (actual - ARIMA one-step prediction), known at least up to row `last`.
    Returns the model, the residual scaler, the 10-column feature table and the best epoch."""
    # Skip the first 14 training windows: ARIMA's first one-step predictions have no history
    origins = train_origins[WINDOW:]
    # Residual scaler fitted on training residuals only
    resid_scaler = MinMaxScaler().fit(resid[origins[0] - WINDOW + 1:last + 1].reshape(-1, 1))
    # Add the scaled one-step residual as a 10th feature column
    features = np.column_stack([scaled, resid_scaler.transform(resid.reshape(-1, 1))])
    # Target: actual - ARIMA h-step forecast from the same origin, h = 1..7
    target = aqi[origins[:, None] + np.arange(1, HORIZON + 1)] - arima_insample_multistep(arima_res, origins)
    X, _ = make_windows(features, aqi, origins)
    y = resid_scaler.transform(target.reshape(-1, 1)).reshape(target.shape)
    model, best_epoch = train_lstm(X, y)
    return model, resid_scaler, features, best_epoch


def predict_residuals(model, resid_scaler, X):
    """Predict the next 7 residuals and convert them back to AQI units."""
    out = model.predict(X, verbose=0)
    return resid_scaler.inverse_transform(out.reshape(-1, 1)).reshape(-1, HORIZON)


def run_models(d):
    """Train all 4 models on 2018-2022 and forecast every 2023 origin. d = output of Step 1."""
    df, scaled = d["df"], d["scaled"]
    aqi = df[TARGET].to_numpy()               # real AQI values
    exog = df[SEASON].to_numpy()               # sin/cos inputs for ARIMA
    last, train_o, test_o = d["last_train"], d["train_origins"], d["test_origins"]
    preds, info = {}, {}

    # 1. Baseline
    preds["Baseline"] = baseline_forecast(aqi, test_o)

    # 2. ARIMA: choose order and fit on 2018-2022 only
    order, aic = select_arima_order(aqi[:last + 1], exog[:last + 1])
    arima_res = fit_arima(aqi[:last + 1], exog[:last + 1], order)
    preds["ARIMA"] = arima_walk_forward(arima_res, aqi, exog, test_o)
    info["arima_order"], info["arima_aic"] = order, aic

    # 3. LSTM on the 9 scaled features
    X_trainval = np.concatenate([d["X_train"], d["X_val"]])
    y_trainval = np.concatenate([d["y_train"], d["y_val"]])
    lstm, info["lstm_epoch"] = train_lstm(X_trainval, y_trainval)
    preds["LSTM"] = unscale_aqi(lstm.predict(d["X_test"], verbose=0), d["scaler"])

    # 4. Hybrid
    # One-step residuals: actual - ARIMA one-step prediction (NaN where not yet known)
    resid = np.full(len(df), np.nan)
    resid[:last + 1] = aqi[:last + 1] - arima_res.fittedvalues           # 2018-2022 (training fit)
    n_wf = len(test_o)
    resid[last + 1:last + 1 + n_wf] = aqi[last + 1:last + 1 + n_wf] - preds["ARIMA"][:, 0]  # 2023 walk-forward
    hybrid_lstm, resid_scaler, features, info["hybrid_epoch"] = train_hybrid(
        aqi, scaled, resid, arima_res, train_o, last)
    X_h_test, _ = make_windows(features, aqi, test_o)
    # Final Hybrid forecast = ARIMA forecast + predicted residual
    preds["Hybrid"] = preds["ARIMA"] + predict_residuals(hybrid_lstm, resid_scaler, X_h_test)

    return preds, info

