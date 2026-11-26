"""Step 4: retrain the best model on 2018-2023, forecast 1-7 Jan 2024, and give refinery advice."""

import matplotlib
matplotlib.use("Agg")  # draw plots to files only (no window needed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.settings import (OUTPUT_DIR, FEATURES, TARGET, SEASON, POLLUTANTS, WINDOW, HORIZON,
                          TEST_END, FORECAST_START, ALERT_AQI, CPCB_CATEGORIES, CPCB_BREAKPOINTS,
                          REFINERY_ACTIONS, DOMINANT_DAYS, ADVISORY_NOTE, NO_ACTION)
from src.step1_prepare_data import add_season_features, fit_scaler, make_windows, unscale_aqi
from src.step2_models import (baseline_forecast, fit_arima, train_lstm, train_hybrid,
                              predict_residuals)
from src.step3_evaluate import aqi_category


def sub_index(pollutant, conc):
    """CPCB sub-index: straight-line interpolation inside the matching breakpoint band."""
    for c_low, c_high, i_low, i_high in CPCB_BREAKPOINTS[pollutant]:
        if conc <= c_high:
            return i_low + (conc - c_low) * (i_high - i_low) / (c_high - c_low)
    return 500.0  # above the last band: maximum sub-index


def dominant_pollutant(df):
    """Average sub-index of each pollutant over the last 7 observed days, highest first."""
    recent = df[POLLUTANTS].iloc[-DOMINANT_DAYS:]
    avg = {p: recent[p].apply(lambda c: sub_index(p, c)).mean() for p in POLLUTANTS}
    return pd.Series(avg).sort_values(ascending=False)


def forecast_future(best, df, info):
    """Retrain the chosen model on all 2018-2023 data and forecast the next 7 days."""
    aqi = df[TARGET].to_numpy()
    exog = df[SEASON].to_numpy()
    last = len(df) - 1  # row of 2023-12-31, the forecast origin
    if best == "Baseline":
        return baseline_forecast(aqi, [last])[0]

    if best in ("ARIMA", "Hybrid"):
        # Keep the (p,d,q) chosen on 2018-2022; re-estimate its parameters on all data
        arima_res = fit_arima(aqi, exog, info["arima_order"])
        # sin/cos for 1-7 Jan 2024 come from the calendar
        future_dates = pd.date_range(FORECAST_START, periods=HORIZON, freq="D")
        future_exog = add_season_features(pd.DataFrame(index=future_dates))[SEASON].to_numpy()
        arima_fc = arima_res.forecast(HORIZON, exog=future_exog)
        if best == "ARIMA":
            return arima_fc

    # LSTM and Hybrid: new scaler fitted on all 2018-2023 data
    scaler = fit_scaler(df, TEST_END)
    scaled = scaler.transform(df[FEATURES])
    # Every origin whose 7 target days are inside 2018-2023
    origins = np.arange(WINDOW - 1, last - HORIZON + 1)
    if best == "LSTM":
        X, y = make_windows(scaled, scaled[:, FEATURES.index(TARGET)], origins)
        model, _ = train_lstm(X, y)
        # Input = the last 14 observed days
        return unscale_aqi(model.predict(scaled[None, -WINDOW:], verbose=0)[0], scaler)

    # Hybrid: one-step residuals of the all-data ARIMA fit
    resid = aqi - arima_res.fittedvalues
    model, resid_scaler, features, _ = train_hybrid(aqi, scaled, resid, arima_res, origins, last)
    return arima_fc + predict_residuals(model, resid_scaler, features[None, -WINDOW:])[0]


def make_advisory(best, info, df):
    """Build the 7-day forecast table with categories, alerts and refinery advice; save CSV and plot.
    df = full 2018-2023 table from Step 1."""
    forecast = forecast_future(best, df, info)
    ranking = dominant_pollutant(df)
    dominant = ranking.index[0]

    dates = pd.date_range(FORECAST_START, periods=HORIZON, freq="D")
    table = pd.DataFrame({
        "Date": dates.date,
        "Forecast_AQI": np.round(forecast, 1),
        "CPCB_Category": [aqi_category(a) for a in forecast],
        "Alert": ["Yes" if a > ALERT_AQI else "No" for a in forecast],
        "Dominant_Pollutant": dominant,
    })
    # Refinery action only on alert days
    table["Advisory"] = [REFINERY_ACTIONS[dominant] if a == "Yes" else NO_ACTION for a in table["Alert"]]
    table["Note"] = ADVISORY_NOTE
    table.to_csv(OUTPUT_DIR / "forecast_7day.csv", index=False)

    # Bar chart, each bar coloured by its CPCB category
    colours = {name: colour for name, _, _, colour in CPCB_CATEGORIES}
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [d.strftime("%d %b") for d in dates]
    bars = ax.bar(labels, table["Forecast_AQI"], color=[colours[c] for c in table["CPCB_Category"]],
                  edgecolor="black")
    ax.bar_label(bars, fmt="%.0f")  # AQI value on top of each bar
    ax.axhline(ALERT_AQI, color="red", ls="--", lw=1)
    # Legend: only the categories that appear, plus the alert line
    shown = list(dict.fromkeys(table["CPCB_Category"]))
    handles = [Patch(facecolor=colours[c], edgecolor="black", label=c) for c in shown]
    handles.append(plt.Line2D([], [], color="red", ls="--", label=f"Alert level ({ALERT_AQI})"))
    ax.legend(handles=handles, loc="upper right", ncol=len(handles))
    ax.set_ylim(0, max(table["Forecast_AQI"].max(), ALERT_AQI) * 1.3)  # headroom for labels and legend
    ax.set_ylabel("Forecast AQI")
    ax.set_title(f"7-day AQI forecast near IOCL Panipat ({best} model)\n"
                 f"Dominant pollutant: {dominant}")
    fig.text(0.5, 0.01, f"Action on alert days: {REFINERY_ACTIONS[dominant]}\n({ADVISORY_NOTE})",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))  # leave room for the caption
    fig.savefig(OUTPUT_DIR / "04_forecast_7day.png", dpi=120)
    plt.close(fig)
    return table, ranking

