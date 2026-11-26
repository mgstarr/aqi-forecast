"""Simple dashboard for the AQI forecasting project. Shows results saved by export_results.py.
Run locally:  streamlit run dashboard/app.py"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# ---------------- Load saved results ----------------
R = json.loads((Path(__file__).resolve().parent / "results.json").read_text())
data, params, best = R["data"], R["params"], R["best"]
metrics = pd.DataFrame(R["metrics"]).set_index("Model")

# Fixed colour per model (same everywhere), Actual in neutral grey
COLOURS = {"Actual": "#6b6b6b", "ARIMA": "#2a78d6", "LSTM": "#eb6834",
           "Hybrid": "#1baf7a", "Baseline": "#eda100"}
MODELS = ["ARIMA", "LSTM", "Hybrid", "Baseline"]


def colour_scale(names):
    """Altair colour scale that keeps each model's fixed colour."""
    return alt.Scale(domain=names, range=[COLOURS[n] for n in names])


st.set_page_config(page_title="Panipat AQI Forecast", layout="wide")
st.title("AQI forecasting near IOCL Panipat")
st.caption("7-day AQI forecast using ARIMA, LSTM and a Hybrid ARIMA + LSTM model · "
           "academic project on **simulated data**")

# ---------------- Headline numbers ----------------
best_row = metrics.loc[best]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Training data", f"{data['train_days']} days", "2018–2022", delta_color="off", delta_arrow="off")
c2.metric("Test data", f"{data['test_days']} days", "2023 (unseen)", delta_color="off", delta_arrow="off")
c3.metric("Best model", best, "lowest average MAE", delta_color="off", delta_arrow="off")
c4.metric("Best error (MAE)", f"{best_row['MAE_avg']:.2f} AQI", f"R² = {best_row['R2_avg']:.3f}",
          delta_color="off", delta_arrow="off")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Data", "2 · Models", "3 · Results", "4 · 7-day forecast"])

# ---------------- Tab 1: data ----------------
with tab1:
    hist = pd.DataFrame(data["history"])
    hist["date"] = pd.to_datetime(hist["date"])
    hist["Set"] = ["Test (2023)" if d.year == 2023 else "Train (2018–2022)" for d in hist["date"]]
    chart = alt.Chart(hist).mark_line(strokeWidth=1.5).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("aqi:Q", title="AQI", scale=alt.Scale(zero=False)),
        color=alt.Color("Set:N", scale=alt.Scale(domain=["Train (2018–2022)", "Test (2023)"],
                                                 range=["#2a78d6", "#eb6834"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("aqi:Q", title="AQI", format=".1f")],
    ).properties(height=300, title="Daily AQI, 2018–2023")
    st.altair_chart(chart, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Dataset")
        st.table(pd.DataFrame({"Value": [
            f"{data['rows']} daily rows ({data['start']} to {data['end']}), no gaps",
            "PM2.5, PM10, NO2, SO2, CO, O3 + AQI",
            "sin & cos of day-of-year (season)",
            f"{data['train_period']}  →  {data['train_days']} days",
            f"{data['test_period']}  →  {data['test_days']} days",
            f"{data['aqi_min']} to {data['aqi_max']}",
        ]}, index=["Rows", "Pollutants", "Added features", "Training", "Testing", "AQI range"]))
    with right:
        st.subheader("Model input")
        st.table(pd.DataFrame({"Value": [
            f"{data['window']} past days × {len(data['features'])} features",
            f"AQI for the next {data['horizon']} days",
            f"{data['train_windows']} train · {data['val_windows']} validation · "
            f"{data['test_windows']} test",
            f"last {int(data['val_fraction'] * 100)}% of training windows (time order, no shuffle)",
            "MinMax 0–1, fitted on training years only",
            f"{data['seed']} (Python, NumPy, TensorFlow) — runs repeat exactly",
        ]}, index=["Input window", "Output", "Samples", "Validation", "Scaling", "Random seed"]))

# ---------------- Tab 2: models ----------------
with tab2:
    st.markdown(f"""
| Model | How it works | Settings |
|---|---|---|
| **Baseline** | Every future day = today's AQI | none (reference only) |
| **ARIMA** | Statistical time-series model on AQI, with sin/cos season as extra input | order (p,d,q) = **{tuple(params['arima_order'])}**, chosen by lowest AIC ({params['arima_aic']}) from 18 options |
| **LSTM** | Neural network reads the last 14 days of all 9 features, predicts 7 days at once | LSTM(64) → Dropout(0.2) → Dense(7), Adam, MSE, batch 32, early stopping (patience 10) → best epoch **{params['lstm_epoch']}** |
| **Hybrid** | ARIMA forecasts the trend; a 2nd LSTM learns ARIMA's errors. **Final = ARIMA + predicted error** | same LSTM, inputs + ARIMA's past 14 errors → best epoch **{params['hybrid_epoch']}** |
""")
    st.subheader("Hybrid flow")
    st.code("1. ARIMA : AQI history                                   ──►  ARIMA forecast, days 1–7\n"
            "2. LSTM  : last 14 days (pollutants, AQI, season,\n"
            "           + ARIMA's past 14 errors)                     ──►  ARIMA's error, days 1–7\n"
            "3. Final : Hybrid forecast = ARIMA forecast + predicted error",
            language=None)
    st.subheader("Fair testing (no data leakage)")
    st.markdown("""
- Train on **2018–2022**, test on **2023**, which no model saw during training.
- **Walk-forward test:** for each day of 2023 the model forecasts the next 7 days using only data up to that day,
  then the real value is added (ARIMA parameters are not re-estimated).
- Scalers and ARIMA order use training data only. All 4 models are scored on the **same 359 forecast dates**.
""")

# ---------------- Tab 3: results ----------------
with tab3:
    st.subheader("Scores on 2023")
    show = metrics.rename(columns={
        "MAE_day1": "MAE day 1", "RMSE_day1": "RMSE day 1", "R2_day1": "R² day 1",
        "MAE_avg": "MAE avg (1–7)", "RMSE_avg": "RMSE avg (1–7)", "R2_avg": "R² avg (1–7)",
        "Alert_precision": "Alert precision", "Alert_recall": "Alert recall",
        "Category_accuracy": "CPCB category accuracy"})
    st.dataframe(show.style.format("{:.3f}").highlight_min(
        subset=["MAE day 1", "RMSE day 1", "MAE avg (1–7)", "RMSE avg (1–7)"], color="#cde2fb").highlight_max(
        subset=["R² day 1", "R² avg (1–7)", "Alert precision", "Alert recall", "CPCB category accuracy"],
        color="#cde2fb"), width="stretch")
    st.caption("MAE = average error in AQI points (lower is better) · RMSE punishes big errors more · "
               "R² = share of AQI variation explained (higher is better) · Alert = AQI > 200 · "
               "Precision = how many warnings were right · Recall = how many bad days were caught. "
               "Best value in each column is highlighted.")

    st.subheader("Actual vs forecast (day-1, 2023)")
    picked = st.multiselect("Models to show", MODELS, default=["ARIMA", "LSTM", "Hybrid"])
    ts = pd.DataFrame(R["test_series"])
    ts["date"] = pd.to_datetime(ts["date"])
    names = ["Actual"] + [m for m in MODELS if m in picked]
    long = ts.melt(id_vars="date", value_vars=names, var_name="Series", value_name="AQI")
    line = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("AQI:Q", title="AQI", scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=colour_scale(names), legend=alt.Legend(orient="top", title=None)),
        strokeWidth=alt.condition(alt.datum.Series == "Actual", alt.value(1), alt.value(2)),
        tooltip=[alt.Tooltip("date:T", title="Date"), "Series:N", alt.Tooltip("AQI:Q", format=".1f")],
    )
    alert = alt.Chart(pd.DataFrame({"y": [data["alert_aqi"]]})).mark_rule(
        strokeDash=[4, 4], color="#c00000").encode(y="y:Q")
    st.altair_chart((line + alert.encode(y=alt.Y("y:Q", title="AQI"))).properties(height=340), width="stretch")
    st.caption("Grey = actual AQI. Dashed red line = alert level (200). "
               "ARIMA, LSTM and Hybrid follow the seasonal curve; the daily ups and downs around it are noise.")

    st.subheader("Error by forecast day")
    mae = pd.DataFrame(R["mae_by_day"])
    mae["Day ahead"] = range(1, len(mae) + 1)
    mlong = mae.melt(id_vars="Day ahead", var_name="Model", value_name="MAE")
    st.altair_chart(alt.Chart(mlong).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2).encode(
        x=alt.X("Day ahead:O", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("MAE:Q", title="MAE (AQI)", scale=alt.Scale(zero=False)),
        color=alt.Color("Model:N", scale=colour_scale(MODELS), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Model:N", "Day ahead:O", alt.Tooltip("MAE:Q", format=".2f")],
    ).properties(height=280), width="stretch")

    a, h, l, b = (metrics.loc[m] for m in ["ARIMA", "Hybrid", "LSTM", "Baseline"])
    st.subheader("Why these results")
    st.markdown(f"""
- **{best} wins on average error** ({a['MAE_avg']:.2f}), with the Hybrid very close ({h['MAE_avg']:.2f}) and LSTM next ({l['MAE_avg']:.2f}).
- **All three real models beat the Baseline by ~{(1 - a['MAE_avg'] / b['MAE_avg']) * 100:.0f}%** ({b['MAE_avg']:.2f}) because they learn the yearly cycle (high in winter, low in July).
- **Hybrid is best at alerts**: it caught {h['Alert_recall'] * 100:.1f}% of days above 200 and has the best category accuracy ({h['Category_accuracy'] * 100:.1f}%).
- **Why the Hybrid can't win clearly here:** after the seasonal pattern, what is left in this simulated data is random day-to-day noise (about ±20 AQI). Noise cannot be predicted, so the error-correcting LSTM has little to learn. Real data with weather and events would give it more to work with.
- **Error barely grows from day 1 to day 7** for the same reason: the forecast is mostly the seasonal level, which is equally known 1 or 7 days ahead.
""")

# ---------------- Tab 4: forecast + advisory ----------------
with tab4:
    fc = pd.DataFrame(R["forecast"])
    dominant = fc["Dominant_Pollutant"].iloc[0]
    st.subheader(f"Forecast for 1–7 January 2024 ({best} retrained on 2018–2023)")
    cat_colours = {"Good": "#00b050", "Satisfactory": "#92d050", "Moderate": "#ffff00",
                   "Poor": "#ff9900", "Very Poor": "#ff0000", "Severe": "#c00000"}
    shown = list(dict.fromkeys(fc["CPCB_Category"]))
    bars = alt.Chart(fc).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=40).encode(
        x=alt.X("Date:O", axis=alt.Axis(labelAngle=0), title=None),
        y=alt.Y("Forecast_AQI:Q", title="Forecast AQI"),
        color=alt.Color("CPCB_Category:N", title="CPCB category", legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=shown, range=[cat_colours[c] for c in shown])),
        tooltip=["Date:O", alt.Tooltip("Forecast_AQI:Q", title="AQI", format=".1f"),
                 alt.Tooltip("CPCB_Category:N", title="Category"), "Alert:N"],
    )
    # Value labels drawn separately so they stay in neutral text colour
    labels = alt.Chart(fc).mark_text(dy=-8, color="#444").encode(
        x="Date:O", y="Forecast_AQI:Q", text=alt.Text("Forecast_AQI:Q", format=".0f"))
    alert = alt.Chart(pd.DataFrame({"y": [data["alert_aqi"]]})).mark_rule(
        strokeDash=[4, 4], color="#c00000").encode(y="y:Q")
    st.altair_chart((bars + labels + alert).properties(height=300), width="stretch")
    st.dataframe(fc[["Date", "Forecast_AQI", "CPCB_Category", "Alert"]].rename(columns={
        "Forecast_AQI": "Forecast AQI", "CPCB_Category": "CPCB category"}), hide_index=True,
                 width="stretch")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Which pollutant is driving AQI?")
        st.caption("Average CPCB sub-index over the last 7 observed days (25–31 Dec 2023)")
        sub = pd.DataFrame({"Pollutant": list(R["subindex"]), "Sub-index": list(R["subindex"].values())})
        st.altair_chart(alt.Chart(sub).mark_bar(cornerRadiusEnd=4, color="#2a78d6").encode(
            x=alt.X("Sub-index:Q"), y=alt.Y("Pollutant:N", sort="-x", title=None),
            tooltip=["Pollutant:N", "Sub-index:Q"],
        ).properties(height=220), width="stretch")
    with right:
        st.subheader("Refinery advisory")
        alert_days = int((fc["Alert"] == "Yes").sum())
        st.markdown(f"**Alert days:** {alert_days} of {len(fc)} (AQI > {data['alert_aqi']})  \n"
                    f"**Dominant pollutant:** {dominant}")
        st.info(f"**Action on alert days:** {fc.loc[fc['Alert'] == 'Yes', 'Advisory'].iloc[0]}"
                if alert_days else "No extra action: routine monitoring")
        st.caption(f"⚠️ {fc['Note'].iloc[0]}.")

# ---------------- Footer ----------------
st.divider()
st.caption(f"**Data limitations:** the data is simulated. AQI is clipped at {data['aqi_min']} "
           f"({data['days_at_min']} days) and {data['aqi_max']} ({data['days_at_max']} days) and does not "
           "follow the CPCB formula. No weather inputs. Future work: real CPCB data, weather inputs.")
