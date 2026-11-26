# IOCL Panipat AQI Forecasting: Baseline vs ARIMA vs LSTM vs Hybrid

This project forecasts the daily Air Quality Index (AQI) near the IOCL Panipat refinery **7 days ahead**.
It compares four models fairly on the same 2023 test year, picks the best one automatically, and turns
its forecast into a refinery emission-control advisory.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Runs in about 30–60 seconds on a laptop CPU. Every random seed is fixed, so repeated runs give exactly
the same numbers. Tested on Python 3.14. On Python 3.14 the only TensorFlow available was the
2.22.0rc1 release candidate, which is what `requirements.txt` pins.

**Dashboard (optional):** a simple Streamlit page that shows the data, model settings, metrics and forecast.

```bash
python -m dashboard.export_results   # runs the pipeline once and saves dashboard/results.json
streamlit run dashboard/app.py       # opens the dashboard in the browser
```

The dashboard only reads `results.json`, so it needs just `dashboard/requirements.txt` (streamlit, pandas, altair),
not TensorFlow. Re-run the export after changing the models.

**Output (in `outputs/`):**

| File | What it shows |
|---|---|
| `01_eda.png` | AQI over time, average AQI by month, correlation heatmap |
| `02_test_2023.png` | Actual 2023 AQI vs every model's day-1 forecast |
| `03_error_by_horizon.png` | MAE for 1 to 7 days ahead, per model |
| `04_forecast_7day.png` | 1–7 Jan 2024 forecast, bars coloured by CPCB category |
| `metrics.csv` | All test scores for the 4 models |
| `forecast_7day.csv` | 7-day forecast, CPCB category, alert, dominant pollutant, advisory |

## Project structure

```
aqi_forecast/
├── data/IOCL_Panipat_AQI_2018_2023.csv
├── src/
│   ├── settings.py            all fixed settings: paths, dates, window, seeds, CPCB tables, actions
│   ├── step1_prepare_data.py  load, check, season features, split, scale, windows, EDA plot
│   ├── step2_models.py        Baseline, ARIMA, LSTM, Hybrid
│   ├── step3_evaluate.py      metrics, alert scores, plots, best-model choice
│   └── step4_advisory.py      retrain best model, 7-day forecast, refinery advisory
├── dashboard/
│   ├── export_results.py      runs the pipeline, saves results.json
│   ├── app.py                 Streamlit dashboard
│   ├── results.json
│   └── requirements.txt       dashboard-only libraries
├── main.py                    runs Steps 1–4 in order
├── outputs/
├── requirements.txt
└── README.md
```

## Workflow in plain words

**Step 1: Prepare the data.**
- Load the CSV. Stop with a clear error if a column is missing, a day is missing or a value is empty. Fake data is never created.
- Add two season features, sin and cos of the day of the year, so the model knows where in the year a day falls.
- Split by time: **train = 2018–2022**, **test = 2023**. Validation is the last 20% of the training windows. Nothing is ever shuffled across these sets.
- Fit the 0–1 scaler on training years only.
- Cut the data into samples. Each one is 14 past days of the 6 pollutants, AQI, sin and cos, and its target is AQI for the next 7 days.

**Step 2: Four models.**
1. **Baseline:** every future day equals today's AQI.
2. **ARIMA (SARIMAX):**
   - Uses AQI with sin/cos as outside inputs.
   - The order (p,d,q) is picked by the lowest AIC from 18 combinations, using training data only.
   - On 2023 it runs **walk-forward**: each day it forecasts the next 7 days, then adds that day's real value without re-estimating parameters.
3. **LSTM:** LSTM(64) → Dropout(0.2) → Dense(7), with early stopping on the validation set.
4. **Hybrid (main innovation):** ARIMA handles the smooth trend and seasonality, and a second LSTM learns ARIMA's errors.
   - The LSTM's inputs are the 14-day features plus ARIMA's past 14 one-step errors.
   - Its targets are ARIMA's errors for days 1–7.
   - Final forecast = ARIMA forecast + predicted error.
   - The 2023 errors come only from the walk-forward forecasts, so no future data is used.

**Step 3: Evaluate on 2023.**
- MAE, RMSE and R² for day 1 and averaged over days 1–7.
- Alert performance at day 1, where an alert means AQI > 200: precision, recall and CPCB-category accuracy.
- The model with the lowest average MAE is chosen automatically.

**Step 4: Advisory.**
- Retrain the best model on all of 2018–2023 and forecast 1–7 Jan 2024.
- Each day gets its CPCB category and an alert (Yes/No).
- The dominant pollutant is the one with the highest average CPCB sub-index over the last 7 observed days. It is mapped to a refinery action, which is shown on alert days.
- Advisories are **illustrative, not official IOCL procedure**.

## Results (2023 test year, 359 forecast dates)

| Model | MAE day 1 | RMSE day 1 | R² day 1 | MAE avg 1–7 | RMSE avg 1–7 | R² avg 1–7 | Alert precision | Alert recall | Category accuracy |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 22.51 | 28.27 | 0.650 | 22.81 | 28.51 | 0.640 | 0.862 | 0.862 | 0.866 |
| **ARIMA** | **15.86** | **20.02** | **0.824** | **15.95** | **20.13** | **0.821** | 0.886 | 0.919 | 0.905 |
| LSTM | 16.16 | 20.43 | 0.817 | 16.22 | 20.50 | 0.814 | 0.887 | 0.931 | 0.911 |
| Hybrid | 15.95 | 20.19 | 0.821 | 16.03 | 20.29 | 0.818 | **0.888** | **0.938** | **0.914** |

**Best model by average MAE: ARIMA (15.95).**
- **The Hybrid did not beat ARIMA on error**, but it came very close (16.03).
- **The Hybrid has the best alert performance:** highest precision, highest recall (it catches 93.8% of Poor days) and highest category accuracy.
- **All three real models beat the Baseline by about 30%.**

**Why the models are so close:**
- The data is a smooth yearly cycle (worst in Dec–Jan, about 250; best in July, about 130) plus day-to-day noise of about ±20 AQI. That noise looks random.
- Once a model has learned the seasonal cycle, almost nothing predictable is left, so the Hybrid's error-correcting LSTM has little to learn.

**Forecast for 1–7 Jan 2024 (ARIMA):**
- AQI is 256–257 every day: **Poor**, with an alert on all 7 days.
- The dominant pollutant is **PM2.5** (average sub-index 187). The suggested action is to check the FCC regenerator/ESP, sprinkle water on roads and limit coke/catalyst handling.
- SO2, the main refinery gas, has the lowest sub-index (20) in this data.

## Data limitations

- **The data is simulated, not real monitoring data.** All conclusions apply to this dataset only.
- **AQI is clipped:** the minimum, 100.06, appears on 20 days and the maximum, 310.47, on 2 days. It was left as is.
- **AQI does not match the CPCB formula.** It is not the maximum of the pollutant sub-indices. Sub-indices are therefore used only to find the dominant pollutant.
- **The day-to-day noise appears random**, which limits how well any model can do.
- **No weather or event data** is included, such as wind, temperature, rain, stubble burning or Diwali.

## Future work

- Use **real CPCB data** from the Panipat monitoring stations.
- Add **weather inputs**: wind speed and direction, temperature, humidity, boundary-layer height and rainfall.
- Build a **Streamlit dashboard** that shows the daily forecast, alerts and the advisory to refinery staff.
