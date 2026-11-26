"""Run the full pipeline once and save every number the dashboard shows into dashboard/results.json.
Run from the aqi_forecast folder:  python -m dashboard.export_results"""

import json
from pathlib import Path

from src.settings import (WINDOW, HORIZON, SEED, VAL_FRACTION, ALERT_AQI, FEATURES, TARGET,
                          TRAIN_START, TRAIN_END, TEST_START, TEST_END)
from src.step1_prepare_data import prepare_data
from src.step2_models import run_models
from src.step3_evaluate import evaluate, score_model
from src.step4_advisory import make_advisory

OUT_FILE = Path(__file__).resolve().parent / "results.json"

# Same pipeline as main.py
d = prepare_data()
df = d["df"]
preds, info = run_models(d)
metrics, best = evaluate(d, preds)
table, ranking = make_advisory(best, info, df)

# Dates being forecast on day 1 (the day after each test origin)
test_dates = df.index[d["test_origins"] + 1]

results = {
    "data": {
        "rows": len(df),
        "start": str(df.index[0].date()), "end": str(df.index[-1].date()),
        "train_period": f"{TRAIN_START} to {TRAIN_END}", "test_period": f"{TEST_START} to {TEST_END}",
        "train_days": int(d["last_train"] + 1), "test_days": int(len(df) - d["last_train"] - 1),
        "train_windows": len(d["X_train"]), "val_windows": len(d["X_val"]),
        "test_windows": len(d["X_test"]),
        "features": FEATURES, "window": WINDOW, "horizon": HORIZON,
        "val_fraction": VAL_FRACTION, "seed": SEED, "alert_aqi": ALERT_AQI,
        "aqi_min": round(float(df[TARGET].min()), 2), "aqi_max": round(float(df[TARGET].max()), 2),
        "days_at_min": int((df[TARGET] == df[TARGET].min()).sum()),
        "days_at_max": int((df[TARGET] == df[TARGET].max()).sum()),
        # Full daily AQI history for the overview chart
        "history": {"date": [str(x.date()) for x in df.index], "aqi": df[TARGET].round(2).tolist()},
    },
    "params": {
        "arima_order": list(info["arima_order"]), "arima_aic": round(float(info["arima_aic"]), 1),
        "lstm_epoch": info["lstm_epoch"], "hybrid_epoch": info["hybrid_epoch"],
    },
    "metrics": metrics.reset_index().to_dict(orient="records"),
    "best": best,
    # MAE for forecast days 1..7, per model
    "mae_by_day": {m: [round(float(v), 3) for v in score_model(d["y_test"], p)[1]] for m, p in preds.items()},
    # Day-1 forecasts vs actual over 2023
    "test_series": {
        "date": [str(x.date()) for x in test_dates],
        "Actual": d["y_test"][:, 0].round(2).tolist(),
        **{m: p[:, 0].round(2).tolist() for m, p in preds.items()},
    },
    "forecast": table.to_dict(orient="records"),
    "subindex": ranking.round(1).to_dict(),
}

OUT_FILE.write_text(json.dumps(results, indent=1, default=str))
print(f"Saved {OUT_FILE}")
