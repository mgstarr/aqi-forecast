"""Step 3: score all 4 models on 2023, check alert performance, plot, and pick the best model."""

import matplotlib
matplotlib.use("Agg")  # draw plots to files only (no window needed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             precision_score, recall_score)

from src.settings import OUTPUT_DIR, HORIZON, ALERT_AQI, CPCB_CATEGORIES


def aqi_category(aqi):
    """Return the CPCB category name for one AQI value (upper limit of each band)."""
    for name, _, high, _ in CPCB_CATEGORIES:
        if aqi <= high:
            return name
    return CPCB_CATEGORIES[-1][0]  # above 500 still counts as Severe


def score_model(actual, pred):
    """All metrics for one model. actual and pred have shape (origins, 7)."""
    # Error for each forecast day 1..7
    mae = [mean_absolute_error(actual[:, h], pred[:, h]) for h in range(HORIZON)]
    rmse = [np.sqrt(mean_squared_error(actual[:, h], pred[:, h])) for h in range(HORIZON)]
    r2 = [r2_score(actual[:, h], pred[:, h]) for h in range(HORIZON)]
    # Day-1 alerts: True when AQI is above 200
    true_alert, pred_alert = actual[:, 0] > ALERT_AQI, pred[:, 0] > ALERT_AQI
    true_cat = [aqi_category(a) for a in actual[:, 0]]
    pred_cat = [aqi_category(p) for p in pred[:, 0]]
    row = {
        "MAE_day1": mae[0], "RMSE_day1": rmse[0], "R2_day1": r2[0],
        "MAE_avg": np.mean(mae), "RMSE_avg": np.mean(rmse), "R2_avg": np.mean(r2),
        "Alert_precision": precision_score(true_alert, pred_alert, zero_division=0),
        "Alert_recall": recall_score(true_alert, pred_alert, zero_division=0),
        "Category_accuracy": np.mean(np.array(true_cat) == np.array(pred_cat)),
    }
    return row, mae


def evaluate(d, preds):
    """Score all models, save metrics.csv and 2 plots, return metrics and the best model's name."""
    actual = d["y_test"]
    rows, mae_by_day = {}, {}
    for name, pred in preds.items():
        rows[name], mae_by_day[name] = score_model(actual, pred)
    metrics = pd.DataFrame(rows).T.round(3)
    metrics.index.name = "Model"
    metrics.to_csv(OUTPUT_DIR / "metrics.csv")

    # Dates being forecast on day 1 (the day after each origin)
    dates = d["df"].index[d["test_origins"] + 1]

    # Plot: actual vs every model's day-1 forecast over 2023
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, actual[:, 0], color="black", lw=1.5, label="Actual")
    for name, pred in preds.items():
        ax.plot(dates, pred[:, 0], lw=0.9, alpha=0.8, label=name)
    ax.axhline(ALERT_AQI, color="red", ls="--", lw=1, label="Alert level (200)")
    ax.set_title("2023 test: actual AQI vs day-1 forecasts")
    ax.set_ylabel("AQI")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_test_2023.png", dpi=120)
    plt.close(fig)

    # Plot: MAE for forecast days 1..7
    fig, ax = plt.subplots(figsize=(8, 5))
    days = range(1, HORIZON + 1)
    for name, mae in mae_by_day.items():
        ax.plot(days, mae, marker="o", label=name)
    ax.set_title("Test error by forecast day (2023)")
    ax.set_xlabel("Days ahead")
    ax.set_ylabel("MAE (AQI)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_error_by_horizon.png", dpi=120)
    plt.close(fig)

    # Best model = lowest average MAE over days 1-7
    best = metrics["MAE_avg"].idxmin()
    return metrics, best

