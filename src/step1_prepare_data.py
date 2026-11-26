"""Step 1: load and check the data, add season features, split, scale, make windows, plot EDA."""

import matplotlib
matplotlib.use("Agg")  # draw plots to files only (no window needed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.settings import (DATA_FILE, OUTPUT_DIR, REQUIRED_COLUMNS, POLLUTANTS, TARGET,
                          FEATURES, TRAIN_END, TEST_START, TEST_END, WINDOW, HORIZON,
                          VAL_FRACTION)


def load_data():
    """Read the CSV, check it, and return a table indexed by daily Date."""
    df = pd.read_csv(DATA_FILE)
    # Stop with a clear message if any required column is missing
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    # Convert text dates to real dates, sort oldest to newest, use Date as index
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").set_index("Date")
    # City is the same for every row, so it carries no information
    df = df.drop(columns="City")
    # Force a daily calendar: any missing day would appear as an empty row
    df = df.asfreq("D")
    # Stop if there is any missing day or empty value (we never invent data)
    if df.isna().any().any():
        raise ValueError("Data has missing days or empty values; fix the CSV first.")
    return df


def add_season_features(df):
    """Add sin/cos of day-of-year so the model knows the time of year."""
    angle = 2 * np.pi * df.index.day_of_year / 365.25
    df["sin_doy"] = np.sin(angle)
    df["cos_doy"] = np.cos(angle)
    return df


def fit_scaler(df, end_date):
    """Fit a 0-1 MinMaxScaler using only rows up to end_date (no peeking ahead)."""
    scaler = MinMaxScaler()
    scaler.fit(df.loc[:end_date, FEATURES])
    return scaler


def unscale_aqi(values, scaler):
    """Turn scaled AQI values (0-1) back into real AQI units."""
    i = FEATURES.index(TARGET)  # position of AQI among the features
    return np.asarray(values) * scaler.data_range_[i] + scaler.data_min_[i]


def make_windows(features, target, origins):
    """For each origin day t: input = days t-13..t, target = days t+1..t+7."""
    X = np.array([features[t - WINDOW + 1: t + 1] for t in origins])
    y = np.array([target[t + 1: t + 1 + HORIZON] for t in origins])
    return X, y


def plot_eda(df):
    """Save outputs/01_eda.png: AQI over time, monthly average AQI, correlation heatmap."""
    fig = plt.figure(figsize=(14, 9))
    # Panel 1 (top, full width): daily AQI with the 2023 test year shaded
    ax1 = fig.add_subplot(2, 1, 1)
    ax1.plot(df.index, df[TARGET], lw=0.7, color="tab:blue")
    ax1.axvspan(pd.Timestamp(TEST_START), pd.Timestamp(TEST_END), color="grey", alpha=0.2,
                label="Test year (2023)")
    ax1.set_title("Daily AQI, Panipat 2018-2023")
    ax1.set_ylabel("AQI")
    ax1.legend()
    # Panel 2 (bottom left): average AQI for each calendar month
    ax2 = fig.add_subplot(2, 2, 3)
    monthly = df[TARGET].groupby(df.index.month).mean()
    ax2.bar(monthly.index, monthly.values, color="tab:orange")
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax2.set_title("Average AQI by month")
    ax2.set_ylabel("AQI")
    # Panel 3 (bottom right): correlation between pollutants and AQI
    ax3 = fig.add_subplot(2, 2, 4)
    corr = df[POLLUTANTS + [TARGET]].corr()
    im = ax3.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax3.set_xticks(range(len(corr)))
    ax3.set_xticklabels(corr.columns, rotation=45)
    ax3.set_yticks(range(len(corr)))
    ax3.set_yticklabels(corr.columns)
    # Write each correlation number inside its cell
    for r in range(len(corr)):
        for c in range(len(corr)):
            ax3.text(c, r, f"{corr.iloc[r, c]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax3)
    ax3.set_title("Correlation heatmap")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_eda.png", dpi=120)
    plt.close(fig)


def prepare_data():
    """Run all of Step 1 and return everything the models need."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = add_season_features(load_data())
    plot_eda(df)

    # Scaler is fitted on 2018-2022 only, then applied to every row
    scaler = fit_scaler(df, TRAIN_END)
    scaled = scaler.transform(df[FEATURES])
    scaled_aqi = scaled[:, FEATURES.index(TARGET)]

    # Row position of the last training day (2022-12-31)
    last_train = df.index.get_loc(pd.Timestamp(TRAIN_END))
    # Training origins: need 14 past days, and all 7 target days must be <= 2022-12-31
    train_origins = np.arange(WINDOW - 1, last_train - HORIZON + 1)
    # Test origins: from 2022-12-31 so all 7 target days fall inside 2023
    test_origins = np.arange(last_train, len(df) - HORIZON)

    X_trainval, y_trainval = make_windows(scaled, scaled_aqi, train_origins)
    X_test, _ = make_windows(scaled, scaled_aqi, test_origins)
    # Real (unscaled) AQI targets for the test year, used for scoring
    _, y_test = make_windows(scaled, df[TARGET].to_numpy(), test_origins)

    # Validation = last 20% of training windows, in time order (no shuffling)
    n_val = int(len(X_trainval) * VAL_FRACTION)
    return {
        "df": df,
        "scaler": scaler,
        "scaled": scaled,
        "last_train": last_train,
        "train_origins": train_origins,
        "test_origins": test_origins,
        "n_val": n_val,
        "X_train": X_trainval[:-n_val], "y_train": y_trainval[:-n_val],
        "X_val": X_trainval[-n_val:], "y_val": y_trainval[-n_val:],
        "X_test": X_test, "y_test": y_test,
    }

