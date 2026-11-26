"""All fixed settings for the project live here, so no number is hidden in the code."""

from pathlib import Path

# ---------------- Paths ----------------
# Project root = the folder that contains src/ (one level above this file)
ROOT = Path(__file__).resolve().parent.parent
# Input data file
DATA_FILE = ROOT / "data" / "IOCL_Panipat_AQI_2018_2023.csv"
# Folder where all plots and CSVs are saved
OUTPUT_DIR = ROOT / "outputs"

# ---------------- Dates ----------------
# Training data: 2018 to 2022 (inclusive)
TRAIN_START = "2018-01-01"
TRAIN_END = "2022-12-31"
# Test data: the full year 2023
TEST_START = "2023-01-01"
TEST_END = "2023-12-31"
# Final future forecast period (Step 4)
FORECAST_START = "2024-01-01"

# ---------------- Model settings ----------------
WINDOW = 14          # days of history the model looks at
HORIZON = 7          # days ahead the model predicts
VAL_FRACTION = 0.2   # last 20% of training windows used for validation (early stopping)
SEED = 42            # one seed for Python, NumPy and TensorFlow
ALERT_AQI = 200      # AQI above this = alert (Poor or worse)

# ---------------- Columns ----------------
POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
TARGET = "AQI"
SEASON = ["sin_doy", "cos_doy"]
# Columns that must exist in the CSV
REQUIRED_COLUMNS = ["Date", "City"] + POLLUTANTS + [TARGET]
# Model input features, in this exact order: 6 pollutants, AQI, sin, cos
FEATURES = POLLUTANTS + [TARGET] + SEASON

# ---------------- CPCB AQI categories ----------------
# (name, lowest AQI, highest AQI, plot colour) - official CPCB colours
CPCB_CATEGORIES = [
    ("Good", 0, 50, "#00b050"),
    ("Satisfactory", 51, 100, "#92d050"),
    ("Moderate", 101, 200, "#ffff00"),
    ("Poor", 201, 300, "#ff9900"),
    ("Very Poor", 301, 400, "#ff0000"),
    ("Severe", 401, 500, "#c00000"),
]

# ---------------- CPCB pollutant breakpoints ----------------
# For each pollutant: list of (low conc, high conc, low index, high index).
# Units: ug/m3 for all, except CO in mg/m3. Last band upper value is the
# commonly used extension so that the sub-index stops at 500.
CPCB_BREAKPOINTS = {
    "PM2.5": [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200),
              (90, 120, 200, 300), (120, 250, 300, 400), (250, 380, 400, 500)],
    "PM10": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 250, 100, 200),
             (250, 350, 200, 300), (350, 430, 300, 400), (430, 510, 400, 500)],
    "NO2": [(0, 40, 0, 50), (40, 80, 50, 100), (80, 180, 100, 200),
            (180, 280, 200, 300), (280, 400, 300, 400), (400, 520, 400, 500)],
    "SO2": [(0, 40, 0, 50), (40, 80, 50, 100), (80, 380, 100, 200),
            (380, 800, 200, 300), (800, 1600, 300, 400), (1600, 2400, 400, 500)],
    "CO": [(0, 1, 0, 50), (1, 2, 50, 100), (2, 10, 100, 200),
           (10, 17, 200, 300), (17, 34, 300, 400), (34, 51, 400, 500)],
    "O3": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 168, 100, 200),
           (168, 208, 200, 300), (208, 748, 300, 400), (748, 1000, 400, 500)],
}

# ---------------- Pollutant -> refinery action ----------------
DOMINANT_DAYS = 7  # last observed days used to find the dominant pollutant
ADVISORY_NOTE = "Illustrative, not official IOCL procedure"
NO_ACTION = "No extra action: routine monitoring"
# Illustrative advice only, not official IOCL procedure.
REFINERY_ACTIONS = {
    "SO2": "Check Sulphur Recovery Unit, reduce flaring, use low-sulphur fuel",
    "NO2": "Reduce furnace/heater firing and excess air, check low-NOx burners",
    "PM2.5": "Check FCC regenerator/ESP, sprinkle water on roads, limit coke/catalyst handling",
    "PM10": "Check FCC regenerator/ESP, sprinkle water on roads, limit coke/catalyst handling",
    "CO": "Improve combustion efficiency, check CO boiler",
    "O3": "Control VOC leaks from tanks and loading (LDAR)",
}
