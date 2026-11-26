"""Run the whole project: Step 1 (data) -> Step 2 (models) -> Step 3 (evaluation) -> Step 4 (advisory)."""

import time

from src.settings import OUTPUT_DIR, DOMINANT_DAYS, ADVISORY_NOTE
from src.step1_prepare_data import prepare_data
from src.step2_models import run_models
from src.step3_evaluate import evaluate
from src.step4_advisory import make_advisory


def header(title):
    """Print a clear section header."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


start = time.time()

header("STEP 1: Load, check, split, scale and window the data")
d = prepare_data()
df = d["df"]
print(f"Rows: {len(df)}  from {df.index[0].date()} to {df.index[-1].date()}")
print(f"Train rows (2018-2022): {d['last_train'] + 1}   Test rows (2023): {len(df) - d['last_train'] - 1}")
print(f"Windows  train {d['X_train'].shape}  val {d['X_val'].shape}  test {d['X_test'].shape}")

header("STEP 2: Train Baseline, ARIMA, LSTM and Hybrid; forecast 2023")
preds, info = run_models(d)
print(f"ARIMA order (p,d,q): {info['arima_order']}   AIC: {info['arima_aic']:.1f}")
print(f"LSTM best epoch: {info['lstm_epoch']}   Hybrid LSTM best epoch: {info['hybrid_epoch']}")

header("STEP 3: Evaluate on 2023 and choose the best model")
metrics, best = evaluate(d, preds)
print(metrics.to_string())
print(f"\nBest model (lowest average MAE over days 1-7): {best}")

header("STEP 4: Retrain best model on 2018-2023, forecast 1-7 Jan 2024, refinery advisory")
table, ranking = make_advisory(best, info, df)
print(f"Average CPCB sub-index, last {DOMINANT_DAYS} observed days:")
print(ranking.round(1).to_string())
print()
print(table.drop(columns="Note").to_string(index=False))
print(f"\nNote: {ADVISORY_NOTE}")

header("DONE")
for f in sorted(OUTPUT_DIR.glob("*")):
    print(f"Saved {f.relative_to(OUTPUT_DIR.parent)}")
print(f"Total time: {time.time() - start:.0f} s")
