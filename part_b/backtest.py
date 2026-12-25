"""Leakage-aware walk-forward backtest for daily Nifty OHLCV data.

Assumption: after the close on day t, the signal is known. The position enters
at the open of t+1 and exits at the open of t+2. This makes every feature and
every label explicitly time-aligned.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Walk-forward Part B backtest")
parser.add_argument("--data", type=Path, default=ROOT.parent / "part_c" / "data" / "NIFTY_50.csv", help="Daily CSV with date, open, close and volume columns")
parser.add_argument("--trees", type=int, default=500, help="Trees per daily fit (default: 500)")
parser.add_argument("--max-test-rows", type=int, default=None, help="Limit test predictions for a quick installation check")
args = parser.parse_args()
if args.trees < 1 or (args.max_test_rows is not None and args.max_test_rows < 1):
    parser.error("--trees and --max-test-rows must be positive")
FEATURES = ["dist_ma_20", "vol_20", "z_volume_252", "ret_1"]
TEST_FRACTION = 0.30
MIN_TRAIN_OBSERVATIONS = 756  # roughly three years of trading days
COST_PER_SIDE = 0.0005       # 5 bps; set to a justified estimate for the venue


def annualised_sharpe(returns: pd.Series) -> float:
    volatility = returns.std(ddof=1)
    if volatility == 0 or pd.isna(volatility):
        return np.nan
    return returns.mean() / volatility * np.sqrt(252)


df = pd.read_csv(args.data)
df.columns = df.columns.str.strip().str.lower()
df["date"] = pd.to_datetime(df["date"])
df = df.set_index("date").sort_index()
if not df.index.is_unique:
    raise ValueError("Duplicate dates must be resolved before running the backtest.")
if not {"open", "close", "volume"}.issubset(df.columns):
    raise ValueError("Expected open, close, and volume columns.")

# Features available only after the close of date t. All rolling quantities use
# information at or before t; no full-sample statistic is used.
df["ret_1"] = df["close"].pct_change()
df["ma_20"] = df["close"].rolling(20, min_periods=20).mean()
df["dist_ma_20"] = (df["close"] - df["ma_20"]) / df["ma_20"]
df["vol_20"] = df["ret_1"].rolling(20, min_periods=20).std()
volume_mean = df["volume"].rolling(252, min_periods=252).mean()
volume_std = df["volume"].rolling(252, min_periods=252).std()
df["z_volume_252"] = (df["volume"] - volume_mean) / volume_std

# A decision at the close of t cannot earn the close-to-close return of t.
# It enters next open and exits the following open, so this is the target that
# matches the executable holding period.
df["holding_return"] = df["open"].shift(-2) / df["open"].shift(-1) - 1
df["label_end"] = pd.Series(df.index, index=df.index).shift(-2)
model_data = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["holding_return", "label_end"]).copy()
model_data["target"] = (model_data["holding_return"] > 0).astype(int)

# The final contiguous block is never used for design or hyperparameter choice.
test_start = int(len(model_data) * (1 - TEST_FRACTION))
if test_start < MIN_TRAIN_OBSERVATIONS + 1:
    raise ValueError("Not enough history for the chosen training-window requirement.")

predictions = []
test_stop = min(len(model_data), test_start + args.max_test_rows) if args.max_test_rows is not None else len(model_data)
print(f"Running {test_stop - test_start} daily model fits with {args.trees} trees each. This may take several minutes.", flush=True)
for i in range(test_start, test_stop):
    # The immediately preceding label is still unknown at the close of i: its
    # open-to-open holding return ends at the next day's open. Excluding it is
    # a one-observation embargo for this label horizon.
    # Use actual label end dates, since dropping rows with missing features can
    # leave gaps: an observation-count gap alone may not prevent leakage.
    past = model_data.iloc[:i]
    train = past.loc[past["label_end"] <= model_data.index[i]]
    test_row = model_data.iloc[[i]]
    if len(train) < MIN_TRAIN_OBSERVATIONS:
        continue

    model = RandomForestClassifier(
        n_estimators=args.trees,
        min_samples_leaf=10,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[FEATURES], train["target"])
    probability_up = model.predict_proba(test_row[FEATURES])[0, list(model.classes_).index(1)] if 1 in model.classes_ else 0.0
    predictions.append((test_row.index[0], probability_up))

results = pd.DataFrame(predictions, columns=["date", "probability_up"]).set_index("date")
results = results.join(model_data["holding_return"], how="left")
results["signal"] = np.where(results["probability_up"] >= 0.50, 1.0, -1.0)
results["gross_return"] = results["signal"] * results["holding_return"]
results["net_return"] = results["gross_return"] - 2 * COST_PER_SIDE

print(f"Observations in test: {len(results)}")
print(f"Gross annualised Sharpe: {annualised_sharpe(results['gross_return']):.2f}")
print(f"Net annualised Sharpe:   {annualised_sharpe(results['net_return']):.2f}")
print(f"Mean daily turnover:     {results['signal'].diff().abs().div(2).mean():.2%}")
results.to_csv(ROOT / "part_b_results.csv", index_label="date")
print(f"Results saved to {ROOT / 'part_b_results.csv'}")

# Treat these as descriptive test statistics, not proof. Report a confidence
# interval that is robust to serial dependence and do not revise the model after
# inspecting this locked test period.
