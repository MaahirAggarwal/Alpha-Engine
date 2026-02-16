import pandas as pd
import numpy as np
import pickle
import os

min_date = "2022-01-01"
max_date = "2024-12-31"

print("=" * 60)
print("ALPHA ENGINE - BACKTEST")
print("=" * 60)

# ============================================
# 1. LOAD MODEL
# ============================================
print("\n[1/5] Loading trained model...")

with open("outputs/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("outputs/model_metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

feature_cols = metadata["feature_cols"]

print("✓ Model loaded")

# ============================================
# 2. LOAD TEST DATA (2022–2024)
# ============================================
print("\n[2/5] Loading test data...")

df = pd.read_csv("data/processed/features.csv")
df["Date"] = pd.to_datetime(df["Date"])

df_test = df[df["Date"] >= min_date].copy()
df_test = df_test[df_test["Date"] <= max_date]


# Drop rows where we don't have forward returns yet
df_test = df_test.dropna(subset=["forward_return_5d"])

print(f"✓ Loaded {len(df_test):,} test rows")
print(f"✓ Date range: {df_test['Date'].min()} to {df_test['Date'].max()}")

# ============================================
# 3. RUN WEEKLY BACKTEST
# ============================================
print("\n[3/5] Running weekly backtest...")

dates = sorted(df_test["Date"].unique())

results = []

for i in range(0, len(dates), 5):
    date = dates[i]
    group = df_test[df_test["Date"] == date].copy()

    X = group[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    probs = model.predict_proba(X)[:, 1]
    group["predicted_proba"] = probs

    top10 = group.sort_values("predicted_proba", ascending=False).head(10)

    strategy_return = top10["forward_return_5d"].mean()
    spy_data = df_test[(df_test["Date"] == date) & (df_test["Ticker"] == "SPY")]
    spy_return = spy_data["forward_return_5d"].mean() if len(spy_data) > 0 else 0

    results.append({
        "Date": date,
        "strategy_return_5d": strategy_return,
        "spy_return_5d": spy_return
    })


results_df = pd.DataFrame(results).sort_values("Date").reset_index(drop=True)



# ============================================
# 4. CUMULATIVE RETURNS
# ============================================
print("\n[4/5] Computing cumulative performance...")

results_df["strategy_cum_return"] = (1 + results_df["strategy_return_5d"]).cumprod() - 1
results_df["spy_cum_return"] = (1 + results_df["spy_return_5d"]).cumprod() - 1

# ============================================
# 5. SAVE RESULTS
# ============================================
print("\n[5/5] Saving backtest results...")

os.makedirs("outputs", exist_ok=True)
results_df.to_csv("outputs/backtest_results.csv", index=False)

final_strategy_return = results_df["strategy_cum_return"].iloc[-1]
final_spy_return = results_df["spy_cum_return"].iloc[-1]

print("\n" + "=" * 60)
print("BACKTEST SUMMARY")
print("=" * 60)
print(f"Our strategy returned: {final_strategy_return*100:.2f}%")
print(f"SPY returned:          {final_spy_return*100:.2f}%")
print("=" * 60)

print("\n✓ Backtest complete!")
print("✓ Results saved to: outputs/backtest_results.csv")
