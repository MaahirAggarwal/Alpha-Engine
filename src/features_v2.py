import pandas as pd
import numpy as np
import ta
from ta.momentum import RSIIndicator

# Load the cleaned long-format data
print("Loading data...")
df = pd.read_csv("./data/raw/clean_long.csv")
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(['Ticker', 'Date']).reset_index(drop=True)

print(f"Loaded {len(df)} rows for {df['Ticker'].nunique()} tickers")

# ============================================
# 1. CALCULATE RETURNS (Most Important!)
# ============================================
print("\nCalculating returns...")

# Daily return = (Close today - Close yesterday) / Close yesterday
df['return_1d'] = df.groupby('Ticker')['Close'].pct_change()

# ============================================
# 2. MOMENTUM FEATURES
# ============================================
print("Calculating momentum features...")

# Past returns over different windows
df['return_5d'] = df.groupby('Ticker')['Close'].pct_change(periods=5)
df['return_10d'] = df.groupby('Ticker')['Close'].pct_change(periods=10)
df['return_20d'] = df.groupby('Ticker')['Close'].pct_change(periods=20)
df['return_60d'] = df.groupby('Ticker')['Close'].pct_change(periods=60)

df['rsi'] = ta.momentum.RSIIndicator(df['Close']).rsi()

# ============================================
# 3. VOLATILITY FEATURES
# ============================================
print("Calculating volatility features...")

# Rolling standard deviation of returns (measure of risk)
df['volatility_5d'] = df.groupby('Ticker')['return_1d'].transform(
    lambda x: x.rolling(window=5, min_periods=3).std()
)

df['volatility_10d'] = df.groupby('Ticker')['return_1d'].transform(
    lambda x: x.rolling(window=10, min_periods=5).std()
)

df['volatility_20d'] = df.groupby('Ticker')['return_1d'].transform(
    lambda x: x.rolling(window=20, min_periods=10).std()
)

df['volatility_60d'] = df.groupby('Ticker')['return_1d'].transform(
    lambda x: x.rolling(window=60, min_periods=30).std()
)

# ============================================
# 4. VOLUME FEATURES
# ============================================
print("Calculating volume features...")

# Volume change
df['volume_change_1d'] = df.groupby('Ticker')['Volume'].pct_change()

# Average volume (to detect unusual trading activity)
df['avg_volume_20d'] = df.groupby('Ticker')['Volume'].transform(
    lambda x: x.rolling(window=20, min_periods=10).mean()
)

df['avg_volume_10d'] = df.groupby('Ticker')['Volume'].transform(
    lambda x: x.rolling(window=10, min_periods=5).mean()
)

df['avg_volume_5d'] = df.groupby('Ticker')['Volume'].transform(
    lambda x: x.rolling(window=5, min_periods=3).mean()
)

# Volume ratio (current volume / average volume)
df['volume_ratio'] = df['Volume'] / df['avg_volume_20d']

# ============================================
# 5. MARKET BENCHMARK (SPY) FEATURES
# ============================================
print("Calculating market benchmark features...")

# Extract SPY returns
spy_data = df[df['Ticker'] == 'SPY'][['Date', 'return_1d']].copy()
spy_data = spy_data.sort_values("Date")

# 1-day SPY return
spy_data.columns = ['Date', 'spy_return_1d']

# 5-day forward SPY return
spy_data["spy_forward_return_5d"] = (
    spy_data["spy_return_1d"]
    .rolling(window=5)
    .apply(lambda x: (1 + x).prod() - 1, raw=True)
    .shift(-4)  # forward-looking: next 5 trading days
)

# Merge SPY features back to all stocks
df = df.merge(spy_data, on='Date', how='left')

# Excess return (stock return - market return)
df['excess_return_1d'] = df['return_1d'] - df['spy_return_1d']

# ============================================
# 6. FORWARD RETURNS (LABELS FOR ML MODEL)
# ============================================
print("Calculating forward returns (labels)...")

# These are what we're trying to predict
# Forward return = how much will stock return in next N days?
df['forward_return_1d'] = df.groupby('Ticker')['return_1d'].shift(-1)
df['forward_return_5d'] = df.groupby('Ticker')['Close'].pct_change(periods=5).shift(-5)

# Forward SPY return (to calculate if stock beats market)
df['forward_spy_return_5d'] = df.groupby('Ticker')['spy_return_1d'].shift(-1).rolling(5).sum()

# Label: Does stock beat SPY in next 5 days? (1=yes, 0=no)
df['beats_spy_5d'] = (df['forward_return_5d'] > df['forward_spy_return_5d']).astype(int)

# ============================================
# 7. CLEAN UP AND SAVE
# ============================================
print("\nCleaning up...")

# Remove rows with missing features (first 60 days won't have all features)
# But keep rows with missing labels (we can't predict the very recent dates)
feature_cols = [
    'return_1d', 'return_5d', 'return_10d', 'return_20d', 'return_60d',
    'volatility_5d', 'volatility_10d', 'volatility_20d', 'volatility_60d',
    'volume_change_1d', 'volume_ratio', 'avg_volume_20d', 'avg_volume_10d',
    'avg_volume_5d', 'spy_return_1d', 'spy_forward_return_5d', 'excess_return_1d', 'rsi'
]

# Drop rows where features are missing
df_clean = df.dropna(subset=feature_cols).copy()

print(f"\nRows after cleaning: {len(df_clean)} (removed {len(df) - len(df_clean)} rows with missing features)")

# Select columns to keep
columns_to_keep = [
    'Date', 'Ticker', 'Close', 'Volume',
    # Features
    'return_1d', 'return_5d', 'return_10d', 'return_20d', 'return_60d',
    'volatility_5d', 'volatility_10d', 'volatility_20d', 'volatility_60d',
    'volume_change_1d', 'volume_ratio', 'avg_volume_20d', 'avg_volume_10d', 'avg_volume_5d',
    'spy_return_1d', 'spy_forward_return_5d', 'excess_return_1d', 'rsi',
    # Labels
    'forward_return_5d', 'beats_spy_5d'
]

df_final = df_clean[columns_to_keep].copy()

# Save to processed data folder
print("\nSaving features...")
df_final.to_csv("./data/processed/features.csv", index=False)

print(f"\n✓ Feature engineering complete!")
print(f"✓ Saved to: ./data/processed/features.csv")
print(f"✓ Final dataset: {len(df_final)} rows, {len(df_final.columns)} columns")
print(f"\nFeatures created: {len(feature_cols)}")
print(f"Next step: Build ML model to predict 'beats_spy_5d'")
