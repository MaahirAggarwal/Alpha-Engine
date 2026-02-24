import pandas as pd
from ta.momentum import RSIIndicator, ROCIndicator
from ta.volume import OnBalanceVolumeIndicator, MFIIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.trend import EMAIndicator, SMAIndicator, MACD

# ============================================
# 1. Load data
# ============================================

df = pd.read_csv(
    "./data/raw/clean_stock_data.csv",
    parse_dates=["Date"]
)

df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
# ============================================
# 2. Add TA indicators per ticker
# ============================================

def add_ta_features(g):
    g = g.copy()

    # Momentum
    g["rsi_14"] = RSIIndicator(g["Close"], 14).rsi()
    g["roc_10"] = ROCIndicator(g["Close"], 10).roc()

    # Volume
    g["obv"] = OnBalanceVolumeIndicator(g["Close"], g["Volume"]).on_balance_volume()
    g["mfi_14"] = MFIIndicator(
        g["High"], g["Low"], g["Close"], g["Volume"], 14
    ).money_flow_index()

    # Volatility
    bb = BollingerBands(g["Close"], 20, 2)
    g["bb_width"] = (bb.bollinger_hband() - bb.bollinger_lband()) / bb.bollinger_mavg()

    g["atr_14"] = AverageTrueRange(
        g["High"], g["Low"], g["Close"], 14
    ).average_true_range()

    # Trend
    g["ema_20"] = EMAIndicator(g["Close"], 20).ema_indicator()
    g["sma_50"] = SMAIndicator(g["Close"], 50).sma_indicator()

    macd = MACD(g["Close"])
    g["macd"] = macd.macd()
    g["macd_diff"] = macd.macd_diff()

    # Returns (still useful)
    g["return_1d"] = g["Close"].pct_change()

    return g

df_list = []

for ticker, g in df.groupby("Ticker"):
    g = add_ta_features(g)
    g["Ticker"] = ticker
    df_list.append(g)

df = pd.concat(df_list, ignore_index=True)
# ============================================
# 3. SPY features
# ============================================
spy = df[df["Ticker"] == "SPY"][["Date", "Close"]].copy()
spy["spy_return_1d"] = spy["Close"].pct_change()

spy["spy_forward_return_5d"] = (
    spy["Close"].pct_change(5).shift(-5)
)

df = df.merge(
    spy[["Date", "spy_return_1d", "spy_forward_return_5d"]],
    on="Date",
    how="left"
)

# ============================================
# 4. Forward returns + label
# ============================================

df["forward_return_5d"] = (
    df.groupby("Ticker")["Close"]
      .pct_change(5)
      .shift(-5)
)

df["beats_spy_5d"] = (
    df["forward_return_5d"] > df["spy_forward_return_5d"]
).astype(int)

# ============================================
# 5. Final cleanup
# ============================================

feature_cols = [
    "rsi_14", "roc_10",
    "obv", "mfi_14",
    "bb_width", "atr_14",
    "ema_20", "sma_50",
    "macd", "macd_diff",
    "return_1d",
    "spy_return_1d"
]

df_final = df.dropna(subset=feature_cols + ["beats_spy_5d"]).copy()

df_final.to_csv(
    "./data/processed/ta_features_with_label.csv",
    index=False
)

print("✓ TA features + beats_spy_5d saved")