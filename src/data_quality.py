import yfinance as yf
import pandas as pd

# reads in csv and converts it to a long format
df = pd.read_csv(
    "./data/raw/stock_data.csv",
    header = [0,1], #first row = field second row = ticker
    index_col=0 #date column
    )

df.columns.names = ["Field", "Ticker"]
df.index.name = "Date"

long_df = (df.stack("Ticker", future_stack=True).reset_index())
long_df.to_csv("./data/raw/clean_long.csv", index=False)

#this is how many rows are missing from each column
print(long_df.isna().sum())

fields = ["Open", "High", "Low", "Close", "Volume"]

missing_rows = long_df[long_df[fields].isna().any(axis=1)]

tickers_with_missing = missing_rows["Ticker"].unique()
print(f"tickers missing rows: {len(tickers_with_missing)}\n missing tickers: {tickers_with_missing}")

#this shows missing rows by ticker
missing_by_ticker = (
    missing_rows
    .groupby("Ticker")["Date"]
    .agg(
        n_missing="count",
        dates=lambda x: sorted(x.unique())
    )
)

print(missing_by_ticker)

