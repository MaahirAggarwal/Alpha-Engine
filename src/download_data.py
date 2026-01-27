import yfinance as yf
import pandas as pd

#read tickers from universe.csv, convert to list
tickersList = pd.read_csv('data/universe.csv', header=None)
tickers = tickersList[0].dropna().astype(str).str.strip()

# add SPY to our list of tickers
tickers = list(tickers) + ["SPY"]

# create variable to hold individual stock data
allStockData = []

# download data for each stock in universe.csv list
for t in tickers:
  stockData = yf.download(t, period = "15y", auto_adjust=True)
  allStockData.append(stockData)

# combine stock data
df = pd.concat(allStockData)

# save the combined DataFrame to a CSV file in data/raw
df.to_csv('data/raw/stock_data.csv', index=True)
