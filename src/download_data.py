import yfinance as yf
import pandas as pd
import os
#read tickers from universe.csv, convert to list
tickersList = pd.read_csv('data/universe.csv', header=None)
tickers = tickersList[0].dropna().astype(str).str.strip()

# add SPY to our list of tickers
tickers = list(tickers) + ["SPY"]

#check if already downloaded data else just read csv and apply changes after
if not os.path.isfile("./data/raw/raw_stock_data.csv"):
    # download data for each stock in universe.csv list 
    # returns pandas DF
    df = yf.download(tickers, period = "15y", auto_adjust=True) 
    df.to_csv("./data/raw/raw_stock_data.csv")
else:
    # reads in csv and converts it to a long format
    print("Reading in dataframe from csv...")
    df = pd.read_csv(
        "./data/raw/raw_stock_data.csv",
        header = [0,1], #first row = field second row = ticker
        index_col=0 #date column
        )

print("Cleaning...")
df.columns.names = ["Field", "Ticker"]
df.index.name = "Date"

long_df = (df.stack("Ticker", future_stack=True).reset_index())

cols = [
    'Date','Ticker','Close','High','Low','Open','Volume'
]

df_clean = long_df.dropna(subset=cols).copy()
df_clean['Date'] = pd.to_datetime(df_clean['Date'])
df_clean = df_clean.sort_values(['Ticker', 'Date']).reset_index(drop=True)
print("Saving...")
df_clean.to_csv("./data/raw/clean_stock_data.csv", index=False)
print("Done :D")