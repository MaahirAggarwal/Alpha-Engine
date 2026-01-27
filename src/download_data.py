

tickersForTraining = #tickers from data/universe.csv

#download SPY benchmark data
spy = yf.download("SPY", period = "15y", auto_adjust=True)

allStockData = []
# download data for each stock in universe.csv list
for ticker in tickersForTraining
  stockData = yf.download(ticker, period = "15y", auto_adjust=True)
  allStockData.append(stockData)
  
#combine stock data
combined_df = pd.concat(allStockData)
