import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import pickle

st.title("Alpha Engine Dashboard")

#PERSON A

# TO DO: Load the backtest results CSV
# Hint: Use pd.read_csv('../outputs/backtest_results.csv')

# TO DO: Load evaluation metrics CSV

# TO DO: Display 4 metrics in columns using st.columns(4)
# Metrics: Total Return, SPY Return, Sharpe Ratio, Win Rate
# Hint: Use st.metric() inside each column

# TO DO: Create a line chart comparing strategy vs SPY cumulative returns
# Hint: Use plotly.graph_objects.Scatter with 2 traces
# X-axis: Date, Y-axis: cumulative returns * 100



#PERSON B

# TO DO: Load the trained model
# Hint: Use pickle.load() to open '../outputs/model.pkl'

# TO DO: Load test_predictions.csv

# TO DO: Get the latest prediction for each ticker
# Hint: Group by Ticker, then take the last row (.tail(1))

# TO DO: Create a section showing Top 10 stocks
# Display: Ticker and Probability columns
# Hint: Use .nlargest(10, 'predicted_proba') and st.dataframe()

# TO DO: Add a dropdown to select individual stocks
# Hint: Use st.selectbox() with list of tickers

# TO DO: When stock is selected, show:
# - Probability of beating SPY (use st.metric)
# - Prediction (BEATS or UNDERPERFORMS)
# - A progress bar (use st.progress)

# TO DO: Create feature importance bar chart
# Hint: model.feature_importances_ gives you the values
# Use plotly horizontal bar chart