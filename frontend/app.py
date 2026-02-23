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

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import pickle

# Page config
st.set_page_config(page_title="Alpha Engine", layout="wide")

# Title
st.title("🚀 Alpha Engine - ML Stock Selection")
st.markdown("*Predicting stocks that outperform S&P 500*")

# ============================================
# 1. LOAD DATA
# ============================================
@st.cache_data
def load_backtest_results():
    return pd.read_csv('../outputs/backtest_results.csv')

@st.cache_data
def load_evaluation_metrics():
    return pd.read_csv('../outputs/evaluation_metrics.csv')

backtest = load_backtest_results()
metrics = load_evaluation_metrics()

# ============================================
# 2. PERFORMANCE METRICS (TOP SECTION)
# ============================================
st.header("📊 Strategy Performance")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Return", metrics.loc[0, 'Strategy'])
    
with col2:
    st.metric("SPY Return", metrics.loc[0, 'SPY'])
    
with col3:
    st.metric("Sharpe Ratio", metrics.loc[1, 'Strategy'])
    
with col4:
    st.metric("Win Rate", metrics.loc[3, 'Strategy'])

# ============================================
# 3. STRATEGY VS SPY CHART
# ============================================
st.header("Cumulative Returns Over Time")

backtest['Date'] = pd.to_datetime(backtest['Date'])

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=backtest['Date'],
    y=backtest['strategy_cum_return'] * 100,
    mode='lines',
    name='Our Strategy',
    line=dict(color='green', width=3)
))

fig.add_trace(go.Scatter(
    x=backtest['Date'],
    y=backtest['spy_cum_return'] * 100,
    mode='lines',
    name='SPY (Market)',
    line=dict(color='blue', width=3)
))

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Cumulative Return (%)",
    hovermode='x unified',
    height=500,
    showlegend=True
)

st.plotly_chart(fig, use_container_width=True)

# ============================================
# 4. MAX DRAWDOWN INFO
# ============================================
st.header("⚠️ Risk Metrics")

col1, col2 = st.columns(2)

with col1:
    st.metric("Strategy Max Drawdown", metrics.loc[2, 'Strategy'])
    
with col2:
    st.metric("SPY Max Drawdown", metrics.loc[2, 'SPY'])

st.markdown("---")
st.caption("Built with Streamlit | Data: 2022-2024 | Model: XGBoost")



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


# ============================================
# 5. TOP STOCK PICKS
# ============================================
# ============================================
# LOAD MODEL AND PREDICTIONS
# ============================================
@st.cache_resource
def load_model():
    with open('../outputs/model.pkl', 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_test_predictions():
    return pd.read_csv('../outputs/test_predictions.csv')

model = load_model()
predictions = load_test_predictions()

# Get latest predictions per ticker
latest_predictions = predictions.sort_values('Date').groupby('Ticker').tail(1)

st.header("🎯 Top 10 Stock Picks")
st.markdown("*Stocks most likely to beat SPY based on ML model*")

top_10 = latest_predictions.nlargest(10, 'predicted_proba')[['Ticker', 'predicted_proba']]
top_10['predicted_proba'] = (top_10['predicted_proba'] * 100).round(2)
top_10.columns = ['Ticker', 'Probability (%)']
top_10 = top_10.reset_index(drop=True)
top_10.index += 1

st.dataframe(
    top_10,
    use_container_width=True,
    height=400
)

# ============================================
# 6. STOCK SELECTOR
# ============================================
st.header("🔍 Individual Stock Analysis")

tickers = sorted(latest_predictions['Ticker'].unique())
selected_ticker = st.selectbox("Select a stock:", tickers, index=0)

ticker_data = latest_predictions[latest_predictions['Ticker'] == selected_ticker].iloc[0]

col1, col2, col3 = st.columns(3)

with col1:
    prob = ticker_data['predicted_proba'] * 100
    st.metric("Probability of Beating SPY", f"{prob:.1f}%")
    
with col2:
    prediction = "✅ BEATS SPY" if ticker_data['predicted_beats_spy'] == 1 else "❌ UNDERPERFORMS"
    st.metric("Prediction", prediction)
    
with col3:
    actual_return = ticker_data['forward_return_5d'] * 100
    st.metric("Actual 5-Day Return", f"{actual_return:.2f}%")

# Progress bar for probability
st.progress(ticker_data['predicted_proba'])

# ============================================
# 7. FEATURE IMPORTANCE
# ============================================
st.header("📊 Feature Importance")
st.markdown("*Which features matter most to the model?*")

# Get feature importance from model
feature_names = [
    'return_1d', 'return_5d', 'return_10d', 'return_20d', 'return_60d',
    'volatility_20d', 'volatility_60d', 'volume_change_1d', 'volume_ratio',
    'spy_return_1d', 'excess_return_1d'
]

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

fig = go.Figure(go.Bar(
    x=importance_df['Importance'],
    y=importance_df['Feature'],
    orientation='h',
    marker_color='lightblue'
))

fig.update_layout(
    xaxis_title="Importance",
    yaxis_title="Feature",
    height=400,
    showlegend=False
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.caption("Built with Streamlit | Data: 2022-2024 | Model: XGBoost")

