# Alpha Engine

**An end-to-end machine learning and quantitative finance research project for ranking stocks, testing systematic strategies, and visualizing market data.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-EB5E28)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/Data-pandas-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

Alpha Engine was developed by a **five-member team at the UC Davis Machine Learning Student Network** during Winter 2026. The project brings together financial data engineering, machine learning, backtesting, and interactive visualization in a single research workflow.

## At a Glance

| | |
|---|---|
| **Market data** | ~15 years of daily stock prices |
| **Research universe** | 100 selected S&P 500 stocks + SPY benchmark |
| **Primary model** | XGBoost classifier, 11 baseline features |
| **Research objective** | Rank stocks by predicted five-trading-day outperformance relative to SPY |
| **Strategy simulation** | Equally weighted, top-10 selections, rebalanced every five trading days |
| **Interface** | Streamlit dashboard for historical strategy and stock-level exploration |

## What the Project Does

- **Market data pipeline:** Processes daily open, high, low, close, and volume (OHLCV) data sourced through `yfinance`, with data-quality checks and reshaping for multi-stock analysis.
- **Feature engineering:** Computes price momentum, rolling volatility, volume activity, and market-relative indicators. An alternative feature-engineering module explores additional technical indicators.
- **Machine learning:** Trains an XGBoost classifier on a date-based training set to investigate short-horizon stock-ranking signals.
- **Systematic backtesting:** Simulates selecting the 10 highest-ranked candidates every five trading days and calculates portfolio-level research metrics against SPY.
- **Interactive exploration:** Uses Streamlit and Plotly to explore historical strategy performance, risk metrics, ranked stock predictions, and individual-stock views.

## System Architecture

```mermaid
flowchart TD
    A[Yahoo Finance / Committed Price Snapshot] --> B[Data Cleaning & Quality Checks]
    B --> C[Feature Engineering]
    C --> D[XGBoost Model Training]
    D --> E[Historical Stock Predictions]
    E --> F[Top-10 Portfolio Backtest]
    F --> G[Performance & Risk Evaluation]
    E --> H[Streamlit Dashboard]
    G --> H
```

| Stage | Implementation |
|---|---|
| Data preparation | [`src/data_quality.py`](src/data_quality.py) |
| Baseline feature engineering | [`src/features_v2.py`](src/features_v2.py) |
| Alternative technical indicators | [`src/feature_engineering.py`](src/feature_engineering.py) |
| Primary model training | [`src/train_model.py`](src/train_model.py) |
| Additional model experiments | [`src/train_model_v2.py`](src/train_model_v2.py), [`src/model_testing.py`](src/model_testing.py) |
| Strategy simulation | [`src/backtest.py`](src/backtest.py) |
| Evaluation | [`src/evaluate.py`](src/evaluate.py) |
| Interactive dashboard | [`frontend/app.py`](frontend/app.py) |

## Technical Approach

### 1. Market data and features

The project uses daily adjusted price data for a selected universe of 100 S&P 500 constituents and SPY. The tracked price snapshot spans approximately February 2011 to January 2026.

The feature pipeline derives multiple categories of signals:

- **Momentum:** returns over 1-, 5-, 10-, 20-, and 60-day windows.
- **Volatility:** rolling standard deviations of daily returns.
- **Volume:** volume changes and moving-average comparisons.
- **Market-relative behavior:** SPY daily returns and stock returns relative to SPY.

The primary training script selects **11 features**. Separate experimental scripts investigate expanded feature sets and additional technical indicators; those experiments are distinct from the baseline model.

### 2. Modeling and validation

The primary pipeline trains an **XGBoost binary classifier** using a chronological split: observations before January 2022 are used for training, with later observations reserved for testing. The classification task is designed around whether a stock will outperform SPY over the following five trading days.

The repository also includes separate hyperparameter-search experiments. These support model exploration but are not used as evidence of validated live or out-of-sample trading performance.

### 3. Backtesting and evaluation

The historical backtest scores the research universe every five trading days, selects 10 high-ranked candidates, and simulates an equally weighted portfolio. The evaluation scripts calculate metrics such as:

- Cumulative return relative to SPY
- Annualized Sharpe ratio
- Maximum drawdown
- Frequency of weekly outperformance

These are **research and diagnostic outputs**, not a claim of an established trading edge. In particular, the benchmark-alignment logic used to construct the current classification labels is still being refined, so the repository does not present its existing performance figures as validated investment results.

## Streamlit Dashboard

The dashboard in [`frontend/app.py`](frontend/app.py) supports exploration of historical backtest metrics, cumulative return charts, drawdowns, model-ranked stock snapshots, and per-stock predictions.

**Scope:** Rankings are based on saved historical test predictions; they are **not live trade recommendations**. The optional feature-importance visualization currently supports the expanded 17-feature experimental model, rather than the 11-feature baseline.

## Getting Started

### Prerequisites

- Python 3.10 or newer
- pandas 2.1 or newer

### Install

```bash
git clone https://github.com/MaahirAggarwal/Alpha-Engine.git
cd Alpha-Engine

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install pandas numpy yfinance ta scikit-learn xgboost matplotlib seaborn plotly streamlit joblib
```

### Run the primary research pipeline

The repository includes a tracked historical price snapshot at `data/raw/stock_data.csv`, so the primary pipeline does not require a new data download. Run the following from the repository root:

```bash
python src/data_quality.py
python src/features_v2.py
python src/train_model.py
python src/backtest.py
python src/evaluate.py
streamlit run frontend/app.py
```

The pipeline generates processed data, saved model artifacts, predictions, and evaluation files locally. These generated outputs are not committed to Git. The current dependency list is not version-pinned, so exact numerical results may vary across environments and data snapshots.

**Note:** The primary pipeline uses the committed `stock_data.csv` snapshot. The separate `download_data.py` workflow produces different intermediate filenames and is not yet wired directly into the primary pipeline.

## Repository Structure

```text
Alpha-Engine/
├── data/
│   ├── universe.csv
│   ├── raw/stock_data.csv          # Tracked historical price snapshot
│   └── processed/                 # Generated features
├── src/
│   ├── data_quality.py
│   ├── features_v2.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── train_model_v2.py
│   ├── model_testing.py
│   ├── backtest.py
│   ├── evaluate.py
│   └── visualize_data.py
├── frontend/
│   └── app.py                      # Streamlit dashboard
└── outputs/                        # Generated models and reports
```

## Next Steps

The next research and engineering improvements are to:

- Refine the five-day SPY benchmark-label alignment and rerun evaluation.
- Introduce walk-forward validation designed for financial time series.
- Add transaction costs, slippage, and turnover constraints to the portfolio simulation.
- Improve universe construction and explore ranking-oriented model objectives.
- Unify the download and processing workflows with reproducible, pinned dependencies.
- Extend the dashboard and model comparisons.

## Tech Stack

**Python** · pandas · NumPy · yfinance · XGBoost · scikit-learn · Streamlit · Plotly · Matplotlib · `ta`

---

*Built for educational and quantitative research purposes. Alpha Engine is a prototype, not a live trading service or investment recommendation.*
