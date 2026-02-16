import pandas as pd
import numpy as np
import os

print("=" * 60)
print("ALPHA ENGINE - EVALUATION")
print("=" * 60)

# 1. Load backtest results
print("\n[1/4] Loading backtest results...")
results_df = pd.read_csv('outputs/backtest_results.csv')
results_df['Date'] = pd.to_datetime(results_df['Date'])
print(f"✓ Loaded {len(results_df)} backtest periods.")

# 2. Calculate Metrics
print("\n[2/4] Calculating performance metrics...")

def calculate_metrics(returns_series, cum_returns_series, annual_periods=52):
    # Total Return
    total_return = cum_returns_series.iloc[-1]

    # Sharpe Ratio (assuming 0 risk-free rate)
    # Annualize based on weekly returns (52 weeks in a year)
    avg_return = returns_series.mean()
    std_dev_return = returns_series.std()
    sharpe_ratio = (avg_return / std_dev_return) * np.sqrt(annual_periods) if std_dev_return != 0 else np.nan

    # Max Drawdown
    # Calculate peak equity
    cumulative_returns_plus_one = (1 + returns_series).cumprod()
    peak = cumulative_returns_plus_one.expanding(min_periods=1).max()
    drawdown = (cumulative_returns_plus_one - peak) / peak
    max_drawdown = drawdown.min()

    return total_return, sharpe_ratio, max_drawdown

# Calculate metrics for Strategy
strategy_total_return, strategy_sharpe_ratio, strategy_max_drawdown = calculate_metrics(
    results_df['strategy_return_5d'], results_df['strategy_cum_return']
)

# Calculate metrics for SPY
spy_total_return, spy_sharpe_ratio, spy_max_drawdown = calculate_metrics(
    results_df['spy_return_5d'], results_df['spy_cum_return']
)

# Win Rate (% of weeks strategy beats SPY)
win_rate = (results_df['strategy_return_5d'] > results_df['spy_return_5d']).mean()

# 3. Create Comparison Table
print("\n[3/4] Creating comparison table...")
comparison_table = pd.DataFrame({
    'Metric': ['Total Return', 'Sharpe Ratio (Annualized)', 'Max Drawdown', 'Win Rate vs SPY'],
    'Strategy': [f'{strategy_total_return:.2%}', f'{strategy_sharpe_ratio:.2f}', f'{strategy_max_drawdown:.2%}', f'{win_rate:.2%}'],
    'SPY': [f'{spy_total_return:.2%}', f'{spy_sharpe_ratio:.2f}', f'{spy_max_drawdown:.2%}', 'N/A']
})

print("\nComparison of Strategy vs. SPY:")
print(comparison_table.to_string(index=False))

# 4. Save to CSV
print("\n[4/4] Saving evaluation metrics to CSV...")
output_path = 'outputs/evaluation_metrics.csv'
comparison_table.to_csv(output_path, index=False)
print(f"✓ Evaluation metrics saved to: {output_path}")

print("\n" + "=" * 60)
print("✓ EVALUATION COMPLETE!")
print("=" * 60)
