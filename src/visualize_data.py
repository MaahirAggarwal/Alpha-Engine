import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create charts folder
os.makedirs('outputs/charts', exist_ok=True)

print("Loading data...")
df = pd.read_csv('data/processed/features.csv')
df['Date'] = pd.to_datetime(df['Date'])

print(f"Loaded {len(df):,} rows")

# ============================================
# CHART 1: Distribution of Daily Returns
# ============================================
print("Creating Chart 1: Return Distribution...")

plt.figure(figsize=(12, 6))
plt.hist(df['return_1d'].dropna(), bins=100, edgecolor='black', alpha=0.7)
plt.title('Distribution of Daily Stock Returns', fontsize=16, fontweight='bold')
plt.xlabel('Daily Return (%)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Return')
plt.grid(axis='y', alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('outputs/charts/return_distribution.png', dpi=300)
plt.close()

print("✓ Saved: outputs/charts/return_distribution.png")

# ============================================
# CHART 2: SPY Price Over Time
# ============================================
print("Creating Chart 2: SPY Price Over Time...")

spy_data = df[df['Ticker'] == 'SPY'][['Date', 'Close']].copy()
spy_data = spy_data.sort_values('Date')

plt.figure(figsize=(14, 6))
plt.plot(spy_data['Date'], spy_data['Close'], linewidth=2, color='blue')
plt.title('S&P 500 (SPY) Price Over Time', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/charts/spy_price_over_time.png', dpi=300)
plt.close()

print("✓ Saved: outputs/charts/spy_price_over_time.png")

# ============================================
# CHART 3: Average Returns by Ticker (Top/Bottom 10)
# ============================================
print("Creating Chart 3: Average Returns by Ticker...")

avg_returns = df.groupby('Ticker')['return_1d'].mean().sort_values()

# Get top 10 and bottom 10
top_10 = avg_returns.tail(10)
bottom_10 = avg_returns.head(10)
combined = pd.concat([bottom_10, top_10])

plt.figure(figsize=(12, 8))
colors = ['red' if x < 0 else 'green' for x in combined.values]
plt.barh(range(len(combined)), combined.values, color=colors, alpha=0.7, edgecolor='black')
plt.yticks(range(len(combined)), combined.index)
plt.title('Average Daily Returns: Top 10 vs Bottom 10 Stocks', fontsize=16, fontweight='bold')
plt.xlabel('Average Daily Return', fontsize=12)
plt.ylabel('Ticker', fontsize=12)
plt.axvline(x=0, color='black', linestyle='-', linewidth=1)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/charts/avg_returns_by_ticker.png', dpi=300)
plt.close()

print("✓ Saved: outputs/charts/avg_returns_by_ticker.png")

# ============================================
# CHART 4: Feature Correlation Heatmap
# ============================================
print("Creating Chart 4: Feature Correlation Heatmap...")

feature_cols = [
    'return_1d', 'return_5d', 'return_10d', 'return_20d', 'return_60d',
    'volatility_20d', 'volatility_60d',
    'volume_change_1d', 'volume_ratio',
    'spy_return_1d', 'excess_return_1d'
]

# Calculate correlation matrix
correlation = df[feature_cols].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm',
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('outputs/charts/correlation_heatmap.png', dpi=300)
plt.close()

print("✓ Saved: outputs/charts/correlation_heatmap.png")

# ============================================
# SUMMARY
# ============================================
print("\n" + "="*60)
print("✓ ALL CHARTS CREATED SUCCESSFULLY!")
print("="*60)
print("\nCharts saved in: outputs/charts/")
print("  1. return_distribution.png")
print("  2. spy_price_over_time.png")
print("  3. avg_returns_by_ticker.png")
print("  4. correlation_heatmap.png")
print("\nNext: Commit visualize_data.py to GitHub (NOT the chart files)")
print("="*60)