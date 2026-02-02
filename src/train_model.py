import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
import pickle
import os

print("=" * 60)
print("ALPHA ENGINE - MODEL TRAINING")
print("=" * 60)

# ============================================
# 1. LOAD DATA
# ============================================
print("\n[1/6] Loading features...")
df = pd.read_csv('data/processed/features.csv')
df['Date'] = pd.to_datetime(df['Date'])

print(f"✓ Loaded {len(df):,} rows")
print(f"✓ Date range: {df['Date'].min()} to {df['Date'].max()}")
print(f"✓ Number of tickers: {df['Ticker'].nunique()}")

# ============================================
# 2. PREPARE FEATURES AND LABELS
# ============================================
print("\n[2/6] Preparing features and labels...")

# Remove rows where we don't have labels (most recent dates)
df_clean = df.dropna(subset=['beats_spy_5d']).copy()
print(f"✓ Rows with labels: {len(df_clean):,}")

# Define feature columns (everything except Date, Ticker, and labels)
feature_cols = [
    'return_1d', 'return_5d', 'return_10d', 'return_20d', 'return_60d',
    'volatility_20d', 'volatility_60d',
    'volume_change_1d', 'volume_ratio',
    'spy_return_1d', 'excess_return_1d'
]

# Features (X) and Labels (y)
X = df_clean[feature_cols].copy()
y = df_clean['beats_spy_5d'].copy()

# Remove infinity and NaN values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)  # Replace NaN with 0

print(f"✓ Features: {len(feature_cols)} columns")
print(f"✓ Label distribution:")
print(f"  - Beats SPY: {(y==1).sum():,} ({(y==1).mean()*100:.1f}%)")
print(f"  - Doesn't beat SPY: {(y==0).sum():,} ({(y==0).mean()*100:.1f}%)")

# ============================================
# 3. TRAIN/TEST SPLIT (TIME-BASED)
# ============================================
print("\n[3/6] Splitting data (time-based)...")

# Important: Split by DATE to avoid look-ahead bias
# Train: 2011-2021, Test: 2022-2024
split_date = '2022-01-01'

train_mask = df_clean['Date'] < split_date
test_mask = df_clean['Date'] >= split_date

X_train = X[train_mask]
y_train = y[train_mask]
X_test = X[test_mask]
y_test = y[test_mask]

print(f"✓ Train set: {len(X_train):,} rows (before {split_date})")
print(f"✓ Test set: {len(X_test):,} rows ({split_date} onwards)")

# ============================================
# 4. TRAIN MODEL
# ============================================
print("\n[4/6] Training XGBoost model...")

# XGBoost parameters
params = {
    'objective': 'binary:logistic',  # Binary classification
    'max_depth': 6,                   # Tree depth
    'learning_rate': 0.1,             # How fast it learns
    'n_estimators': 100,              # Number of trees
    'random_state': 42,               # Reproducibility
    'eval_metric': 'logloss'
}

model = xgb.XGBClassifier(**params)

# Train the model
model.fit(
    X_train, 
    y_train,
    eval_set=[(X_test, y_test)],
    verbose=False  # Set to True if you want to see training progress
)

print("✓ Model training complete!")

# ============================================
# 5. EVALUATE MODEL
# ============================================
print("\n[5/6] Evaluating model performance...")

# Predictions on test set
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probability of beating SPY

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE ON TEST SET")
print("=" * 60)
print(f"Accuracy:  {accuracy:.3f} ({accuracy*100:.1f}%)")
print(f"Precision: {precision:.3f} (When we predict 'beats SPY', we're right {precision*100:.1f}% of time)")
print(f"Recall:    {recall:.3f} (We catch {recall*100:.1f}% of stocks that actually beat SPY)")
print(f"F1 Score:  {f1:.3f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(f"  True Negatives:  {cm[0,0]:,} (Correctly predicted WON'T beat SPY)")
print(f"  False Positives: {cm[0,1]:,} (Predicted BEATS, actually DOESN'T)")
print(f"  False Negatives: {cm[1,0]:,} (Predicted DOESN'T, actually BEATS)")
print(f"  True Positives:  {cm[1,1]:,} (Correctly predicted BEATS SPY)")

# Feature importance
print("\n" + "=" * 60)
print("TOP 5 MOST IMPORTANT FEATURES")
print("=" * 60)
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

for idx, row in feature_importance.head(5).iterrows():
    print(f"{row['feature']:20s} {row['importance']:.4f}")

# ============================================
# 6. SAVE MODEL
# ============================================
print("\n[6/6] Saving model...")

# Create outputs directory if it doesn't exist
os.makedirs('outputs', exist_ok=True)

# Save the trained model
with open('outputs/model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Save metadata
metadata = {
    'train_samples': len(X_train),
    'test_samples': len(X_test),
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'f1_score': f1,
    'split_date': split_date,
    'feature_cols': feature_cols
}

with open('outputs/model_metadata.pkl', 'wb') as f:
    pickle.dump(metadata, f)

print("✓ Model saved to: outputs/model.pkl")
print("✓ Metadata saved to: outputs/model_metadata.pkl")

# Also save test set predictions for backtesting
test_results = df_clean[test_mask][['Date', 'Ticker', 'Close', 'forward_return_5d', 'beats_spy_5d']].copy()
test_results['predicted_proba'] = y_pred_proba
test_results['predicted_beats_spy'] = y_pred
test_results.to_csv('outputs/test_predictions.csv', index=False)

print("✓ Test predictions saved to: outputs/test_predictions.csv")

print("\n" + "=" * 60)
print("✓ TRAINING COMPLETE!")
print("=" * 60)
print("\nNext steps:")
print("1. Review the metrics above")
print("2. Commit this file to GitHub")
print("3. Person 2 can now start backtesting using outputs/model.pkl")
print("=" * 60)