#data handling
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import json
import joblib

#models
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier 


def test_models(models, param_grids, X_train, X_test, y_train, y_test):
    best_model = None
    best_score = 0
    for model, grid in zip(models, param_grids):
        best_params = {}
        search = RandomizedSearchCV(
            estimator=model, 
            param_distributions=grid, 
            n_iter=2,
            scoring='accuracy', 
            cv=5,
            refit=True # Refits the best estimator on the entire training data by default
        )
        search.fit(X_train, y_train)
        results = pd.DataFrame(search.cv_results_)
        best_model = search.best_estimator_
        test_score = best_model.score(X_test, y_test)

        #set new best model
        if test_score > best_score:
            best_model = model
            best_params = search.best_params_

        #results
        print(f"Model: {model.__class__.__name__}")
        print("Best parameters found: ", search.best_params_)
        print("Best cross-validation score: ", search.best_score_)
        print(f"test score: {test_score}\n")
        print(results)
        
    return best_model, best_params

def main():
    #load data
    df = pd.read_csv('data/processed/features.csv')
    df['Date'] = pd.to_datetime(df['Date'])

    df_clean = df.dropna(subset=['beats_spy_5d']).copy()

    #can change to add the other indicators when we have them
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

    #train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    #create default models
    models = [xgb.XGBClassifier(), RandomForestClassifier()]
    # reads from json to avoid wall of text in code
    param_grids = []
    with open("./src/parameters.json") as js:
        params = json.load(js)
        for i in params["parameters"]:
            param_grids.append(i)

    test_models(models, param_grids, X_train, X_test, y_train, y_test)



if __name__ == "__main__":
    main()


