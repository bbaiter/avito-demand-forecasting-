# src/smoke_test.py
import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
from sklearn.metrics import root_mean_squared_error
from features import AvitoFeatureBuilder

def main():
    print("Loading 50k rows for smoke test...")
    # Берем только первые 50 000 строк
    train = pd.read_csv("../data/train.csv", parse_dates=["activation_date"]).head(50000)
    test = pd.read_csv("../data/test.csv", parse_dates=["activation_date"]).head(2000)
    
    y = train["deal_probability"].values

    print("\n--- Testing Feature Builder ---")
    fb = AvitoFeatureBuilder().fit(train)
    
    X = fb.transform(train)
    X_test = fb.transform(test)
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Test matrix shape: {X_test.shape}")

    print("\n--- Testing LightGBM ---")
    params = dict(
        objective="regression", metric="rmse", learning_rate=0.1,
        num_leaves=31, verbosity=-1, seed=42
    )
    dtrain = lgb.Dataset(X, y)
    model = lgb.train(params, dtrain, num_boost_round=50)
    preds = model.predict(X)
    print(f"Smoke Test RMSE on train: {root_mean_squared_error(y, preds):.5f}")

    print("\n--- Testing joblib save/load (fasttext pickling) ---")
    
    joblib.dump(fb, "../models/smoke_fb.pkl")
    print("Successfully saved builder to pickle!")
    
    loaded_fb = joblib.load("../models/smoke_fb.pkl")
    print("Successfully loaded builder from pickle!")
    
    _ = loaded_fb.transform(test)
    print("Successfully transformed data with loaded builder!")
    
    print("\nALL SMOKE TESTS PASSED!")

if __name__ == "__main__":
    main()