# src/smoke_test.py
import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
from sklearn.metrics import root_mean_squared_error
from validation import DATA_DIR, MODEL_DIR, time_split
from features import AvitoFeatureBuilder

def main():
    print("Loading 50k rows for smoke test...")
    # Берем только первые 50 000 строк
    train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["activation_date"], nrows=50000)
    test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["activation_date"], nrows=2000)
    
    train, valid = time_split(train)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    y = train["deal_probability"].values

    print("\n--- Testing Feature Builder ---")
    fb = AvitoFeatureBuilder()
    
    X = fb.fit_transform(train)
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
    preds = model.predict(fb.transform(valid)).clip(0, 1)
    print(f"Smoke Test RMSE on holdout: {root_mean_squared_error(valid.deal_probability, preds):.5f}")

    print("\n--- Testing joblib save/load (fasttext pickling) ---")
    
    joblib.dump(fb, MODEL_DIR / "smoke_fb.pkl")
    print("Successfully saved builder to pickle!")
    
    loaded_fb = joblib.load(MODEL_DIR / "smoke_fb.pkl")
    print("Successfully loaded builder from pickle!")
    
    pd.testing.assert_frame_equal(X_test, loaded_fb.transform(test))
    print("Successfully transformed data with loaded builder!")
    
    print("\nALL SMOKE TESTS PASSED!")

if __name__ == "__main__":
    main()