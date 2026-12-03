# src/train.py
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import root_mean_squared_error
import joblib
from pathlib import Path
from features import AvitoFeatureBuilder

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
SEED = 42

def rmse(y_true, y_pred):
    return root_mean_squared_error(y_true, y_pred)

def main():
    print("Loading data...")
    train = pd.read_csv(f"{DATA_DIR}/train.csv", parse_dates=["activation_date"])
    test = pd.read_csv(f"{DATA_DIR}/test.csv", parse_dates=["activation_date"])

    #cортируем по дате
    train = train.sort_values("activation_date").reset_index(drop=True)
    y = train["deal_probability"].values

    print("Building features...")
    fb = AvitoFeatureBuilder().fit(train)
    X = fb.transform(train)
    X_test = fb.transform(test)
    print(f"Feature matrix shape: {X.shape}")

    params = dict(
        objective="regression", metric="rmse", learning_rate=0.05,
        num_leaves=63, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, min_data_in_leaf=50, verbosity=-1, seed=SEED,
    )


    split_idx = int(len(X) * 0.8)
    X_tr, X_va = X.iloc[:split_idx], X.iloc[split_idx:]
    y_tr, y_va = y[:split_idx], y[split_idx:]

    print(f"Train size: {len(X_tr)}, Validation size: {len(X_va)}")
    
    dtrain = lgb.Dataset(X_tr, y_tr)
    dvalid = lgb.Dataset(X_va, y_va, reference=dtrain)

    model = lgb.train(
        params, dtrain, num_boost_round=3000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)],
    )

    oof_val_preds = model.predict(X_va, num_iteration=model.best_iteration)
    print(f"\nTime-Series Validation RMSE: {rmse(y_va, oof_val_preds):.5f}")

    test_pred = model.predict(X_test, num_iteration=model.best_iteration)

    sub = pd.read_csv(f"{DATA_DIR}/sample_submission.csv")
    sub["deal_probability"] = np.clip(test_pred, 0, 1)
    sub.to_csv(f"{MODEL_DIR}/submission_tfidf.csv", index=False)
    print(f"Saved {MODEL_DIR}/submission_tfidf.csv")
    
    print("Saving feature importance...")
    importance = pd.DataFrame({
        'feature': fb.feature_names,
        'gain': model.feature_importance(importance_type='gain')
    }).sort_values('gain', ascending=False)
    importance.to_csv(f"{MODEL_DIR}/feature_importance.csv", index=False)
    
    # Сохраняем модель для Streamlit
    joblib.dump(fb, f"{MODEL_DIR}/feature_builder.pkl")
    model.save_model(f"{MODEL_DIR}/lgbm_tfidf.txt")

if __name__ == "__main__":
    main()