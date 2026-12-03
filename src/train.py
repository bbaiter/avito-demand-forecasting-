# src/train.py
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error
import joblib

from features import AvitoFeatureBuilder

DATA_DIR = "data"
MODEL_DIR = "models"
N_FOLDS = 5
SEED = 42

def rmse(y_true, y_pred):
    return root_mean_squared_error(y_true, y_pred)

def main():
    print("Loading data...")
    train = pd.read_csv(f"{DATA_DIR}/train.csv", parse_dates=["activation_date"])
    test = pd.read_csv(f"{DATA_DIR}/test.csv", parse_dates=["activation_date"])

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

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        dtrain = lgb.Dataset(X_tr, y_tr)
        dvalid = lgb.Dataset(X_va, y_va, reference=dtrain)

        model = lgb.train(
            params, dtrain, num_boost_round=3000,
            valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)],
        )

        oof[va_idx] = model.predict(X_va, num_iteration=model.best_iteration)
        test_pred += model.predict(X_test, num_iteration=model.best_iteration) / N_FOLDS
        print(f"[fold {fold}] RMSE = {rmse(y_va, oof[va_idx]):.5f}")

    print(f"\nFinal OOF RMSE: {rmse(y, oof):.5f}")

    sub = pd.read_csv(f"{DATA_DIR}/sample_submission.csv")
    sub["deal_probability"] = np.clip(test_pred, 0, 1)
    sub.to_csv(f"{MODEL_DIR}/submission_tfidf.csv", index=False)
    print(f"Saved {MODEL_DIR}/submission_tfidf.csv")
    
    joblib.dump(fb, f"{MODEL_DIR}/feature_builder.pkl")
    model.save_model(f"{MODEL_DIR}/lgbm_tfidf.txt")

if __name__ == "__main__":
    main()