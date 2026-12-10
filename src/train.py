# src/train.py
import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import root_mean_squared_error
import joblib
from validation import DATA_DIR, MODEL_DIR, save_submission, time_split
from features import AvitoFeatureBuilder

SEED = 42

def rmse(y_true, y_pred):
    return root_mean_squared_error(y_true, y_pred)

def main():
    print("Loading data...")
    train = pd.read_csv(f"{DATA_DIR}/train.csv", parse_dates=["activation_date"])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    past, future = time_split(train)
    fb = AvitoFeatureBuilder()
    X_tr = fb.fit_transform(past)
    X_va = fb.transform(future)
    y_tr, y_va = past["deal_probability"], future["deal_probability"]

    params = dict(
        objective="regression", metric="rmse", learning_rate=0.05,
        num_leaves=63, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, min_data_in_leaf=50, verbosity=-1, seed=SEED,
    )


    dtrain = lgb.Dataset(X_tr, y_tr)
    dvalid = lgb.Dataset(X_va, y_va, reference=dtrain)

    model = lgb.train(
        params, dtrain, num_boost_round=3000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)],
    )

    val_preds = np.clip(model.predict(X_va, num_iteration=model.best_iteration), 0, 1)
    print(f"Temporal holdout RMSE: {rmse(y_va, val_preds):.5f}")
    rounds = model.best_iteration
    del model, fb, X_tr, X_va, dtrain, dvalid, past, future
    gc.collect()


    test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["activation_date"])
    first_test_day = test["activation_date"].min().normalize()
    if test["activation_date"].isna().any():
        raise ValueError("Missing test publication date")
    train = train.loc[train["activation_date"] < first_test_day]
    if train.empty:
        raise ValueError("No training history before the first test day")
    print(f"Final training snapshot: {len(train)} listings before {first_test_day.date()}")
    fb = AvitoFeatureBuilder()
    X = fb.fit_transform(train)
    model = lgb.train(params, lgb.Dataset(X, train["deal_probability"]), num_boost_round=rounds)
    del X
    test_pred = model.predict(fb.transform(test))
    save_submission(test, test_pred, MODEL_DIR / "submission_tfidf.csv")

    print("Saving feature importance...")
    importance = pd.DataFrame({
        'feature': fb.feature_names,
        'gain': model.feature_importance(importance_type='gain')
    }).sort_values('gain', ascending=False)
    importance.to_csv(f"{MODEL_DIR}/feature_importance.csv", index=False)
    
    joblib.dump(fb, f"{MODEL_DIR}/feature_builder.pkl")
    model.save_model(f"{MODEL_DIR}/lgbm_tfidf.txt")

if __name__ == "__main__":
    main()