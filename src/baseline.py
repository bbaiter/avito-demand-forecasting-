"""Сухой бейзлайн: LightGBM на сырых категориях + числовых фичах.
Цель: получить первую цифру RMSE и рабочий submission.csv.
Никакого текста, SVD, картинок."""


import numpy as np
import pandas as pd
import lightgbm as lgb
from validation import DATA_DIR, time_split, save_submission
from sklearn.metrics import root_mean_squared_error


SEED = 42
CAT_COLS = [
    "region", "city", "parent_category_name", "category_name",
    "param_1", "param_2", "param_3", "user_type", "image_top_1",
]


def rmse(y_true, y_pred):
    return root_mean_squared_error(y_true, y_pred)

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    out["price_log"] = np.log1p(df["price"].fillna(0))
    out["price_is_missing"] = df["price"].isna().astype(int)


    out["desc_is_missing"] = df["description"].isna().astype(int)
    out["param_2_is_missing"] = df["param_2"].isna().astype(int)
    out["param_3_is_missing"] = df["param_3"].isna().astype(int)
    out["image_top_1_is_missing"] = df["image_top_1"].isna().astype(int)
    
    out["has_image"] = df["image"].notna().astype(int)

    out["title_len"] = df["title"].fillna("").str.len()
    out["desc_len"] = df["description"].fillna("").str.len()
    out["title_words"] = df["title"].fillna("").str.split().str.len()
    out["desc_words"] = df["description"].fillna("").str.split().str.len()

    d = pd.to_datetime(df["activation_date"])
    out["month"] = d.dt.month
    out["day_of_week"] = d.dt.dayofweek
    out["day"] = d.dt.day


    out["item_seq_number"] = df["item_seq_number"]

    for col in CAT_COLS:
        out[col] = df[col].fillna("__missing__").astype(str).astype("category")

    return out



def main():
    print("Loading data")
    train = pd.read_csv(f"{DATA_DIR}/train.csv", parse_dates=["activation_date"])
    test = pd.read_csv(f"{DATA_DIR}/test.csv", parse_dates=["activation_date"])
    print(f"train: {train.shape}, test: {test.shape}")

    past, future = time_split(train)
    X_tr, X_va = build_features(past), build_features(future)
    X_test = build_features(test)

    params = dict(
        objective="regression",
        metric="rmse",
        learning_rate=0.1,
        num_leaves=63,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        min_data_in_leaf=50,
        verbosity=-1,
        seed=SEED,
    )

    dtrain = lgb.Dataset(X_tr, past["deal_probability"])
    dvalid = lgb.Dataset(X_va, future["deal_probability"], reference=dtrain)
    model = lgb.train(params, dtrain, num_boost_round=2000, valid_sets=[dvalid],
                      callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
    pred = np.clip(model.predict(X_va), 0, 1)
    print(f"Temporal holdout RMSE: {rmse(future['deal_probability'], pred):.5f}")
    save_submission(test, model.predict(X_test), DATA_DIR.parent / "src/submission_baseline.csv")


if __name__ == "__main__":
    main()