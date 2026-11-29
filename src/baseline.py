"""Сухой бейзлайн: LightGBM на сырых категориях + числовых фичах.
Цель: получить первую цифру RMSE и рабочий submission.csv.
Никакого текста, SVD, картинок."""


import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error

DATA_DIR = "../data"
SEED = 42
N_FOLDS = 3          # для бейзлайна хватит 3 фолдов
CAT_COLS = [
    "region", "city", "parent_category_name", "category_name",
    "param_1", "param_2", "param_3", "user_type", "image_top_1",
]


def rmse(y_true, y_pred):
    return root_mean_squared_error(y_true, y_pred)

# на основе eda
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    #Логарифм цены + флаг
    out["price_log"] = np.log1p(df["price"].fillna(0))
    out["price_is_missing"] = df["price"].isna().astype(int)

    # param_missing + flag
    out["desc_is_missing"] = df["description"].isna().astype(int)
    out["param_2_is_missing"] = df["param_2"].isna().astype(int)
    out["param_3_is_missing"] = df["param_3"].isna().astype(int)
    out["image_top_1_is_missing"] = df["image_top_1"].isna().astype(int)
    
    # has_image + flag 
    out["has_image"] = df["image"].notna().astype(int)

    # элементарные текстовые признаки
    out["title_len"] = df["title"].fillna("").str.len()
    out["desc_len"] = df["description"].fillna("").str.len()
    out["title_words"] = df["title"].fillna("").str.split().str.len()
    out["desc_words"] = df["description"].fillna("").str.split().str.len()

    # Сезонность
    d = pd.to_datetime(df["activation_date"])
    out["month"] = d.dt.month
    out["day_of_week"] = d.dt.dayofweek
    out["day"] = d.dt.day

    # Числовые
    out["item_seq_number"] = df["item_seq_number"]

    # Категориальные -> в LightGBM передаём как 'category' dtype
    for col in CAT_COLS:
        out[col] = df[col].fillna("__missing__").astype(str).astype("category")

    return out



def main():
    print("Loading data")
    train = pd.read_csv(f"{DATA_DIR}/train.csv", parse_dates=["activation_date"])
    test = pd.read_csv(f"{DATA_DIR}/test.csv", parse_dates=["activation_date"])
    print(f"train: {train.shape}, test: {test.shape}")

    y = train["deal_probability"].values
    X = build_features(train)
    X_test = build_features(test)
    print(f"features: {X.shape}")

    # ВАЖНО: выравниваем категории между train и test
    # (иначе LightGBM будет ругаться на разные наборы категорий)
    for col in CAT_COLS:
        common = set(X[col].cat.categories) & set(X_test[col].cat.categories)
        X[col] = X[col].cat.set_categories(sorted(common))
        X_test[col] = X_test[col].cat.set_categories(sorted(common))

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

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
        dtrain = lgb.Dataset(X.iloc[tr_idx], y[tr_idx])
        dvalid = lgb.Dataset(X.iloc[va_idx], y[va_idx], reference=dtrain)

        model = lgb.train(
            params, dtrain,
            num_boost_round=2000,
            valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
        )
        oof[va_idx] = model.predict(X.iloc[va_idx], num_iteration=model.best_iteration)
        test_pred += model.predict(X_test, num_iteration=model.best_iteration) / N_FOLDS
        print(f"[fold {fold}] RMSE = {rmse(y[va_idx], oof[va_idx]):.5f}")

    print(f"\nfinal RMSE: {rmse(y, oof):.5f}")

    

    # сохраняем submission
    sub = pd.read_csv(f"{DATA_DIR}/sample_submission.csv")
    sub["deal_probability"] = np.clip(test_pred, 0, 1)
    sub.to_csv("submission_baseline.csv", index=False)
    print("Saved submission_baseline.csv")
    print(sub.head())


if __name__ == "__main__":
    main()