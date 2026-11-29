import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
DATA_DIR = "../data"

train = pd.read_csv(f'{DATA_DIR}/train.csv', usecols=['deal_probability'])
y_true = train['deal_probability'].values

kf = KFold(n_splits = 5,shuffle=True, random_state=52)
oof_naive = np.zeros(len(y_true))

for train_idx, val_idx in kf.split(y_true):
    y_train_fold = y_true[train_idx]
    mean_val = y_train_fold.mean()

    oof_naive[val_idx] = mean_val
naive_rmse = root_mean_squared_error(y_true, oof_naive)
print(f'Наивное среднее RMSE: {naive_rmse}')