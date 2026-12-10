import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from validation import DATA_DIR, time_split


def main():
    rows = pd.read_csv(DATA_DIR / "train.csv", usecols=["activation_date", "deal_probability"])
    past, future = time_split(rows)
    pred = np.full(len(future), past["deal_probability"].mean())
    print(f"Temporal holdout RMSE: {root_mean_squared_error(future['deal_probability'], pred):.5f}")


if __name__ == "__main__":
    main()
