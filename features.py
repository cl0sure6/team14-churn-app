"""Feature preparation shared by train.py and app.py.

The saved model is a scikit-learn Pipeline whose first step calls `engineer`,
so the app can pass raw customer values and get the same preprocessing as in
our Week 3 notebook (Team_14_Week3_Modelling.ipynb, In [2]).
"""
import numpy as np
import pandas as pd

# Raw inputs the app asks for (column names exactly as in the UCI CSV).
RAW_FEATURES = [
    "Call  Failure",
    "Complains",
    "Subscription  Length",
    "Charge  Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age Group",
    "Tariff Plan",
    "Status",
]

# Columns the model sees, in the same order as in the notebook.
MODEL_FEATURES = [
    "Call  Failure",
    "Complains",
    "Subscription  Length",
    "Charge  Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age Group",
    "Average Call Length",
    "Tariff Plan_2",
    "Status_2",
]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Raw customer columns -> the 12 model features.

    - Average Call Length = Seconds of Use / Frequency of use (0 if no calls)
    - Tariff Plan and Status (coded 1/2) -> 0/1 columns, as get_dummies(drop_first=True)
    - log1p on the two right-skewed usage columns
    """
    out = df[RAW_FEATURES].astype(float).copy()
    calls = out["Frequency of use"]
    out["Average Call Length"] = (out["Seconds of Use"] / calls.replace(0, np.nan)).fillna(0)
    out["Tariff Plan_2"] = (out["Tariff Plan"] == 2).astype(int)
    out["Status_2"] = (out["Status"] == 2).astype(int)
    out[["Seconds of Use", "Frequency of use"]] = np.log1p(out[["Seconds of Use", "Frequency of use"]])
    return out[MODEL_FEATURES]
