"""Feature engineering shared by training and serving.

Keeping this in one place matters: if training and the API build features
differently, the model silently gets inputs it never saw in training.

Card identity fields split into two groups:
  * Real model features: merchant category (one-hot + a category risk score),
    channel (online / POS / ATM), city mismatch (transaction city differs
    from the cardholder's home city) and a recent password change.
  * Display-only fields: masked card number, card network and cardholder
    segment. They make the dashboard read like a real card feed but are not
    fed to the model, and the README says so.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .generator import CHANNELS, MERCHANT_CATEGORIES

RAW_FIELDS = [
    "amount", "hour", "merchant_category", "distance_from_home_km",
    "device_changed", "foreign_country", "online", "txns_last_hour",
    "txns_last_day", "amount_vs_usual", "days_since_last_txn",
    "password_changed", "channel", "city", "home_city",
]

# Prior risk per merchant category, from how fraud concentrates in practice:
# electronics, cash and transfers are cashed out easily; groceries are not.
MERCHANT_CATEGORY_RISK = {
    "grocery": 0.05, "fuel": 0.10, "restaurant": 0.10, "shopping": 0.35,
    "travel": 0.45, "electronics": 0.60, "pharmacy": 0.05,
    "entertainment": 0.40, "cash_withdrawal": 0.55, "money_transfer": 0.65,
}


def _with_defaults(df: pd.DataFrame) -> pd.DataFrame:
    """Fill identity fields for callers that only send the numeric core."""
    df = df.copy()
    if "channel" not in df:
        df["channel"] = np.where(df.get("online", 0) == 1, "online", "pos")
    if "city" not in df:
        df["city"] = ""
    if "home_city" not in df:
        df["home_city"] = ""
    if "password_changed" not in df:
        df["password_changed"] = 0
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transaction fields into model features."""
    df = _with_defaults(df)
    out = pd.DataFrame(index=df.index)
    out["log_amount"] = np.log1p(df["amount"].astype(float))
    out["hour"] = df["hour"].astype(float)
    out["is_night"] = df["hour"].isin([0, 1, 2, 3, 4, 5]).astype(float)
    out["log_distance"] = np.log1p(df["distance_from_home_km"].astype(float))
    out["device_changed"] = df["device_changed"].astype(float)
    out["foreign_country"] = df["foreign_country"].astype(float)
    out["txns_last_hour"] = df["txns_last_hour"].astype(float)
    out["txns_last_day"] = df["txns_last_day"].astype(float)
    out["velocity_ratio"] = df["txns_last_hour"] / (df["txns_last_day"] + 1.0)
    out["log_amount_vs_usual"] = np.log1p(df["amount_vs_usual"].astype(float))
    out["amount_deviation"] = np.abs(np.log(df["amount_vs_usual"].astype(float) + 0.05))
    out["days_since_last_txn"] = np.clip(df["days_since_last_txn"].astype(float), 0, 60)
    out["high_amount_far"] = out["log_amount"] * out["log_distance"] / 10.0
    out["night_and_new_device"] = out["is_night"] * out["device_changed"]
    out["password_changed"] = df["password_changed"].astype(float)
    out["city_mismatch"] = (
        (df["city"] != "") & (df["home_city"] != "") &
        (df["city"] != df["home_city"])).astype(float)
    out["merchant_category_risk"] = df["merchant_category"].map(
        MERCHANT_CATEGORY_RISK).fillna(0.3).astype(float)

    for channel in CHANNELS:
        out[f"channel_{channel}"] = (df["channel"] == channel).astype(float)
    for category in MERCHANT_CATEGORIES:
        out[f"merchant_{category}"] = (df["merchant_category"] == category).astype(float)

    return out


def build_feature_vector(txn: dict) -> np.ndarray:
    """Single-transaction feature vector, in FEATURE_NAMES order.

    The API scores one transaction at a time; going through a pandas
    DataFrame for that adds milliseconds of overhead for no benefit.
    A test asserts this matches build_features exactly.
    """
    amount = float(txn["amount"])
    hour = int(txn["hour"])
    distance = float(txn["distance_from_home_km"])
    ratio = float(txn["amount_vs_usual"])
    channel = txn.get("channel") or ("online" if int(txn.get("online", 0)) else "pos")
    city = txn.get("city", "")
    home_city = txn.get("home_city", "")
    log_amount = np.log1p(amount)
    log_distance = np.log1p(distance)
    is_night = 1.0 if hour in (0, 1, 2, 3, 4, 5) else 0.0
    values = [
        log_amount,
        float(hour),
        is_night,
        log_distance,
        float(txn["device_changed"]),
        float(txn["foreign_country"]),
        float(txn["txns_last_hour"]),
        float(txn["txns_last_day"]),
        float(txn["txns_last_hour"]) / (float(txn["txns_last_day"]) + 1.0),
        np.log1p(ratio),
        abs(np.log(ratio + 0.05)),
        min(float(txn["days_since_last_txn"]), 60.0),
        log_amount * log_distance / 10.0,
        is_night * float(txn["device_changed"]),
        float(txn.get("password_changed", 0)),
        1.0 if city and home_city and city != home_city else 0.0,
        MERCHANT_CATEGORY_RISK.get(txn["merchant_category"], 0.3),
    ]
    values += [1.0 if channel == c else 0.0 for c in CHANNELS]
    values += [1.0 if txn["merchant_category"] == c else 0.0
               for c in MERCHANT_CATEGORIES]
    return np.array(values, dtype=float)


FEATURE_NAMES = list(build_features(pd.DataFrame([{
    "amount": 100.0, "hour": 12, "merchant_category": "grocery",
    "distance_from_home_km": 1.0, "device_changed": 0, "foreign_country": 0,
    "online": 0, "txns_last_hour": 0, "txns_last_day": 1,
    "amount_vs_usual": 1.0, "days_since_last_txn": 1.0,
    "password_changed": 0, "channel": "pos", "city": "Pune", "home_city": "Pune",
}])).columns)
