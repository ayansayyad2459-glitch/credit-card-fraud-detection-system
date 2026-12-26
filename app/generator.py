"""Synthetic credit-card transaction generator.

The data is simulated on purpose. The well-known Kaggle credit-card dataset
has anonymised PCA features (V1..V28), which makes it impossible to explain
*why* a transaction was flagged. This generator produces interpretable
features instead: amount, hour, merchant, city, channel, distance from home,
device change, spending velocity and deviation from the cardholder's usual
amount. Every transaction also carries a realistic card identity (masked
number, network, cardholder segment) so the dashboard reads like a real
card-operations feed; the masked number, network and segment are display
fields, while merchant category risk, channel, city mismatch and a recent
password change are real model features.

Fraud is generated as a mixture of three patterns seen in practice:
  1. Stolen card   - physical card used far from home (often another city or
                     country) at electronics / shopping merchants, odd hours.
  2. Card testing  - many tiny online transactions in a short window.
  3. Account takeover - new device, recent password change, then a large
                     online transfer or travel purchase.

Normal and fraud distributions overlap, so the classification problem is not
trivially separable. Everything is seeded and reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MERCHANT_CATEGORIES = [
    "grocery", "fuel", "restaurant", "shopping", "travel",
    "electronics", "pharmacy", "entertainment",
    "cash_withdrawal", "money_transfer",
]

MERCHANTS = {
    "grocery": ["BigBasket", "DMart", "Reliance Fresh", "Blinkit"],
    "fuel": ["Indian Oil", "HP Petrol Pump", "Bharat Petroleum"],
    "restaurant": ["Swiggy", "Zomato", "Domino's Pizza", "Cafe Coffee Day"],
    "shopping": ["Amazon", "Flipkart", "Myntra", "Zara"],
    "travel": ["IRCTC", "MakeMyTrip", "IndiGo", "Uber"],
    "electronics": ["Croma", "Reliance Digital", "Vijay Sales", "Apple Store"],
    "pharmacy": ["Apollo Pharmacy", "PharmEasy", "Netmeds"],
    "entertainment": ["Netflix", "BookMyShow", "Steam", "Spotify"],
    "cash_withdrawal": ["HDFC Bank ATM", "SBI ATM", "ICICI Bank ATM"],
    "money_transfer": ["IMPS Transfer", "NEFT Transfer"],
}

HOME_CITIES = [
    "Pune", "Mumbai", "Delhi", "Bengaluru", "Hyderabad",
    "Chennai", "Ahmedabad", "Jaipur", "Lucknow", "Kochi",
]
FOREIGN_CITIES = ["Dubai", "Singapore", "London", "Bangkok", "Kuala Lumpur"]
CARD_NETWORKS = ["Visa", "Mastercard", "RuPay"]
CARDHOLDER_SEGMENTS = ["retail", "premium", "student", "business"]
CHANNELS = ["online", "pos", "atm"]

# How likely a category is to be an online (card-not-present) transaction.
_ONLINE_PROB = {
    "grocery": 0.45, "fuel": 0.05, "restaurant": 0.65, "shopping": 0.75,
    "travel": 0.85, "electronics": 0.55, "pharmacy": 0.50,
    "entertainment": 0.90, "cash_withdrawal": 0.0, "money_transfer": 1.0,
}


def _card_identity(rng: np.random.Generator, n: int) -> dict:
    return {
        "card_last4": [f"{x:04d}" for x in rng.integers(0, 10000, size=n)],
        "card_network": rng.choice(CARD_NETWORKS, size=n, p=[0.45, 0.35, 0.20]),
        "cardholder_segment": rng.choice(
            CARDHOLDER_SEGMENTS, size=n, p=[0.62, 0.18, 0.12, 0.08]),
        "home_city": rng.choice(HOME_CITIES, size=n),
    }


# Merchants that only make sense on one channel (Netflix at a POS terminal
# would look wrong in the feed).
_ONLINE_ONLY = {"Netflix", "Steam", "Spotify", "IRCTC", "MakeMyTrip",
                "PharmEasy", "Netmeds", "Blinkit", "BigBasket"}
_POS_ONLY = {"Indian Oil", "HP Petrol Pump", "Bharat Petroleum",
             "DMart", "Reliance Fresh", "Cafe Coffee Day", "Zara",
             "Croma", "Vijay Sales", "Apollo Pharmacy", "BookMyShow"}


def _merchant_name(rng: np.random.Generator, category: str, channel: str) -> str:
    options = MERCHANTS[category]
    if channel == "online":
        options = [m for m in options if m not in _POS_ONLY] or options
    elif channel == "pos":
        options = [m for m in options if m not in _ONLINE_ONLY] or options
    return str(rng.choice(options))


def _channel_for(category: str, online: int) -> str:
    if category == "cash_withdrawal":
        return "atm"
    return "online" if online else "pos"


def _normal_transactions(rng: np.random.Generator, n: int) -> pd.DataFrame:
    hour_weights = np.array(
        [1, 0.5, 0.3, 0.3, 0.5, 1, 2, 4, 6, 7, 8, 8,
         9, 8, 7, 7, 8, 9, 9, 8, 7, 5, 3, 2], dtype=float)
    hour_weights /= hour_weights.sum()

    amount = rng.lognormal(mean=6.2, sigma=0.9, size=n)  # median ~490 INR
    amount = np.clip(amount, 20, 60000)
    usual_amount = np.clip(rng.lognormal(mean=6.2, sigma=0.7, size=n), 50, 20000)
    category = rng.choice(
        MERCHANT_CATEGORIES, size=n,
        p=[0.22, 0.11, 0.17, 0.15, 0.06, 0.07, 0.07, 0.07, 0.05, 0.03])
    online_prob = np.array([_ONLINE_PROB[c] for c in category])

    df = pd.DataFrame({
        "amount": amount.round(2),
        "hour": rng.choice(24, size=n, p=hour_weights),
        "merchant_category": category,
        "distance_from_home_km": np.abs(rng.normal(6, 9, size=n)).round(1),
        "device_changed": (rng.random(n) < 0.04).astype(int),
        "foreign_country": (rng.random(n) < 0.015).astype(int),
        "online": (rng.random(n) < online_prob).astype(int),
        "txns_last_hour": rng.poisson(0.6, size=n),
        "txns_last_day": rng.poisson(3.2, size=n),
        "amount_vs_usual": (amount / usual_amount).round(2),
        "days_since_last_txn": np.abs(rng.normal(1.5, 2.0, size=n)).round(1),
        "password_changed": (rng.random(n) < 0.005).astype(int),
        "is_fraud": 0,
    })

    # Legitimate-but-unusual traffic: travel, a big purchase, a new phone.
    # Without this overlap the classes separate perfectly and every metric
    # reads 1.0, which no interviewer would believe.
    unusual = rng.random(n) < 0.035
    k = int(unusual.sum())
    if k:
        df.loc[unusual, "distance_from_home_km"] = np.abs(
            rng.normal(700, 800, size=k)).round(1)
        df.loc[unusual, "foreign_country"] = (rng.random(k) < 0.4).astype(int)
        df.loc[unusual, "device_changed"] = (rng.random(k) < 0.35).astype(int)
        df.loc[unusual, "password_changed"] = (rng.random(k) < 0.10).astype(int)
        df.loc[unusual, "amount"] = np.clip(
            rng.lognormal(8.8, 1.0, size=k), 500, 120000).round(2)
        df.loc[unusual, "amount_vs_usual"] = rng.lognormal(1.8, 0.9, size=k).round(2)
        df.loc[unusual, "hour"] = rng.integers(0, 24, size=k)
        df.loc[unusual, "txns_last_hour"] = rng.poisson(2.5, size=k)
        df.loc[unusual, "txns_last_day"] = rng.poisson(8, size=k)
        df.loc[unusual, "merchant_category"] = rng.choice(
            ["travel", "electronics", "shopping", "restaurant"], size=k)
        df.loc[unusual, "online"] = (rng.random(k) < 0.6).astype(int)

    identity = _card_identity(rng, n)
    for key, values in identity.items():
        df[key] = values
    df["channel"] = [_channel_for(c, o) for c, o in
                     zip(df["merchant_category"], df["online"])]
    df["merchant_name"] = [_merchant_name(rng, c, ch) for c, ch in
                           zip(df["merchant_category"], df["channel"])]
    # City follows the geography signals: foreign flag -> foreign city,
    # far from home -> another Indian city, otherwise the home city.
    cities = []
    for home, foreign, distance in zip(
            df["home_city"], df["foreign_country"], df["distance_from_home_km"]):
        if foreign:
            cities.append(str(rng.choice(FOREIGN_CITIES)))
        elif distance >= 150:
            cities.append(str(rng.choice([c for c in HOME_CITIES if c != home])))
        else:
            cities.append(home)
    df["city"] = cities
    return df


def _fraud_transactions(rng: np.random.Generator, n: int) -> pd.DataFrame:
    pattern = rng.choice(3, size=n, p=[0.45, 0.30, 0.25])
    rows = []

    for p in pattern:
        home_city = str(rng.choice(HOME_CITIES))
        if p == 0:  # stolen card: physical card, another city, big-ticket store
            amount = float(np.clip(rng.lognormal(9.3, 0.8), 500, 150000))
            foreign = int(rng.random() < 0.35)
            category = str(rng.choice(
                ["electronics", "shopping", "travel", "cash_withdrawal"]))
            online = 1 if category in ("travel",) and rng.random() < 0.5 else 0
            row = dict(
                amount=round(amount, 2),
                hour=int(rng.choice([0, 1, 2, 3, 4, 22, 23, 12, 15])),
                merchant_category=category,
                distance_from_home_km=round(float(abs(rng.normal(450, 500))), 1),
                device_changed=int(rng.random() < 0.75),
                foreign_country=foreign,
                online=online,
                txns_last_hour=int(rng.poisson(3.5)),
                txns_last_day=int(rng.poisson(9)),
                amount_vs_usual=round(float(rng.lognormal(2.2, 0.8)), 2),
                days_since_last_txn=round(float(abs(rng.normal(6, 6))), 1),
                password_changed=0,
                city=(str(rng.choice(FOREIGN_CITIES)) if foreign else
                      str(rng.choice([c for c in HOME_CITIES if c != home_city]))),
            )
        elif p == 1:  # card testing: tiny online amounts, high velocity
            amount = float(np.clip(rng.lognormal(3.6, 0.7), 10, 800))
            foreign = int(rng.random() < 0.45)
            row = dict(
                amount=round(amount, 2),
                hour=int(rng.integers(0, 24)),
                merchant_category=str(rng.choice(
                    ["entertainment", "shopping", "electronics"])),
                distance_from_home_km=round(float(abs(rng.normal(300, 600))), 1),
                device_changed=int(rng.random() < 0.85),
                foreign_country=foreign,
                online=1,
                txns_last_hour=int(rng.poisson(11)),
                txns_last_day=int(rng.poisson(22)),
                amount_vs_usual=round(float(rng.lognormal(-1.6, 0.7)), 2),
                days_since_last_txn=round(float(abs(rng.normal(9, 8))), 1),
                password_changed=0,
                city=(str(rng.choice(FOREIGN_CITIES)) if foreign else
                      str(rng.choice(HOME_CITIES))),
            )
        else:  # account takeover: new device + password change + big transfer
            amount = float(np.clip(rng.lognormal(8.6, 0.9), 300, 120000))
            foreign = int(rng.random() < 0.6)
            row = dict(
                amount=round(amount, 2),
                hour=int(rng.choice([1, 2, 3, 4, 5, 23, 14, 18])),
                merchant_category=str(rng.choice(
                    ["money_transfer", "travel", "electronics", "shopping"])),
                distance_from_home_km=round(float(abs(rng.normal(900, 900))), 1),
                device_changed=1,
                foreign_country=foreign,
                online=1,
                txns_last_hour=int(rng.poisson(5)),
                txns_last_day=int(rng.poisson(14)),
                amount_vs_usual=round(float(rng.lognormal(2.6, 0.9)), 2),
                days_since_last_txn=round(float(abs(rng.normal(14, 12))), 1),
                password_changed=int(rng.random() < 0.8),
                city=(str(rng.choice(FOREIGN_CITIES)) if foreign else
                      str(rng.choice([c for c in HOME_CITIES if c != home_city]))),
            )
        # Some fraud is deliberately low-key: modest amount, daytime, near
        # home. These are the cases a real system misses, and they keep the
        # measured recall honest instead of a suspicious 100%.
        if rng.random() < 0.22:
            row["amount"] = round(float(np.clip(rng.lognormal(7.0, 0.9), 100, 20000)), 2)
            row["hour"] = int(rng.choice([9, 11, 13, 15, 17, 19, 21]))
            row["distance_from_home_km"] = round(float(abs(rng.normal(60, 120))), 1)
            row["foreign_country"] = 0
            row["amount_vs_usual"] = round(float(rng.lognormal(0.9, 0.8)), 2)
            row["txns_last_hour"] = int(rng.poisson(1.8))
            row["txns_last_day"] = int(rng.poisson(6))
            row["merchant_category"] = str(rng.choice(MERCHANT_CATEGORIES))
            row["password_changed"] = 0
            row["city"] = home_city if rng.random() < 0.7 else str(
                rng.choice([c for c in HOME_CITIES if c != home_city]))
            row["online"] = int(rng.random() < _ONLINE_PROB[row["merchant_category"]])

        identity = _card_identity(rng, 1)
        row["card_last4"] = identity["card_last4"][0]
        row["card_network"] = str(identity["card_network"][0])
        row["cardholder_segment"] = str(identity["cardholder_segment"][0])
        row["home_city"] = home_city
        row["channel"] = _channel_for(row["merchant_category"], row["online"])
        row["merchant_name"] = _merchant_name(
            rng, row["merchant_category"], row["channel"])
        row["is_fraud"] = 1
        rows.append(row)

    return pd.DataFrame(rows)


def generate_dataset(n_total: int = 60000, fraud_rate: float = 0.008,
                     seed: int = 42) -> pd.DataFrame:
    """Generate a shuffled, labelled transaction dataset."""
    rng = np.random.default_rng(seed)
    n_fraud = int(n_total * fraud_rate)
    df = pd.concat(
        [_normal_transactions(rng, n_total - n_fraud),
         _fraud_transactions(rng, n_fraud)],
        ignore_index=True,
    )
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def sample_transaction(rng: np.random.Generator, fraud_probability: float = 0.06) -> dict:
    """Sample one transaction for the live demo simulator.

    The simulator uses a much higher fraud rate than reality (6% instead of
    0.8%) so that a short demo actually shows blocked transactions.
    """
    if rng.random() < fraud_probability:
        row = _fraud_transactions(rng, 1).iloc[0]
    else:
        row = _normal_transactions(rng, 1).iloc[0]
    txn = row.to_dict()
    for key in ("hour", "device_changed", "foreign_country", "online",
                "txns_last_hour", "txns_last_day", "password_changed", "is_fraud"):
        txn[key] = int(txn[key])
    txn["amount"] = float(txn["amount"])
    return txn
