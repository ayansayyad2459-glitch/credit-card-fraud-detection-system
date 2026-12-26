"""Ensemble scoring: XGBoost (supervised ML) + autoencoder (unsupervised DL).

XGBoost learns from labelled fraud examples, so it is good at known fraud
patterns. The autoencoder only ever saw normal transactions, so it flags
anything that does not look normal, including patterns with no labelled
examples. The final score is a weighted blend of the two.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .autoencoder import Autoencoder
from .features import FEATURE_NAMES, build_feature_vector, build_features

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

XGB_WEIGHT = 0.80
AE_WEIGHT = 0.20


class FraudModel:
    def __init__(self):
        self.booster = xgb.Booster()
        self.booster.load_model(str(MODEL_DIR / "xgboost.json"))
        self.autoencoder = Autoencoder.load(str(MODEL_DIR / "autoencoder.npz"))
        config = json.loads((MODEL_DIR / "config.json").read_text())
        self.ae_error_median = config["ae_error_median"]
        self.ae_error_p99 = config["ae_error_p99"]
        self.review_threshold = config["review_threshold"]
        self.block_threshold = config["block_threshold"]
        self.metrics = json.loads((MODEL_DIR / "metrics.json").read_text())

    def _ae_score(self, errors: np.ndarray) -> np.ndarray:
        """Map reconstruction error to 0..1 using normal-traffic percentiles."""
        scale = max(self.ae_error_p99 - self.ae_error_median, 1e-9)
        z = (errors - self.ae_error_median) / scale
        return 1.0 / (1.0 + np.exp(-2.0 * (z - 0.5)))

    def score_frame(self, df: pd.DataFrame) -> dict:
        features = build_features(df)[FEATURE_NAMES]
        dmatrix = xgb.DMatrix(features, feature_names=FEATURE_NAMES)
        xgb_prob = self.booster.predict(dmatrix)
        ae_errors = self.autoencoder.reconstruction_error(features.to_numpy(dtype=float))
        ae_score = self._ae_score(ae_errors)
        ensemble = XGB_WEIGHT * xgb_prob + AE_WEIGHT * ae_score
        return {
            "xgboost_score": xgb_prob,
            "autoencoder_score": ae_score,
            "autoencoder_error": ae_errors,
            "score": ensemble,
        }

    def decide(self, score: float) -> str:
        if score >= self.block_threshold:
            return "block"
        if score >= self.review_threshold:
            return "review"
        return "allow"

    def predict_one(self, txn: dict) -> dict:
        start = time.perf_counter()
        vector = build_feature_vector(txn).reshape(1, -1)
        xgb_prob = float(self.booster.inplace_predict(vector)[0])
        ae_error = self.autoencoder.reconstruction_error(vector)
        ae_score = float(self._ae_score(ae_error)[0])
        score = XGB_WEIGHT * xgb_prob + AE_WEIGHT * ae_score
        latency_ms = (time.perf_counter() - start) * 1000
        return {
            "decision": self.decide(score),
            "risk_score": round(score, 4),
            "xgboost_score": round(xgb_prob, 4),
            "autoencoder_score": round(ae_score, 4),
            "reasons": explain(txn),
            "latency_ms": round(latency_ms, 2),
        }


def explain(txn: dict) -> list[str]:
    """Human-readable risk factors for one transaction.

    These are signal-based explanations: each line names a concrete fact
    about the transaction that pushed the risk up. They are not SHAP values
    and the README says so.
    """
    reasons = []
    amount = float(txn["amount"])
    ratio = float(txn["amount_vs_usual"])
    if ratio >= 8:
        reasons.append(f"Amount is {ratio:.0f}x the cardholder's usual spend")
    elif ratio >= 3:
        reasons.append(f"Amount is {ratio:.1f}x the cardholder's usual spend")
    elif ratio <= 0.15 and int(txn["txns_last_hour"]) >= 5:
        reasons.append("Very small amount with high transaction velocity (card-testing pattern)")

    distance = float(txn["distance_from_home_km"])
    city = txn.get("city", "")
    home_city = txn.get("home_city", "")
    merchant = txn.get("merchant_name", "")
    if int(txn["foreign_country"]):
        reasons.append(
            f"Card used in {city}, outside India (home city {home_city})"
            if city and home_city else "Transaction from a foreign country")
    elif city and home_city and city != home_city and distance >= 150:
        reasons.append(f"Card used in {city}, home city is {home_city}")
    elif distance >= 500:
        reasons.append(f"{distance:,.0f} km from the cardholder's home area")
    elif distance >= 150:
        reasons.append(f"Unusually far from home ({distance:,.0f} km)")

    if int(txn.get("password_changed", 0)):
        reasons.append("Password was changed shortly before this transaction")
    if txn.get("channel") == "atm" and amount >= 20000:
        reasons.append(f"Large ATM cash withdrawal ({merchant or 'ATM'})")
    if int(txn["device_changed"]):
        reasons.append("New device not seen before on this card")
    if int(txn["hour"]) in (0, 1, 2, 3, 4, 5):
        reasons.append(f"Transaction at {int(txn['hour']):02d}:00, outside normal hours")
    if int(txn["txns_last_hour"]) >= 8:
        reasons.append(f"{int(txn['txns_last_hour'])} transactions in the last hour")
    elif int(txn["txns_last_hour"]) >= 4:
        reasons.append(f"Elevated velocity: {int(txn['txns_last_hour'])} transactions in the last hour")
    if amount >= 50000:
        reasons.append(f"High amount (Rs {amount:,.0f})")
    if float(txn["days_since_last_txn"]) >= 20:
        reasons.append("Card was inactive for a long period before this transaction")

    if not reasons:
        reasons.append("No strong risk signals; behaviour matches the cardholder's pattern")
    return reasons[:4]
