"""FastAPI backend for the fraud detection dashboard.

Endpoints:
  GET  /              dashboard page
  GET  /health        service + model status
  POST /predict       score one transaction -> allow / review / block + reasons
  POST /simulate      generate and score a batch of demo transactions
  GET  /transactions  recent scored transactions (SQLite log)
  GET  /stats         totals for the dashboard stat row
  GET  /metrics       measured test metrics from training

Every transaction carries a card identity (masked number, network, merchant,
city, channel, cardholder segment). Merchant category risk, channel, city
mismatch and password change are model features; masked number, network and
segment are display fields, as the README states.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .generator import (CARD_NETWORKS, CARDHOLDER_SEGMENTS, CHANNELS,
                        MERCHANT_CATEGORIES, sample_transaction)
from .model import FraudModel

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "transactions_log.db"

app = FastAPI(title="Fraud Detection ML+DL", version="1.1.0")
model = FraudModel()
_rng = np.random.default_rng()


class TransactionIn(BaseModel):
    amount: float = Field(gt=0, le=1_000_000)
    hour: int = Field(ge=0, le=23)
    merchant_category: Literal[tuple(MERCHANT_CATEGORIES)]  # type: ignore[valid-type]
    merchant_name: str = Field(default="", max_length=60)
    distance_from_home_km: float = Field(ge=0, le=20000)
    device_changed: int = Field(ge=0, le=1)
    foreign_country: int = Field(ge=0, le=1)
    online: int = Field(ge=0, le=1)
    channel: Literal[tuple(CHANNELS)] = "pos"  # type: ignore[valid-type]
    city: str = Field(default="", max_length=40)
    home_city: str = Field(default="", max_length=40)
    card_last4: str = Field(default="4821", pattern=r"^\d{4}$")
    card_network: Literal[tuple(CARD_NETWORKS)] = "Visa"  # type: ignore[valid-type]
    cardholder_segment: Literal[tuple(CARDHOLDER_SEGMENTS)] = "retail"  # type: ignore[valid-type]
    password_changed: int = Field(default=0, ge=0, le=1)
    txns_last_hour: int = Field(ge=0, le=200)
    txns_last_day: int = Field(ge=0, le=500)
    amount_vs_usual: float = Field(gt=0, le=1000)
    days_since_last_txn: float = Field(ge=0, le=365)


_IDENTITY_COLUMNS = {
    "merchant_name": "TEXT", "channel": "TEXT", "city": "TEXT",
    "home_city": "TEXT", "card_last4": "TEXT", "card_network": "TEXT",
    "cardholder_segment": "TEXT", "password_changed": "INTEGER",
}


def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS scored_transactions (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               created_at TEXT DEFAULT (datetime('now')),
               amount REAL, hour INTEGER, merchant_category TEXT,
               merchant_name TEXT, channel TEXT, city TEXT, home_city TEXT,
               card_last4 TEXT, card_network TEXT, cardholder_segment TEXT,
               password_changed INTEGER,
               distance_from_home_km REAL, device_changed INTEGER,
               foreign_country INTEGER, online INTEGER,
               txns_last_hour INTEGER, txns_last_day INTEGER,
               amount_vs_usual REAL, days_since_last_txn REAL,
               decision TEXT, risk_score REAL, reasons TEXT,
               source TEXT, actual_fraud INTEGER
           )""")
    # Migrate logs created before card identity fields existed.
    existing = {r[1] for r in conn.execute("PRAGMA table_info(scored_transactions)")}
    for column, kind in _IDENTITY_COLUMNS.items():
        if column not in existing:
            conn.execute(
                f"ALTER TABLE scored_transactions ADD COLUMN {column} {kind}")
    return conn


def _log(txn: dict, result: dict, source: str) -> None:
    conn = _db()
    conn.execute(
        """INSERT INTO scored_transactions
           (amount, hour, merchant_category, merchant_name, channel, city,
            home_city, card_last4, card_network, cardholder_segment,
            password_changed, distance_from_home_km, device_changed,
            foreign_country, online, txns_last_hour, txns_last_day,
            amount_vs_usual, days_since_last_txn,
            decision, risk_score, reasons, source, actual_fraud)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (txn["amount"], txn["hour"], txn["merchant_category"],
         txn.get("merchant_name", ""), txn.get("channel", ""),
         txn.get("city", ""), txn.get("home_city", ""),
         txn.get("card_last4", ""), txn.get("card_network", ""),
         txn.get("cardholder_segment", ""), txn.get("password_changed", 0),
         txn["distance_from_home_km"], txn["device_changed"],
         txn["foreign_country"], txn["online"], txn["txns_last_hour"],
         txn["txns_last_day"], txn["amount_vs_usual"],
         txn["days_since_last_txn"], result["decision"], result["risk_score"],
         " | ".join(result["reasons"]), source, txn.get("is_fraud")))
    conn.commit()
    conn.close()


@app.get("/")
def dashboard():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "models": ["xgboost", "autoencoder"],
            "thresholds": {"review": model.review_threshold,
                           "block": model.block_threshold}}


@app.post("/predict")
def predict(txn: TransactionIn):
    data = txn.model_dump()
    # Keep the legacy online flag consistent with the chosen channel.
    data["online"] = 1 if data["channel"] == "online" else 0
    result = model.predict_one(data)
    _log(data, result, source="manual")
    return {**data, **result}


@app.post("/simulate")
def simulate(count: int = 10):
    """Score a batch of simulated transactions for the live demo feed.

    The simulator's fraud rate (6%) is higher than the training data (0.8%)
    so a short demo shows blocked transactions. Each row carries the true
    label so the dashboard can show caught vs missed honestly.
    """
    count = max(1, min(count, 100))
    results = []
    for _ in range(count):
        txn = sample_transaction(_rng, fraud_probability=0.06)
        result = model.predict_one(txn)
        _log(txn, result, source="simulator")
        results.append({**txn, **result})
    return {"transactions": results}


@app.get("/transactions")
def transactions(limit: int = 50):
    conn = _db()
    rows = conn.execute(
        "SELECT * FROM scored_transactions ORDER BY id DESC LIMIT ?",
        (max(1, min(limit, 200)),)).fetchall()
    conn.close()
    return {"transactions": [dict(r) for r in rows]}


@app.get("/stats")
def stats():
    conn = _db()
    row = conn.execute(
        """SELECT COUNT(*) AS checked,
                  SUM(decision='block') AS blocked,
                  SUM(decision='review') AS review,
                  SUM(CASE WHEN decision='block' THEN amount ELSE 0 END) AS amount_blocked,
                  SUM(CASE WHEN decision IN ('block','review') AND actual_fraud=0
                           THEN 1 ELSE 0 END) AS false_alarms,
                  SUM(CASE WHEN decision='allow' AND actual_fraud=1
                           THEN 1 ELSE 0 END) AS missed_fraud,
                  AVG(risk_score) AS avg_risk
           FROM scored_transactions""").fetchone()
    conn.close()
    return {
        "checked": row["checked"] or 0,
        "blocked": row["blocked"] or 0,
        "review": row["review"] or 0,
        "amount_blocked": round(row["amount_blocked"] or 0, 2),
        "false_alarms": row["false_alarms"] or 0,
        "missed_fraud": row["missed_fraud"] or 0,
        "avg_risk": round(row["avg_risk"] or 0, 4),
    }


@app.get("/metrics")
def metrics():
    return model.metrics
