import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.autoencoder import Autoencoder
from app.features import FEATURE_NAMES, build_feature_vector, build_features
from app.generator import generate_dataset, sample_transaction
from app.main import app
from app.model import FraudModel, explain

NORMAL = dict(amount=850, hour=13, merchant_category="grocery",
              merchant_name="BigBasket", distance_from_home_km=3,
              device_changed=0, foreign_country=0, online=0, channel="pos",
              city="Pune", home_city="Pune", card_last4="4821",
              card_network="Visa", cardholder_segment="retail",
              password_changed=0, txns_last_hour=0, txns_last_day=3,
              amount_vs_usual=1.1, days_since_last_txn=1)
FRAUD_LIKE = dict(amount=72000, hour=2, merchant_category="electronics",
                  merchant_name="Croma", distance_from_home_km=1900,
                  device_changed=1, foreign_country=1, online=0, channel="pos",
                  city="Dubai", home_city="Pune", card_last4="9034",
                  card_network="Mastercard", cardholder_segment="premium",
                  password_changed=0, txns_last_hour=6,
                  txns_last_day=15, amount_vs_usual=24, days_since_last_txn=18)
TAKEOVER = dict(amount=95000, hour=3, merchant_category="money_transfer",
                merchant_name="IMPS Transfer", distance_from_home_km=280,
                device_changed=1, foreign_country=0, online=1,
                channel="online", city="Delhi", home_city="Jaipur",
                card_last4="2217", card_network="RuPay",
                cardholder_segment="retail", password_changed=1,
                txns_last_hour=5, txns_last_day=14,
                amount_vs_usual=31, days_since_last_txn=21)


@pytest.fixture(scope="module")
def model():
    return FraudModel()


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


# -- data generation ---------------------------------------------------------
def test_dataset_is_reproducible_and_imbalanced():
    a = generate_dataset(5000, fraud_rate=0.008, seed=7)
    b = generate_dataset(5000, fraud_rate=0.008, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert a["is_fraud"].mean() == pytest.approx(0.008, abs=0.002)


def test_sample_transaction_shape():
    rng = np.random.default_rng(1)
    txn = sample_transaction(rng, fraud_probability=1.0)
    assert txn["is_fraud"] == 1
    assert txn["merchant_category"] in {
        "grocery", "fuel", "restaurant", "shopping", "travel",
        "electronics", "pharmacy", "entertainment",
        "cash_withdrawal", "money_transfer"}


def test_card_identity_fields():
    rng = np.random.default_rng(3)
    for _ in range(50):
        txn = sample_transaction(rng, fraud_probability=0.5)
        assert len(txn["card_last4"]) == 4 and txn["card_last4"].isdigit()
        assert txn["card_network"] in {"Visa", "Mastercard", "RuPay"}
        assert txn["cardholder_segment"] in {
            "retail", "premium", "student", "business"}
        assert txn["channel"] in {"online", "pos", "atm"}
        assert txn["merchant_name"] and txn["city"] and txn["home_city"]
        if txn["merchant_category"] == "cash_withdrawal":
            assert txn["channel"] == "atm"
        if txn["foreign_country"]:
            assert txn["city"] != txn["home_city"]


# -- feature engineering ------------------------------------------------------
def test_feature_vector_matches_frame():
    frame = build_features(pd.DataFrame([FRAUD_LIKE]))[FEATURE_NAMES]
    vector = build_feature_vector(FRAUD_LIKE)
    assert len(vector) == len(FEATURE_NAMES)
    np.testing.assert_allclose(vector, frame.to_numpy(dtype=float)[0], rtol=1e-9)


def test_night_and_velocity_features():
    txn = dict(NORMAL, hour=3, txns_last_hour=6, txns_last_day=11)
    feats = build_features(pd.DataFrame([txn])).iloc[0]
    assert feats["is_night"] == 1
    assert feats["velocity_ratio"] == pytest.approx(6 / 12)


def test_identity_features():
    feats = build_features(pd.DataFrame([TAKEOVER])).iloc[0]
    assert feats["channel_online"] == 1
    assert feats["channel_pos"] == 0
    assert feats["city_mismatch"] == 1
    assert feats["password_changed"] == 1
    assert feats["merchant_category_risk"] > 0.5
    normal = build_features(pd.DataFrame([NORMAL])).iloc[0]
    assert normal["city_mismatch"] == 0
    assert normal["merchant_category_risk"] < 0.2


# -- autoencoder ---------------------------------------------------------------
def test_autoencoder_flags_anomalies():
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, size=(800, 6))
    ae = Autoencoder(input_dim=6, hidden_dim=8, bottleneck_dim=3, seed=0)
    history = ae.fit(normal, epochs=30, batch_size=128)
    assert history[-1] < history[0]
    anomaly = np.full((5, 6), 6.0)
    assert ae.reconstruction_error(anomaly).mean() > \
        ae.reconstruction_error(normal[:50]).mean() * 3


def test_autoencoder_save_load(tmp_path):
    ae = Autoencoder(input_dim=4, seed=3)
    path = tmp_path / "ae.npz"
    ae.save(str(path))
    loaded = Autoencoder.load(str(path))
    x = np.random.default_rng(0).normal(size=(3, 4))
    np.testing.assert_allclose(ae.reconstruction_error(x),
                               loaded.reconstruction_error(x))


# -- ensemble decisions ---------------------------------------------------------
def test_normal_transaction_allowed(model):
    result = model.predict_one(NORMAL)
    assert result["decision"] == "allow"
    assert result["risk_score"] < model.review_threshold


def test_fraud_like_transaction_blocked(model):
    result = model.predict_one(FRAUD_LIKE)
    assert result["decision"] == "block"
    assert result["risk_score"] >= model.block_threshold
    assert any("usual spend" in r for r in result["reasons"])


def test_decision_thresholds(model):
    assert model.decide(0.0) == "allow"
    assert model.decide(model.review_threshold) == "review"
    assert model.decide(model.block_threshold) == "block"
    assert model.review_threshold < model.block_threshold


def test_explain_names_signals():
    reasons = explain(FRAUD_LIKE)
    assert any("dubai" in r.lower() for r in reasons)
    assert any("device" in r.lower() for r in reasons)
    assert explain(NORMAL)  # always at least one line
    takeover_reasons = explain(TAKEOVER)
    assert any("password" in r.lower() for r in takeover_reasons)


def test_account_takeover_blocked(model):
    result = model.predict_one(TAKEOVER)
    assert result["decision"] == "block"


def test_metrics_are_real_and_sane(model):
    m = model.metrics["test_metrics_block_decision"]
    for key in ("precision", "recall", "f1", "pr_auc"):
        assert 0.5 < m[key] <= 1.0
    # Accuracy must not be the headline: all-normal already scores ~99.2%.
    assert m["accuracy_if_predict_all_normal"] > 0.98
    assert model.metrics["dataset"]["synthetic"] is True


# -- API ------------------------------------------------------------------------
def test_health_and_metrics_endpoints(client):
    assert client.get("/health").json()["status"] == "ok"
    metrics = client.get("/metrics").json()
    assert "test_metrics_block_decision" in metrics


def test_predict_endpoint(client):
    ok = client.post("/predict", json=NORMAL)
    assert ok.status_code == 200
    assert ok.json()["decision"] == "allow"

    bad = client.post("/predict", json=FRAUD_LIKE)
    assert bad.status_code == 200
    body = bad.json()
    assert body["decision"] == "block"
    assert body["reasons"] and body["latency_ms"] > 0


def test_predict_validation(client):
    assert client.post("/predict", json=dict(NORMAL, amount=-5)).status_code == 422
    assert client.post("/predict", json=dict(NORMAL, hour=25)).status_code == 422
    assert client.post(
        "/predict", json=dict(NORMAL, card_last4="12")).status_code == 422
    assert client.post(
        "/predict", json=dict(NORMAL, channel="phone")).status_code == 422


def test_simulate_and_stats(client):
    before = client.get("/stats").json()["checked"]
    resp = client.post("/simulate?count=10")
    assert resp.status_code == 200
    txns = resp.json()["transactions"]
    assert len(txns) == 10
    assert all(t["decision"] in ("allow", "review", "block") for t in txns)
    assert all(t["card_last4"] and t["merchant_name"] and t["city"]
               and t["channel"] in ("online", "pos", "atm") for t in txns)
    after = client.get("/stats").json()
    assert after["checked"] == before + 10


def test_dashboard_served(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Fraud Detection" in resp.text
