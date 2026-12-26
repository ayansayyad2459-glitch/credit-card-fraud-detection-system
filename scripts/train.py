"""Train XGBoost + autoencoder, tune thresholds, measure real metrics.

Run from the project root:  python scripts/train.py

Method, briefly:
  * 60,000 synthetic transactions, 0.8% fraud (realistic imbalance).
  * Stratified split: 70% train / 15% validation / 15% test.
  * XGBoost trained with scale_pos_weight so the rare fraud class counts.
  * Autoencoder trained only on normal transactions from the train split.
  * Ensemble thresholds tuned on validation, then frozen.
  * All reported metrics measured once on the untouched test split.
  * Accuracy is reported only to show why it is misleading here: predicting
    "not fraud" for everything already scores about 99.2%.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.autoencoder import Autoencoder          # noqa: E402
from app.features import FEATURE_NAMES, build_feature_vector, build_features  # noqa: E402
from app.generator import generate_dataset       # noqa: E402
from app.model import AE_WEIGHT, XGB_WEIGHT      # noqa: E402

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)


def ae_to_score(errors, median, p99):
    scale = max(p99 - median, 1e-9)
    z = (errors - median) / scale
    return 1.0 / (1.0 + np.exp(-2.0 * (z - 0.5)))


def main() -> None:
    print("Generating dataset ...")
    df = generate_dataset(n_total=60000, fraud_rate=0.008, seed=42)
    print(f"  {len(df):,} transactions, {df['is_fraud'].sum()} fraud "
          f"({df['is_fraud'].mean() * 100:.2f}%)")
    df.to_csv(ROOT / "data" / "transactions.csv", index=False)

    train, rest = train_test_split(df, test_size=0.30, random_state=42,
                                   stratify=df["is_fraud"])
    valid, test = train_test_split(rest, test_size=0.50, random_state=42,
                                   stratify=rest["is_fraud"])
    print(f"  train {len(train):,} / validation {len(valid):,} / test {len(test):,}")

    x_train = build_features(train)[FEATURE_NAMES]
    x_valid = build_features(valid)[FEATURE_NAMES]
    x_test = build_features(test)[FEATURE_NAMES]
    y_train, y_valid, y_test = train["is_fraud"], valid["is_fraud"], test["is_fraud"]

    # ---- XGBoost (supervised ML) -------------------------------------------
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    print(f"Training XGBoost (scale_pos_weight={neg / pos:.1f}) ...")
    booster = xgb.train(
        params={
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "max_depth": 5,
            "eta": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "scale_pos_weight": neg / pos,
            "seed": 42,
        },
        dtrain=xgb.DMatrix(x_train, label=y_train, feature_names=FEATURE_NAMES),
        num_boost_round=900,
        evals=[(xgb.DMatrix(x_valid, label=y_valid, feature_names=FEATURE_NAMES), "valid")],
        early_stopping_rounds=40,
        verbose_eval=False,
    )
    print(f"  best iteration: {booster.best_iteration}")

    # ---- Autoencoder (unsupervised DL, normal transactions only) -----------
    print("Training autoencoder on normal transactions only ...")
    normal_train = x_train[y_train.values == 0].to_numpy(dtype=float)
    autoencoder = Autoencoder(input_dim=len(FEATURE_NAMES), hidden_dim=14,
                              bottleneck_dim=6, seed=42)
    history = autoencoder.fit(normal_train, epochs=60, batch_size=256, lr=0.005)
    print(f"  reconstruction loss {history[0]:.4f} -> {history[-1]:.4f}")

    # Calibration of the autoencoder score uses normal validation traffic.
    valid_errors = autoencoder.reconstruction_error(x_valid.to_numpy(dtype=float))
    normal_valid_errors = valid_errors[y_valid.values == 0]
    ae_median = float(np.median(normal_valid_errors))
    ae_p99 = float(np.percentile(normal_valid_errors, 99))

    def ensemble_scores(x: pd.DataFrame) -> np.ndarray:
        xgb_prob = booster.predict(xgb.DMatrix(x, feature_names=FEATURE_NAMES))
        ae_score = ae_to_score(
            autoencoder.reconstruction_error(x.to_numpy(dtype=float)), ae_median, ae_p99)
        return XGB_WEIGHT * xgb_prob + AE_WEIGHT * ae_score

    # ---- Threshold tuning on validation -------------------------------------
    # Block threshold: maximise F1. Review threshold: the lowest score that
    # still keeps the false-alarm rate on normal traffic at or below 1%,
    # so the review queue stays small enough for a human team.
    valid_scores = ensemble_scores(x_valid)
    candidates = np.linspace(0.05, 0.95, 181)
    f1s = [f1_score(y_valid, valid_scores >= t, zero_division=0) for t in candidates]
    block_threshold = float(candidates[int(np.argmax(f1s))])

    review_threshold = block_threshold
    for t in sorted(candidates):
        if t >= block_threshold:
            break
        flagged_normal = ((valid_scores >= t) & (y_valid.values == 0)).sum()
        if flagged_normal / max((y_valid.values == 0).sum(), 1) <= 0.01:
            review_threshold = float(t)
            break
    print(f"  thresholds: review >= {review_threshold:.2f}, block >= {block_threshold:.2f}")

    # ---- Final evaluation on the untouched test split -----------------------
    test_scores = ensemble_scores(x_test)
    blocked = test_scores >= block_threshold
    flagged = test_scores >= review_threshold  # review or block
    tn, fp, fn, tp = confusion_matrix(y_test, blocked).ravel()

    # Latency: single-transaction scoring, the way the API serves it.
    def score_one(txn: dict) -> float:
        vector = build_feature_vector(txn).reshape(1, -1)
        xgb_prob = float(booster.inplace_predict(vector)[0])
        ae_score = float(ae_to_score(
            autoencoder.reconstruction_error(vector), ae_median, ae_p99)[0])
        return XGB_WEIGHT * xgb_prob + AE_WEIGHT * ae_score

    sample_rows = test.to_dict("records")
    score_one(sample_rows[0])  # warm up before timing
    latencies = []
    for i in range(300):
        start = time.perf_counter()
        score_one(sample_rows[i % len(sample_rows)])
        latencies.append((time.perf_counter() - start) * 1000)

    metrics = {
        "dataset": {
            "total_transactions": int(len(df)),
            "fraud_transactions": int(df["is_fraud"].sum()),
            "fraud_rate_percent": round(float(df["is_fraud"].mean() * 100), 2),
            "train": int(len(train)), "validation": int(len(valid)), "test": int(len(test)),
            "synthetic": True,
        },
        "test_metrics_block_decision": {
            "precision": round(float(precision_score(y_test, blocked, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, blocked, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, blocked, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_test, test_scores)), 4),
            "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
            "accuracy": round(float((tp + tn) / len(y_test)), 4),
            "accuracy_if_predict_all_normal": round(float(1 - y_test.mean()), 4),
            "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        },
        "test_metrics_review_or_block": {
            "recall": round(float(recall_score(y_test, flagged, zero_division=0)), 4),
            "flagged_percent_of_traffic": round(float(flagged.mean() * 100), 2),
        },
        "thresholds": {"review": review_threshold, "block": block_threshold},
        "ensemble_weights": {"xgboost": XGB_WEIGHT, "autoencoder": AE_WEIGHT},
        "ablation_pr_auc_test": {
            "xgboost_only": round(float(average_precision_score(
                y_test, booster.predict(xgb.DMatrix(x_test, feature_names=FEATURE_NAMES)))), 4),
            "autoencoder_only": round(float(average_precision_score(
                y_test, ae_to_score(autoencoder.reconstruction_error(
                    x_test.to_numpy(dtype=float)), ae_median, ae_p99))), 4),
            "ensemble": round(float(average_precision_score(y_test, test_scores)), 4),
            "note": ("XGBoost alone is strongest on fraud patterns present in "
                     "training. The autoencoder is kept in the blend for "
                     "anomaly coverage on patterns with no labelled examples, "
                     "at a small cost on known patterns."),
        },
        "latency_ms_single_transaction": {
            "median": round(float(np.median(latencies)), 2),
            "p95": round(float(np.percentile(latencies, 95)), 2),
            "measured_on": "build machine CPU, 300 single-transaction scorings after warm-up",
        },
        "xgboost_best_iteration": int(booster.best_iteration),
        "autoencoder_final_loss": round(float(history[-1]), 4),
        "feature_count": len(FEATURE_NAMES),
        "autoencoder_architecture": (
            f"{len(FEATURE_NAMES)} -> 14 -> 6 -> 14 -> {len(FEATURE_NAMES)}"),
    }

    booster.save_model(str(MODEL_DIR / "xgboost.json"))
    autoencoder.save(str(MODEL_DIR / "autoencoder.npz"))
    (MODEL_DIR / "config.json").write_text(json.dumps({
        "ae_error_median": ae_median,
        "ae_error_p99": ae_p99,
        "review_threshold": review_threshold,
        "block_threshold": block_threshold,
    }, indent=2))
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\nTest metrics (block decision):")
    for key, value in metrics["test_metrics_block_decision"].items():
        print(f"  {key}: {value}")
    print(f"  review-or-block recall: {metrics['test_metrics_review_or_block']['recall']}")
    print(f"  latency median {metrics['latency_ms_single_transaction']['median']} ms, "
          f"p95 {metrics['latency_ms_single_transaction']['p95']} ms")
    print("\nSaved models + metrics to models/")


if __name__ == "__main__":
    main()
