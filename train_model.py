import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

FEATURES = [
    "temperature_c",
    "card_reader_jams_24h",
    "dispenser_errors_24h",
    "days_since_service",
]
TARGET = "failure_48h"


def evaluate_at_threshold(y_true, y_proba, threshold: float) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2_score": round(float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)), 4),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }


def main():
    df = pd.read_csv("atm_telemetry.csv")
    X = df[FEATURES]
    y = df[TARGET]

    # 60% train, 20% validation, 20% test (stratified to preserve class imbalance)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Select optimal classification threshold on validation set using F2 score (recall-focused)
    val_proba = model.predict_proba(X_val)[:, 1]
    candidate_thresholds = np.arange(0.10, 0.70, 0.02)
    best_threshold = 0.50
    best_f2 = -1.0

    for t in candidate_thresholds:
        score = fbeta_score(y_val, (val_proba >= t).astype(int), beta=2, zero_division=0)
        if score > best_f2:
            best_f2 = score
            best_threshold = float(t)

    # Final evaluation on unseen test set
    test_proba = model.predict_proba(X_test)[:, 1]
    roc_auc = round(float(roc_auc_score(y_test, test_proba)), 4)
    default_metrics = evaluate_at_threshold(y_test, test_proba, threshold=0.50)
    optimized_metrics = evaluate_at_threshold(y_test, test_proba, threshold=best_threshold)

    # Save model + metadata together so the API uses the exact same threshold and feature order
    artifact = {
        "model": model,
        "features": FEATURES,
        "threshold": round(best_threshold, 2),
    }
    joblib.dump(artifact, "atm_model.joblib")

    report = {
        "dataset_rows": int(len(df)),
        "failure_rate": round(float(y.mean()), 4),
        "test_roc_auc": roc_auc,
        "default_threshold_0_50": default_metrics,
        "optimized_threshold": optimized_metrics,
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Model saved to atm_model.joblib | Metrics saved to metrics.json")
    print(f"\nTest ROC-AUC: {roc_auc}")
    print(f"Default (0.50)    -> Recall: {default_metrics['recall']*100:.2f}% | Precision: {default_metrics['precision']*100:.2f}% | Accuracy: {default_metrics['accuracy']*100:.2f}%")
    print(f"Optimized ({best_threshold:.2f}) -> Recall: {optimized_metrics['recall']*100:.2f}% | Precision: {optimized_metrics['precision']*100:.2f}% | Accuracy: {optimized_metrics['accuracy']*100:.2f}%")


if __name__ == "__main__":
    main()
