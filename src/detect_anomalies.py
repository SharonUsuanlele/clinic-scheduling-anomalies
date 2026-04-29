"""
Anomaly detection on clinic scheduling data using Isolation Forest.

Feature engineering:
  - Raw numeric features scaled to unit variance
  - day_of_week one-hot encoded (captures weekday patterns)
  - Per-clinic daily stats aggregated as context features

The model is trained unsupervised (ground-truth labels are withheld during
training and used only for evaluation).

Outputs:
  - data/appointments_scored.csv  — original data + anomaly_score + predicted_label
  - Console report: precision, recall, F1 vs ground truth
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

DATA_PATH = Path(__file__).parent.parent / "data" / "appointments.csv"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "appointments_scored.csv"

FEATURES = [
    "duration_min",
    "wait_time_min",
    "appointment_hour",
    "daily_volume",
    "no_show",
    "cancelled",
    "cancellation_lead_hrs",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features and encode categoricals."""
    df = df.copy()

    # daily no-show rate per clinic
    daily_ns = (
        df.groupby(["clinic_id", "date"])["no_show"]
        .transform("mean")
        .rename("daily_noshowrate")
    )
    df["daily_noshowrate"] = daily_ns

    # daily cancellation rate per clinic
    daily_cr = (
        df.groupby(["clinic_id", "date"])["cancelled"]
        .transform("mean")
        .rename("daily_cancelrate")
    )
    df["daily_cancelrate"] = daily_cr

    # is the appointment outside core hours (08-17)?
    df["outside_core_hours"] = (
        (df["appointment_hour"] < 8.0) | (df["appointment_hour"] > 17.0)
    ).astype(int)

    # duration bucket: flag very short (<5 min) appointments
    df["is_short_duration"] = (df["duration_min"] < 5).astype(int)

    # day-of-week one-hot (drop Mon as reference)
    dow_dummies = pd.get_dummies(df["day_of_week"], prefix="dow", drop_first=True)
    df = pd.concat([df, dow_dummies], axis=1)

    return df


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    extra = ["daily_noshowrate", "daily_cancelrate", "outside_core_hours", "is_short_duration"]
    dow_cols = [c for c in df.columns if c.startswith("dow_")]
    all_features = FEATURES + extra + dow_cols
    return df[all_features].values, all_features


def detect(contamination: float = 0.05, random_state: int = 42) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    print(f"Loaded {len(df):,} appointments")

    df = engineer_features(df)
    X, feature_names = build_feature_matrix(df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    # score_samples returns negative mean depth — higher (less negative) = more anomalous
    raw_scores = model.score_samples(X_scaled)
    # normalise to [0, 1] where 1 = most anomalous
    anomaly_score = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())

    predictions = model.predict(X_scaled)  # -1 = anomaly, 1 = normal
    predicted_label = (predictions == -1).astype(int)

    df["anomaly_score"] = anomaly_score.round(4)
    df["predicted_anomaly"] = predicted_label

    # ── Evaluation against ground truth ──────────────────────────────────────
    y_true = df["is_anomaly"].values
    print("\n── Evaluation vs. ground-truth labels ──")
    print(classification_report(y_true, predicted_label, target_names=["normal", "anomaly"]))
    try:
        auc = roc_auc_score(y_true, anomaly_score)
        print(f"ROC-AUC: {auc:.4f}")
    except Exception:
        pass

    # anomaly breakdown by type
    print("\n── Anomaly type recall ──")
    for atype in df.loc[df["is_anomaly"] == 1, "anomaly_type"].unique():
        mask = df["anomaly_type"] == atype
        recall = df.loc[mask, "predicted_anomaly"].mean()
        print(f"  {atype:<22} recall = {recall:.0%}  (n={mask.sum()})")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nScored data saved to {OUTPUT_PATH}")
    return df


if __name__ == "__main__":
    detect()
