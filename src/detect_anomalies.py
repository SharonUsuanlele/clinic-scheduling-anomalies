import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest

DATA_PATH   = Path(__file__).parent.parent / "data" / "appointments.csv"
OUTPUT_PATH = Path(__file__).parent.parent / "results" / "anomalies.csv"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["appt_hour"]  = df["appointment_time"].str[:2].astype(int)
    df["day_of_week"] = pd.to_datetime(df["appointment_date"]).dt.dayofweek

    # how many appointments each patient has in the whole dataset
    df["patient_appt_count"] = df.groupby("patient_id")["appointment_id"].transform("count")

    # how many appointments each consultant carries on each day
    df["consultant_day_load"] = df.groupby(
        ["consultant_id", "appointment_date"]
    )["appointment_id"].transform("count")

    return df


FEATURES = [
    "appt_hour",
    "day_of_week",
    "duration_minutes",
    "booking_lead_days",
    "patient_appt_count",
    "consultant_day_load",
]


def detect() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} appointments")

    df = engineer_features(df)

    model = IsolationForest(contamination=0.02, random_state=42)
    model.fit(df[FEATURES])

    # score_samples: more negative = more anomalous; flip so higher = more anomalous
    df["anomaly_score"] = -model.score_samples(df[FEATURES])
    df["flagged"]       = (model.predict(df[FEATURES]) == -1).astype(int)

    flagged = df[df["flagged"] == 1].sort_values("anomaly_score", ascending=False)

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    flagged.to_csv(OUTPUT_PATH, index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\nFlagged {len(flagged):,} anomalies ({len(flagged)/len(df)*100:.1f} % of total)\n")

    print("By clinic:")
    print(
        flagged["clinic_code"]
        .value_counts()
        .rename("flagged")
        .to_frame()
        .assign(pct=lambda x: (x["flagged"] / len(flagged) * 100).round(1))
        .to_string()
    )

    print("\nTop 5 most anomalous appointments:")
    cols = ["appointment_id", "patient_id", "clinic_code", "consultant_id",
            "appointment_date", "appointment_time", "duration_minutes",
            "consultant_day_load", "anomaly_score"]
    print(flagged[cols].head(5).to_string(index=False))

    print(f"\nFlagged appointments saved -> {OUTPUT_PATH}")


if __name__ == "__main__":
    detect()
