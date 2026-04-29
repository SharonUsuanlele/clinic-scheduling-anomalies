"""
Generate synthetic clinic appointment scheduling data with realistic anomalies injected.

Normal operating patterns:
  - Appointments 15-60 min during business hours (08:00-17:00)
  - 8-16 appointments per day per clinic
  - Wait time proportional to daily volume
  - ~10% no-show rate, ~15% cancellation rate

Anomaly classes injected (flagged in ground truth):
  - Overbooking: >24 appointments in a day (double-booking cascade)
  - Ghost slots: appointment duration < 5 min (data-entry error / placeholder)
  - After-hours: appointment scheduled outside 07:00-19:00
  - Wait spike: wait time > 120 min on a lightly booked day (system glitch)
  - No-show cluster: no-show rate > 0.6 on a single day (staff crisis / system outage)
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N_DAYS = 180
N_CLINICS = 3
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "appointments.csv"

DAYS = pd.date_range("2025-01-06", periods=N_DAYS, freq="B")  # business days only


def _normal_day(clinic_id: int, date: pd.Timestamp) -> pd.DataFrame:
    n = int(RNG.integers(8, 17))
    dow = date.dayofweek  # 0=Mon

    start_hours = RNG.uniform(8.0, 16.5, n)
    durations = RNG.integers(15, 61, n)
    wait_times = np.clip(RNG.normal(15 + n * 1.5, 8, n), 2, 90).astype(int)
    no_show = RNG.binomial(1, 0.10, n)
    cancelled = RNG.binomial(1, 0.15, n)
    cancellation_lead_hrs = np.where(cancelled, RNG.integers(1, 73, n), 0)

    return pd.DataFrame(
        {
            "date": date,
            "clinic_id": clinic_id,
            "day_of_week": dow,
            "appointment_hour": start_hours.round(2),
            "duration_min": durations,
            "wait_time_min": wait_times,
            "daily_volume": n,
            "no_show": no_show,
            "cancelled": cancelled,
            "cancellation_lead_hrs": cancellation_lead_hrs,
            "is_anomaly": 0,
            "anomaly_type": "normal",
        }
    )


def _overbooking_day(clinic_id: int, date: pd.Timestamp) -> pd.DataFrame:
    """More than 24 appointments — double-booking cascade."""
    df = _normal_day(clinic_id, date)
    extra = int(RNG.integers(10, 16))
    extra_rows = _normal_day(clinic_id, date).head(extra)
    df = pd.concat([df, extra_rows], ignore_index=True)
    df["daily_volume"] = len(df)
    # compressed durations when overbooked
    df["duration_min"] = RNG.integers(8, 20, len(df))
    df["wait_time_min"] = np.clip(df["wait_time_min"] * 2.5, 30, 180).astype(int)
    df["is_anomaly"] = 1
    df["anomaly_type"] = "overbooking"
    return df


def _ghost_slots_day(clinic_id: int, date: pd.Timestamp) -> pd.DataFrame:
    """Some slots with duration < 5 min (data-entry placeholder / deletion error)."""
    df = _normal_day(clinic_id, date)
    n_ghosts = int(RNG.integers(2, 5))
    idx = RNG.choice(len(df), n_ghosts, replace=False)
    df.loc[idx, "duration_min"] = RNG.integers(1, 5, n_ghosts)
    df.loc[idx, "wait_time_min"] = 0
    df.loc[idx, "is_anomaly"] = 1
    df.loc[idx, "anomaly_type"] = "ghost_slot"
    return df


def _after_hours_day(clinic_id: int, date: pd.Timestamp) -> pd.DataFrame:
    """Appointments scheduled at unusual hours (before 7am or after 7pm)."""
    df = _normal_day(clinic_id, date)
    n_ah = int(RNG.integers(1, 4))
    idx = RNG.choice(len(df), n_ah, replace=False)
    # either very early (4-6am) or late (20-23h)
    ah_hours = np.where(
        RNG.binomial(1, 0.5, n_ah),
        RNG.uniform(4.0, 6.5, n_ah),
        RNG.uniform(20.0, 23.0, n_ah),
    )
    df.loc[idx, "appointment_hour"] = ah_hours.round(2)
    df.loc[idx, "is_anomaly"] = 1
    df.loc[idx, "anomaly_type"] = "after_hours"
    return df


def _wait_spike_day(clinic_id: int, date: pd.Timestamp) -> pd.DataFrame:
    """Extremely long waits on a lightly-booked day — system or resource glitch."""
    df = _normal_day(clinic_id, date)
    df["daily_volume"] = RNG.integers(4, 8)
    df = df.head(int(df["daily_volume"].iloc[0]))
    df["wait_time_min"] = RNG.integers(120, 181, len(df))
    df["is_anomaly"] = 1
    df["anomaly_type"] = "wait_spike"
    return df


def _no_show_cluster_day(clinic_id: int, date: pd.Timestamp) -> pd.DataFrame:
    """No-show rate > 60% — staff crisis or system outage."""
    df = _normal_day(clinic_id, date)
    df["no_show"] = RNG.binomial(1, RNG.uniform(0.65, 0.90), len(df))
    df["is_anomaly"] = 1
    df["anomaly_type"] = "no_show_cluster"
    return df


ANOMALY_GENERATORS = [
    (_overbooking_day, 0.03),
    (_ghost_slots_day, 0.04),
    (_after_hours_day, 0.05),
    (_wait_spike_day, 0.03),
    (_no_show_cluster_day, 0.03),
]


def generate() -> pd.DataFrame:
    frames = []
    for clinic_id in range(1, N_CLINICS + 1):
        for date in DAYS:
            roll = RNG.random()
            cumulative = 0.0
            selected = None
            for gen_fn, prob in ANOMALY_GENERATORS:
                cumulative += prob
                if roll < cumulative:
                    selected = gen_fn
                    break
            day_df = (selected or _normal_day)(clinic_id, date)
            frames.append(day_df)

    df = pd.concat(frames, ignore_index=True)
    df["appointment_id"] = [f"APT-{i:06d}" for i in range(len(df))]
    cols = ["appointment_id"] + [c for c in df.columns if c != "appointment_id"]
    return df[cols]


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(OUTPUT_PATH, index=False)
    n_anomalies = df["is_anomaly"].sum()
    print(
        f"Generated {len(df):,} appointments across {N_CLINICS} clinics / {N_DAYS} days"
    )
    print(f"Anomalies injected: {n_anomalies} ({n_anomalies/len(df)*100:.1f}%)")
    print(f"Saved to {OUTPUT_PATH}")
