"""
Generate synthetic NHS outpatient appointment scheduling data with deliberate anomalies.

Normal data covers five outpatient clinics over 90 business days (~4 900 rows).
Each consultant is tied to exactly one specialty — cross-clinic bookings are impossible
for legitimate appointments.

NHS-realistic base-rate assumptions
  - Status mix: Attended 63 %, Cancelled 20 %, DNA 9 %, Booked 8 %
  - Duration profile: 15 min (40 %), 30 min (45 %), 45 min (15 %)
  - Booking lead: exponential-ish, median ≈ 18 days, hard bounds 1-90 days
  - Patient load: 1 000 patients; top 15 % are frequent attenders (~3× heavier weight)
  - Morning sessions (09:00-12:45) run ~1.6× busier than afternoons

Anomalies injected (≈2 % of total, flagged in `anomaly_type`):
  - double_booking        : same consultant × date × time, different patient
  - impossible_duration   : duration of 5 min or 180 min
  - outside_hours         : start time before 09:00 or ≥17:00
  - patient_double_booked : same patient on same day at two different clinics
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "appointments.csv"

# ── Domain constants ──────────────────────────────────────────────────────────

CLINIC_CODES = ["OPHTH", "ORTHO", "CARDIO", "GEN", "ENT"]
# GEN and ORTHO carry slightly higher outpatient volumes
CLINIC_WEIGHTS = np.array([0.17, 0.22, 0.18, 0.26, 0.17])

CLINIC_CONSULTANTS: dict[str, list[str]] = {
    "OPHTH":  ["CON01", "CON02", "CON03", "CON04"],
    "ORTHO":  ["CON05", "CON06", "CON07", "CON08"],
    "CARDIO": ["CON09", "CON10", "CON11", "CON12"],
    "GEN":    ["CON13", "CON14", "CON15", "CON16"],
    "ENT":    ["CON17", "CON18", "CON19", "CON20"],
}

# Valid 15-min slots 09:00 → 16:45 (last slot ends at 17:00 for a 15-min appt)
VALID_SLOTS: list[str] = [
    f"{h:02d}:{m:02d}"
    for h in range(9, 17)
    for m in (0, 15, 30, 45)
]  # 32 slots

_slot_weights = np.array([
    1.6 if int(s[:2]) < 13 else 1.0 for s in VALID_SLOTS
], dtype=float)
SLOT_WEIGHTS = _slot_weights / _slot_weights.sum()

# Times that violate clinic hours (used by outside_hours anomaly injector)
OUTSIDE_SLOTS: list[str] = [
    "07:30", "08:00", "08:15", "08:30", "08:45",
    "17:00", "17:15", "17:30", "17:45", "18:00",
]

DURATIONS = [15, 30, 45]
DURATION_WEIGHTS = [0.40, 0.45, 0.15]

STATUS_CHOICES = ["Attended", "DNA", "Cancelled", "Booked"]
STATUS_WEIGHTS  = [0.63,      0.09,  0.20,        0.08]

N_PATIENTS = 1_000
N_FREQUENT  = 150          # chronic / high-utilisation cohort
_all_pids = [f"P{i:04d}" for i in range(1, N_PATIENTS + 1)]
_pw = np.ones(N_PATIENTS, dtype=float)
_pw[:N_FREQUENT] = 3.0
PATIENT_IDS      = _all_pids
PATIENT_WEIGHTS  = _pw / _pw.sum()

DATES = pd.bdate_range("2024-10-01", periods=90)   # 90 NHS business days


# ── Base data ────────────────────────────────────────────────────────────────

def _build_base(n: int = 4_900) -> pd.DataFrame:
    """Return n normal appointments; `anomaly_type` is empty for all rows."""
    clinic_arr = RNG.choice(CLINIC_CODES, size=n, p=CLINIC_WEIGHTS)

    consultant_arr = np.array([
        RNG.choice(CLINIC_CONSULTANTS[c]) for c in clinic_arr
    ])

    date_idx  = RNG.integers(0, len(DATES), size=n)
    date_arr  = DATES[date_idx]

    patient_arr  = RNG.choice(PATIENT_IDS, size=n, p=PATIENT_WEIGHTS)
    time_arr     = RNG.choice(VALID_SLOTS, size=n, p=SLOT_WEIGHTS)
    duration_arr = RNG.choice(DURATIONS,   size=n, p=DURATION_WEIGHTS)
    status_arr   = RNG.choice(STATUS_CHOICES, size=n, p=STATUS_WEIGHTS)

    # Exponential lead time: median ≈ 18 days, hard bounds [1, 90]
    lead_arr = np.clip(
        (RNG.exponential(scale=18.0, size=n) + 1.0).astype(int), 1, 90
    )

    return pd.DataFrame({
        "patient_id":        patient_arr,
        "clinic_code":       clinic_arr,
        "consultant_id":     consultant_arr,
        "appointment_date":  date_arr,
        "appointment_time":  time_arr,
        "duration_minutes":  duration_arr,
        "status":            status_arr,
        "booking_lead_days": lead_arr,
        "anomaly_type":      "",
    })


# ── Anomaly injectors ────────────────────────────────────────────────────────

def _inject_impossible_durations(df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """Set duration to 5 or 180 min on n randomly selected normal rows."""
    df = df.copy()
    normal_idx = df.index[df["anomaly_type"] == ""].to_numpy()
    chosen = RNG.choice(normal_idx, size=min(n, len(normal_idx)), replace=False)
    df.loc[chosen, "duration_minutes"] = RNG.choice([5, 180], size=len(chosen))
    df.loc[chosen, "anomaly_type"] = "impossible_duration"
    return df


def _inject_outside_hours(df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """Replace appointment_time with a slot outside 09:00-16:45 on n normal rows."""
    df = df.copy()
    normal_idx = df.index[df["anomaly_type"] == ""].to_numpy()
    chosen = RNG.choice(normal_idx, size=min(n, len(normal_idx)), replace=False)
    df.loc[chosen, "appointment_time"] = RNG.choice(OUTSIDE_SLOTS, size=len(chosen))
    df.loc[chosen, "anomaly_type"] = "outside_hours"
    return df


def _inject_double_bookings(df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """
    Clone n normal rows, keeping consultant_id / appointment_date / appointment_time
    identical but assigning a different patient.  The clone is the anomaly; the
    source row remains normal (as it would appear in a real EHR export).
    """
    normal_rows = df[df["anomaly_type"] == ""]
    src_idx = RNG.choice(len(normal_rows), size=min(n, len(normal_rows)), replace=False)
    sources = normal_rows.iloc[src_idx].copy()

    # Pick a patient that is different from the one in the source row
    clones = sources.copy()
    new_patients = []
    for pid in sources["patient_id"]:
        alt = [p for p in PATIENT_IDS if p != pid]
        new_patients.append(RNG.choice(alt))
    clones["patient_id"]        = new_patients
    clones["duration_minutes"]  = RNG.choice(DURATIONS, size=len(clones), p=DURATION_WEIGHTS)
    clones["status"]             = RNG.choice(STATUS_CHOICES, size=len(clones), p=STATUS_WEIGHTS)
    clones["booking_lead_days"] = np.clip(
        (RNG.exponential(scale=18.0, size=len(clones)) + 1.0).astype(int), 1, 90
    )
    clones["anomaly_type"] = "double_booking"

    return pd.concat([df, clones], ignore_index=True)


def _inject_patient_double_bookings(df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """
    Clone n normal rows with the same patient_id and appointment_date but a
    different clinic_code (and its matching consultant).  This represents a
    patient simultaneously booked into two separate specialty clinics on the
    same day — a scheduling integrity violation.
    """
    normal_rows = df[df["anomaly_type"] == ""]
    src_idx = RNG.choice(len(normal_rows), size=min(n, len(normal_rows)), replace=False)
    sources = normal_rows.iloc[src_idx].copy()

    clones = sources.copy()
    new_clinics:      list[str] = []
    new_consultants:  list[str] = []
    new_times:        list[str] = []

    for _, row in sources.iterrows():
        alt_clinic = RNG.choice([c for c in CLINIC_CODES if c != row["clinic_code"]])
        new_clinics.append(alt_clinic)
        new_consultants.append(RNG.choice(CLINIC_CONSULTANTS[alt_clinic]))
        # Give them a different (but valid) slot on the same day
        alt_slots = [s for s in VALID_SLOTS if s != row["appointment_time"]]
        new_times.append(RNG.choice(alt_slots))

    clones["clinic_code"]      = new_clinics
    clones["consultant_id"]    = new_consultants
    clones["appointment_time"] = new_times
    clones["duration_minutes"] = RNG.choice(DURATIONS, size=len(clones), p=DURATION_WEIGHTS)
    clones["status"]            = RNG.choice(STATUS_CHOICES, size=len(clones), p=STATUS_WEIGHTS)
    clones["booking_lead_days"] = np.clip(
        (RNG.exponential(scale=18.0, size=len(clones)) + 1.0).astype(int), 1, 90
    )
    clones["anomaly_type"] = "patient_double_booked"

    return pd.concat([df, clones], ignore_index=True)


# ── Public entry point ───────────────────────────────────────────────────────

def generate() -> pd.DataFrame:
    df = _build_base(4_900)
    df = _inject_impossible_durations(df, 25)
    df = _inject_outside_hours(df, 25)
    df = _inject_double_bookings(df, 25)
    df = _inject_patient_double_bookings(df, 25)

    # Shuffle so anomalies are not bunched at the end
    df = df.sample(frac=1, random_state=99).reset_index(drop=True)

    # Assign final sequential IDs and format date column
    df.insert(0, "appointment_id", [f"APT-{i:06d}" for i in range(1, len(df) + 1)])
    df["appointment_date"] = pd.to_datetime(df["appointment_date"]).dt.strftime("%Y-%m-%d")

    col_order = [
        "appointment_id", "patient_id", "clinic_code", "consultant_id",
        "appointment_date", "appointment_time", "duration_minutes",
        "status", "booking_lead_days", "anomaly_type",
    ]
    return df[col_order]


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(OUTPUT_PATH, index=False)

    total  = len(df)
    n_anom = (df["anomaly_type"] != "").sum()
    print(f"Generated {total:,} appointments  |  {n_anom} anomalies ({n_anom/total*100:.1f} %)")
    print()
    print(df["anomaly_type"].value_counts(dropna=False).rename("count").to_string())
    print()
    print(df["status"].value_counts(normalize=True).mul(100).round(1).rename("% share").to_string())
    print()
    print(f"Saved → {OUTPUT_PATH}")
