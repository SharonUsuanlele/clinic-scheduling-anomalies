# Clinic Scheduling Anomaly Detection

A prototype for detecting anomalous appointment patterns in NHS-style scheduling data using Isolation Forest.

## Why I built this

Working NHS-side as a theatre scheduler, I see the downstream impact of scheduling errors regularly — double-booked consultants, appointments logged outside clinic hours, patients holding two slots at different clinics on the same day. Most of these surface only when a patient arrives or a session collapses, long after the window to fix them cleanly has passed.

I wanted to explore whether an unsupervised ML approach could flag these patterns automatically, earlier in the process, without needing labelled training data. Isolation Forest felt like the right fit: it requires no ground truth, handles tabular scheduling data well, and the contamination parameter maps directly to the expected error rate — something you can actually reason about operationally.

## What it does

- Generates a synthetic NHS outpatient dataset (4,950 appointments across 5 specialties and 20 consultants over 90 business days) with four realistic anomaly types injected at 2%
- Engineers scheduling-specific features: appointment hour, day of week, duration, booking lead time, per-patient appointment count, and consultant daily load
- Trains an Isolation Forest (`contamination=0.02`) and scores every appointment
- Saves the flagged records to `results/anomalies.csv` and produces three diagnostic figures

## Quick demo

![Appointments per day with anomaly overlay](results/figures/appointments_per_day.png)

Red dots mark days that contain at least one flagged appointment. Clusters around high-volume days reflect the consultant overload signal the model picks up.

## How to run

```bash
pip install -r requirements.txt
python run.py
```

Outputs land in `results/`:

```
results/anomalies.csv
results/figures/appointments_per_day.png
results/figures/anomalies_by_clinic.png
results/figures/duration_distribution.png
```

## Approach

**Feature engineering**

Raw appointment fields alone aren't enough — the signal is in the context. Six features are engineered:

| Feature | Rationale |
|---|---|
| `appt_hour` | Outside-hours bookings (before 09:00 or after 17:00) |
| `day_of_week` | Monday and Friday sessions run differently |
| `duration_minutes` | Flags 5-min placeholders and impossible 180-min slots |
| `booking_lead_days` | Very short or very long lead times are operationally suspicious |
| `patient_appt_count` | High-frequency patients stand out from the population |
| `consultant_day_load` | A consultant carrying 10+ slots in a day is a double-booking signal |

**Model**

Isolation Forest works by randomly partitioning the feature space and measuring how quickly a point gets isolated. Anomalies — being sparse and different — get isolated in fewer splits. `contamination=0.02` tells the model to treat the top 2% of isolation scores as anomalous, which aligns with the injected error rate.

No scaling is needed (tree-based) and no labels are required — the model is entirely unsupervised.

## Results

Run against 4,950 synthetic appointments:

- **99 appointments flagged** (2.0% of total)
- Breakdown by clinic:

| Clinic | Flagged | Share |
|---|---|---|
| GEN | 36 | 36.4% |
| ORTHO | 21 | 21.2% |
| CARDIO | 20 | 20.2% |
| OPHTH | 12 | 12.1% |
| ENT | 10 | 10.1% |

GEN and ORTHO carry the most flags, consistent with their higher appointment volumes in the generated data.

## Limitations

- Built in ~1 hour as a prototype
- Synthetic data, not real NHS data (real use would require IG approval and data governance sign-off)
- No supervised validation — anomalies are statistical outliers, not clinically validated
- No drift handling, no production wrapping

## What I'd do next

- Add a small Streamlit dashboard for schedulers to triage flagged appointments
- Validate against ground-truth examples from real scheduling exports
- Add a confidence score per flag to support prioritisation
