# Clinic Scheduling Anomaly Detection

Unsupervised anomaly detection on synthetic clinic appointment data using **Isolation Forest**.

## Quick start

```bash
pip install -r requirements.txt
python run.py
```

Results land in `results/` (4 figures) and `data/appointments_scored.csv`.

## Pipeline

```
generate_data.py  →  detect_anomalies.py  →  visualise.py
```

| Step | Script | Output |
|------|--------|--------|
| 1. Synthesise | `src/generate_data.py` | `data/appointments.csv` |
| 2. Detect | `src/detect_anomalies.py` | `data/appointments_scored.csv` |
| 3. Visualise | `src/visualise.py` | `results/*.png` |

## Anomaly types modelled

| Type | Description |
|------|-------------|
| `overbooking` | >24 appts/day — double-booking cascade |
| `ghost_slot` | Duration <5 min — data-entry placeholder |
| `after_hours` | Appointment before 07:00 or after 19:00 |
| `wait_spike` | Wait >120 min on a lightly-booked day |
| `no_show_cluster` | No-show rate >60% in a single day |

## Output figures

- **scatter_duration_vs_wait.png** — duration vs wait coloured by anomaly score
- **anomaly_timeline.png** — daily anomaly count over time per clinic
- **score_distribution.png** — score histogram: normal vs anomalous
- **heatmap_hour_dow.png** — anomaly counts by hour × day-of-week
