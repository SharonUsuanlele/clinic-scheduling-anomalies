import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT     = Path(__file__).parent.parent
FIGURES  = ROOT / "results" / "figures"
BLUE, RED = "#4C78A8", "#E45756"

plt.style.use("seaborn-v0_8-whitegrid")


def load():
    appts = pd.read_csv(ROOT / "data" / "appointments.csv", parse_dates=["appointment_date"])
    anom  = pd.read_csv(ROOT / "results" / "anomalies.csv",  parse_dates=["appointment_date"])
    return appts, anom


def appointments_per_day(appts, anom):
    daily       = appts.groupby("appointment_date").size().rename("count")
    anom_days   = anom.groupby("appointment_date").size().rename("count")
    # align anomaly y-positions to the daily total line
    dot_y = daily.reindex(anom_days.index)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily.index, daily, color=BLUE, linewidth=1.4, label="All appointments")
    ax.scatter(dot_y.index, dot_y, color=RED, s=50, zorder=5, label="Contains anomaly")
    ax.set(title="Appointments per Day", xlabel="Date", ylabel="Count")
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(FIGURES / "appointments_per_day.png", dpi=150, bbox_inches="tight")
    plt.close()


def anomalies_by_clinic(anom):
    counts = anom["clinic_code"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.index, counts.values, color=BLUE, edgecolor="white", width=0.6)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 0.5, str(v), ha="center", fontsize=10)
    ax.set(title="Flagged Anomalies by Clinic", xlabel="Clinic", ylabel="Count")
    fig.savefig(FIGURES / "anomalies_by_clinic.png", dpi=150, bbox_inches="tight")
    plt.close()


def duration_distribution(appts, anom):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(appts["duration_minutes"], bins=30, color=BLUE, alpha=0.6, label="All appointments")
    ax.hist(anom["duration_minutes"],  bins=30, color=RED,  alpha=0.8, label="Anomalies")
    for x, label in [(15, "min normal"), (45, "max normal")]:
        ax.axvline(x, color="black", linestyle="--", linewidth=1)
        ax.text(x + 1, ax.get_ylim()[1] * 0.9, label, fontsize=8)
    ax.set(title="Appointment Duration Distribution", xlabel="Duration (min)", ylabel="Count")
    ax.legend()
    fig.savefig(FIGURES / "duration_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()


def visualise():
    FIGURES.mkdir(parents=True, exist_ok=True)
    appts, anom = load()
    appointments_per_day(appts, anom)
    anomalies_by_clinic(anom)
    duration_distribution(appts, anom)
    print(f"3 figures saved -> {FIGURES}")


if __name__ == "__main__":
    visualise()
