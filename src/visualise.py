"""
Produce four publication-ready figures from the scored appointment data.

Figures saved to results/:
  1. scatter_duration_vs_wait.png   — duration vs wait, coloured by anomaly score
  2. anomaly_timeline.png           — daily anomaly count over time (per clinic)
  3. score_distribution.png         — anomaly score histogram: normal vs anomaly
  4. heatmap_hour_dow.png           — predicted anomalies by hour-of-day x day-of-week
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / "data" / "appointments_scored.csv"
RESULTS_DIR = Path(__file__).parent.parent / "results"

PALETTE = {"normal": "#4C9BE8", "anomaly": "#E84C4C"}
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)

DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df["label"] = df["predicted_anomaly"].map({0: "normal", 1: "anomaly"})
    return df


# ── Figure 1: scatter duration vs wait ──────────────────────────────────────
def fig_scatter(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))

    normal = df[df["label"] == "normal"]
    anomaly = df[df["label"] == "anomaly"]

    ax.scatter(
        normal["duration_min"], normal["wait_time_min"],
        c=PALETTE["normal"], alpha=0.25, s=12, label="Normal", rasterized=True,
    )
    sc = ax.scatter(
        anomaly["duration_min"], anomaly["wait_time_min"],
        c=anomaly["anomaly_score"], cmap="Reds", vmin=0.5, vmax=1.0,
        alpha=0.85, s=35, zorder=5, label="Anomaly",
        edgecolors="black", linewidths=0.3,
    )
    plt.colorbar(sc, ax=ax, label="Anomaly score")

    ax.set_xlabel("Appointment Duration (min)")
    ax.set_ylabel("Wait Time (min)")
    ax.set_title("Appointment Duration vs Wait Time\n(coloured by anomaly score)", pad=12)
    ax.legend(markerscale=1.5)

    out = RESULTS_DIR / "scatter_duration_vs_wait.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 2: daily anomaly timeline ────────────────────────────────────────
def fig_timeline(df: pd.DataFrame) -> None:
    daily = (
        df.groupby(["date", "clinic_id"])["predicted_anomaly"]
        .sum()
        .reset_index(name="n_anomalies")
    )

    fig, ax = plt.subplots(figsize=(13, 5))
    for cid, grp in daily.groupby("clinic_id"):
        ax.plot(grp["date"], grp["n_anomalies"], linewidth=1.2, alpha=0.8, label=f"Clinic {cid}")

    ax.fill_between(
        daily.groupby("date")["n_anomalies"].sum().index,
        daily.groupby("date")["n_anomalies"].sum().values,
        alpha=0.08, color="red",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted anomalies per day")
    ax.set_title("Daily Anomaly Count Over Time (per clinic)", pad=12)
    ax.legend()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(8))
    fig.autofmt_xdate()

    out = RESULTS_DIR / "anomaly_timeline.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 3: score distribution ────────────────────────────────────────────
def fig_score_dist(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    for label, colour in PALETTE.items():
        subset = df.loc[df["label"] == label, "anomaly_score"]
        ax.hist(subset, bins=50, alpha=0.65, color=colour, label=label.capitalize(), density=True)

    ax.axvline(
        df.loc[df["predicted_anomaly"] == 1, "anomaly_score"].min(),
        color="black", linestyle="--", linewidth=1.2, label="Decision threshold",
    )
    ax.set_xlabel("Anomaly Score (0 = normal, 1 = anomalous)")
    ax.set_ylabel("Density")
    ax.set_title("Anomaly Score Distribution", pad=12)
    ax.legend()

    out = RESULTS_DIR / "score_distribution.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 4: heatmap hour × day-of-week ────────────────────────────────────
def fig_heatmap(df: pd.DataFrame) -> None:
    df = df.copy()
    df["hour_bucket"] = df["appointment_hour"].apply(lambda h: f"{int(h):02d}:00")
    df["dow_name"] = df["day_of_week"].map(dict(enumerate(DOW_LABELS)))

    pivot = (
        df[df["predicted_anomaly"] == 1]
        .groupby(["dow_name", "hour_bucket"])
        .size()
        .unstack(fill_value=0)
    )
    # reorder rows to Mon→Fri
    pivot = pivot.reindex([d for d in DOW_LABELS if d in pivot.index])

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(
        pivot, ax=ax, cmap="YlOrRd", linewidths=0.4,
        linecolor="white", annot=False, cbar_kws={"label": "Anomaly count"},
    )
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Day of Week")
    ax.set_title("Predicted Anomalies by Hour of Day × Day of Week", pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)

    out = RESULTS_DIR / "heatmap_hour_dow.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def visualise() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    df = load()
    print(f"Loaded {len(df):,} scored appointments")

    fig_scatter(df)
    fig_timeline(df)
    fig_score_dist(df)
    fig_heatmap(df)

    print(f"\nAll figures saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    visualise()
