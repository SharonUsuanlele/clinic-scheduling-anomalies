import time
from src.generate_data import generate
from src.detect_anomalies import detect
from src.visualise import visualise
from pathlib import Path
import pandas as pd


def step(label, fn):
    print(f"\n[{label}]")
    t0 = time.perf_counter()
    fn()
    print(f"  done ({time.perf_counter() - t0:.1f}s)")


def gen():
    df = generate()
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/appointments.csv", index=False)
    n = (df["anomaly_type"] != "").sum()
    print(f"  {len(df):,} appointments  |  {n} injected anomalies ({n/len(df)*100:.1f}%)")


if __name__ == "__main__":
    step("1/3  generate data",       gen)
    step("2/3  detect anomalies",    detect)
    step("3/3  visualise",           visualise)

    print("\nDone.")
    print("  results/anomalies.csv")
    print("  results/figures/appointments_per_day.png")
    print("  results/figures/anomalies_by_clinic.png")
    print("  results/figures/duration_distribution.png")
