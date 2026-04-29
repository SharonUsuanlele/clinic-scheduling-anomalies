"""
Orchestrator — runs the full pipeline end-to-end.

Usage:
    python run.py
    python run.py --skip-generate   # reuse existing data/appointments.csv
"""

import argparse
import time
from pathlib import Path


def _step(name: str, fn):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    t0 = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - t0
    print(f"  Done in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Clinic scheduling anomaly detection pipeline")
    parser.add_argument("--skip-generate", action="store_true", help="Skip data generation step")
    args = parser.parse_args()

    data_file = Path(__file__).parent / "data" / "appointments.csv"

    if not args.skip_generate:
        from src.generate_data import generate
        import pandas as pd

        def _gen():
            df = generate()
            data_file.parent.mkdir(exist_ok=True)
            df.to_csv(data_file, index=False)
            n = df["is_anomaly"].sum()
            print(f"  {len(df):,} appointments generated  |  {n} anomalies ({n/len(df)*100:.1f}%)")

        _step("Step 1 / 3 — Generate synthetic data", _gen)
    else:
        print(f"\nSkipping data generation — using {data_file}")

    from src.detect_anomalies import detect

    _step("Step 2 / 3 — Detect anomalies (Isolation Forest)", detect)

    from src.visualise import visualise

    _step("Step 3 / 3 — Visualise results", visualise)

    print("\n" + "=" * 60)
    print("  Pipeline complete.")
    print(f"  Figures → results/")
    print(f"  Scored data → data/appointments_scored.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()
