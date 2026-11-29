"""Section 4(c): facts about facilities that changed ownership in the last 12 months. Dev data only.

Reproduces every number in report Section 4(c): how many dev facilities changed owners, how many
were inspected before the 12-month window opened, and how sold facilities differed beforehand
(prior-cycle deficiencies, occupancy, nurse hours, for-profit share).
The ownership-change flag counts back 12 months from the CMS processing date (2026-10-01).
Writes results/section4/ownership_change_facts.csv.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DEV_CSV, ID, REFERENCE_DATE, RESULTS_DIR   # noqa: E402
from src.features import build_features                           # noqa: E402

FLAG = "Provider Changed Ownership in Last 12 Months"
WINDOW_START = (pd.Timestamp(REFERENCE_DATE) - pd.DateOffset(months=12)).strftime("%Y-%m-%d")

if __name__ == "__main__":
    df, y, _ = build_features(pd.read_csv(DEV_CSV, low_memory=False, dtype={ID: str}))
    sold = df[FLAG] == "Y"
    insp = pd.to_datetime(df["Rating Cycle 1 Standard Survey Health Date"])
    rows = [
        ("n_dev_facilities", len(df), None),
        ("n_changed_owner", int(sold.sum()), None),
        (f"n_changed_owner_inspected_before_{WINDOW_START}", int((insp[sold] < WINDOW_START).sum()), None),
    ]
    for label, col in [("prior_cycle_deficiencies_mean", "Rating Cycle 2/3 Total Number of Health Deficiencies"),
                       ("occupancy_mean", "occupancy"),
                       ("nurse_hours_per_resident_day_mean", "Reported Total Nurse Staffing Hours per Resident per Day"),
                       ("outcome_deficiencies_mean", "Rating Cycle 1 Total Number of Health Deficiencies")]:
        rows.append((label, df.loc[sold, col].mean(), df.loc[~sold, col].mean()))
    fp = df["ownership3"] == "for_profit"
    rows.append(("share_for_profit", fp[sold].mean(), fp[~sold].mean()))
    out = pd.DataFrame(rows, columns=["fact", "changed_owner", "other_facilities"])
    (RESULTS_DIR / "section4").mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS_DIR / "section4" / "ownership_change_facts.csv", index=False)
    print(out.round(3).to_string(index=False))
