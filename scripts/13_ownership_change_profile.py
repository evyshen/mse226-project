"""Part 2, Section 4(c) support: profile facilities with a recent ownership change. Owner: Emily.

Development data only (data/dev.csv via build_features()); never reads the holdout.
    python scripts/13_ownership_change_profile.py
Writes results/inference/ownership_change_profile.csv: one row per measure, with the mean
for facilities that changed ownership in the last 12 months and for those that did not.
These are raw comparisons with no controls, used to discuss selection and timing in 4(c).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DEV_CSV, ID, RESULTS_DIR  # noqa: E402
from src.features import build_features  # noqa: E402

FLAG = "Provider Changed Ownership in Last 12 Months"
# The flag covers the 12 months before the file's processing date (2026-10-01).
# An outcome inspection before this date happened before any change the flag can record.
WINDOW_START = "2025-10-01"
OUT = RESULTS_DIR / "inference" / "ownership_change_profile.csv"

d, y, _ = build_features(pd.read_csv(DEV_CSV, low_memory=False, dtype={ID: str}))
sold = d[FLAG].eq("Y")
inspected = pd.to_datetime(d["Rating Cycle 1 Standard Survey Health Date"])

measures = {
    "outcome: cycle 1 deficiencies": y,
    "prior-cycle (2/3) deficiencies": d["Rating Cycle 2/3 Total Number of Health Deficiencies"],
    "occupancy (residents / beds)": d["occupancy"],
    "total nurse hours per resident-day": d["Reported Total Nurse Staffing Hours per Resident per Day"],
    "total nursing staff turnover (%)": d["Total nursing staff turnover"],
    "certified beds": d["Number of Certified Beds"],
    "share for-profit": d["ownership3"].eq("for_profit").astype(float),
    "share in a chain": d["in_chain"].eq("Y").astype(float),
}
rows = [{"measure": k, "changed_owner": v[sold].mean(), "no_change": v[~sold].mean()} for k, v in measures.items()]
rows += [
    {"measure": "n facilities", "changed_owner": int(sold.sum()), "no_change": int((~sold).sum())},
    {"measure": f"n with outcome inspection before {WINDOW_START}",
     "changed_owner": int((inspected[sold] < WINDOW_START).sum()),
     "no_change": int((inspected[~sold] < WINDOW_START).sum())},
    {"measure": "n states", "changed_owner": d.loc[sold, "State"].nunique(), "no_change": d.loc[~sold, "State"].nunique()},
]
out = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT, index=False)
with pd.option_context("display.float_format", "{:.2f}".format):
    print(out.to_string(index=False))
print(f"wrote {OUT.relative_to(ROOT)}")
