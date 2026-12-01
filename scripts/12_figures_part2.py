"""Figure 1 of the Part 2 report: effects of a 25th->75th percentile change (indicators 0->1) with 95% CIs.
The figure is drawn in LaTeX (pgfplots) from the numbers this script writes, so the report needs no image upload.
Inputs: results/inference/dev_practical_effects.csv, bootstrap_cis.csv, and results/holdout/coefficients.csv
(Emily, script 09) if present. Writes results/inference/figure1_effects.csv."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR   # noqa: E402

TERMS = ["prior_deficiencies", "log_beds", "rn_turnover", "nursing_turnover", "admin_departures",
         "nurse_hours", "own_non_profit", "own_government"]

if __name__ == "__main__":
    pe = pd.read_csv(RESULTS_DIR / "inference" / "dev_practical_effects.csv").set_index("term")
    bs = pd.read_csv(RESULTS_DIR / "inference" / "bootstrap_cis.csv").set_index("term")
    hold_path = RESULTS_DIR / "holdout" / "coefficients.csv"
    hold = pd.read_csv(hold_path, index_col=0) if hold_path.exists() else None
    rows = []
    for t in TERMS:
        ch = pe.loc[t, "change"]
        r = {"term": t, "change": ch, "dev_effect": pe.loc[t, "effect"],
             "dev_hc3_low": pe.loc[t, "effect_ci_low"], "dev_hc3_high": pe.loc[t, "effect_ci_high"],
             "dev_block_low": bs.loc[t, "ci_low_block_pct"] * ch, "dev_block_high": bs.loc[t, "ci_high_block_pct"] * ch}
        if hold is not None and t in hold.index:
            h = hold.loc[t]
            r.update({"holdout_effect": h["coef"] * ch, "holdout_hc3_low": h["ci_low_hc3"] * ch,
                      "holdout_hc3_high": h["ci_high_hc3"] * ch})
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "inference" / "figure1_effects.csv", index=False)
    print(out.round(2).to_string(index=False))
    if hold is None:
        print("note: holdout columns missing until results/holdout/coefficients.csv (script 09) is committed")
