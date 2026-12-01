"""Section 3(d): multiple-testing corrections for the development-data p-values (HC3) from 3(a).

Bonferroni (controls the chance of any false positive) and Benjamini-Hochberg (controls the expected
share of false positives among the coefficients called significant), alpha = 0.05, for two families:
  A: the 14 substantive coefficients (state indicators are controls, not hypotheses)
  B: every coefficient except the intercept (65)
Writes results/inference/multiple_testing.csv and results/inference/multiple_testing_summary.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR   # noqa: E402

ALPHA = 0.05

if __name__ == "__main__":
    dev = pd.read_csv(RESULTS_DIR / "inference" / "dev_coefficients.csv", index_col="term").drop(index="const")
    families = {"A_substantive": dev[~dev.index.str.startswith("state_")], "B_all": dev}
    rows, summary = [], {}
    for fam, d in families.items():
        p = d["p_hc3"]
        bonf = multipletests(p, alpha=ALPHA, method="bonferroni")[0]
        bh = multipletests(p, alpha=ALPHA, method="fdr_bh")[0]
        for term, pv, s0, s1, s2 in zip(d.index, p, p < ALPHA, bonf, bh):
            rows.append({"family": fam, "term": term, "p_hc3": pv, "sig_raw": s0, "sig_bonferroni": s1, "sig_bh": s2})
        summary[fam] = {"m": int(len(d)), "bonferroni_threshold": ALPHA / len(d), "n_sig_raw": int((p < ALPHA).sum()),
                        "n_sig_bonferroni": int(bonf.sum()), "n_sig_bh": int(bh.sum()),
                        "lost_under_bonferroni": [t for t, a, b in zip(d.index, p < ALPHA, bonf) if a and not b],
                        "lost_under_bh": [t for t, a, b in zip(d.index, p < ALPHA, bh) if a and not b]}
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "inference" / "multiple_testing.csv", index=False)
    (RESULTS_DIR / "inference" / "multiple_testing_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
