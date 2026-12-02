"""Section 3(d): multiple-testing corrections for the frozen spec's HC3 p-values. Dev data results only.

Input: results/inference/dev_coefficients.csv (Evy, scripts/08_inference_dev.py), column p_hc3.
Corrections: Bonferroni and Benjamini-Hochberg at alpha = 0.05 (statsmodels multipletests,
methods "bonferroni" and "fdr_bh").

Families (each corrected separately):
  A  substantive coefficients only: the 9 numeric terms + ownership (2), chain, ownership change, urban.
     State indicators are controls for inspector strictness, not hypotheses, so they are excluded.
  B  every coefficient except the intercept (substantive + 51 state indicators).

Output: results/inference/multiple_testing.csv, long format, one row per (family, term):
  family, m, term, p_raw, p_adj_bonferroni, p_adj_bh, sig_raw, sig_bonferroni, sig_bh
"""
import sys
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR      # noqa: E402
from src.inference import ALPHA         # noqa: E402

if __name__ == "__main__":
    out = RESULTS_DIR / "inference"
    dev = pd.read_csv(out / "dev_coefficients.csv")
    dev = dev[dev.term != "const"]
    families = {
        "A_substantive": dev[~dev.term.str.startswith("state_")],
        "B_all_but_intercept": dev,
    }
    rows = []
    for fam, d in families.items():
        p = d.p_hc3.to_numpy()
        rej_b, padj_b, _, _ = multipletests(p, alpha=ALPHA, method="bonferroni")
        rej_h, padj_h, _, _ = multipletests(p, alpha=ALPHA, method="fdr_bh")
        rows.append(pd.DataFrame({
            "family": fam, "m": len(d), "term": d.term.to_numpy(), "p_raw": p,
            "p_adj_bonferroni": padj_b, "p_adj_bh": padj_h,
            "sig_raw": p < ALPHA, "sig_bonferroni": rej_b, "sig_bh": rej_h,
        }))
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(out / "multiple_testing.csv", index=False)

    summ = res.groupby("family").agg(m=("m", "first"), sig_raw=("sig_raw", "sum"),
                                     sig_bonferroni=("sig_bonferroni", "sum"), sig_bh=("sig_bh", "sum"))
    summ["bonferroni_threshold"] = ALPHA / summ.m
    summ.to_csv(out / "multiple_testing_summary.csv")
    print(summ.to_string())
    lost = res[res.sig_raw & ~(res.sig_bonferroni & res.sig_bh)]
    print("\nSignificant raw but not after a correction:")
    print(lost[["family", "term", "p_raw", "sig_bonferroni", "sig_bh"]].to_string(index=False))
    pd.set_option("display.width", 200)
    print("\nFamily A:")
    print(res[res.family == "A_substantive"].drop(columns=["family", "m"]).to_string(index=False))
