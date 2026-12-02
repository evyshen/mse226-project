"""Figure 2 (Part 2 figures page): coefficient plot for the key coefficients of the frozen spec.

For each coefficient (own small panel, because units differ): point estimate and 95% CI under
  conventional (dev), HC3 (dev), block bootstrap by chain (dev, percentile), HC3 (holdout).

Inputs (aggregate CSVs only; this script never reads any data file):
  results/inference/dev_coefficients.csv   (scripts/08, Evy)
  results/inference/bootstrap_cis.csv      (scripts/10, Alex)
  results/holdout/coefficients.csv         (scripts/09, Emily; same columns as dev_coefficients.csv)
Output: figures/fig2.pdf (+ .png preview)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR, ROOT   # noqa: E402

# Alex's choice (2026-12-01): the coefficients on the plot = the ones the text and Table 1 discuss:
# the 8 substantive terms significant under HC3 on dev (and after both corrections, family A).
TERMS = ["prior_deficiencies", "nurse_hours", "nursing_turnover", "rn_turnover",
         "admin_departures", "log_beds", "own_non_profit", "own_government"]
LABELS = {
    "prior_deficiencies": "Prior-cycle deficiencies\n(per deficiency)",
    "nurse_hours": "Nurse staffing\n(per hour/resident/day)",
    "nursing_turnover": "Nursing staff turnover\n(per percentage point)",
    "rn_turnover": "RN turnover\n(per percentage point)",
    "admin_departures": "Administrator departures\n(per departure)",
    "log_beds": "log(1 + beds)\n(per log unit)",
    "own_non_profit": "Non-profit vs for-profit",
    "own_government": "Government vs for-profit",
    "occupancy": "Occupancy\n(per 1.0 = 100 pts)",
    "case_mix": "Case-mix index", "rn_share": "RN share of hours",
}
# (label, column prefix in the merged table, color)
INTERVALS = [
    ("Conventional (dev)", "conv", "#8C8C8C"),
    ("HC3 (dev)", "hc3", "#4C72B0"),
    ("Block bootstrap, percentile (dev)", "block_pct", "#DD8452"),
    ("HC3 (holdout)", "hold", "#55A868"),
]

if __name__ == "__main__":
    hold_path = RESULTS_DIR / "holdout" / "coefficients.csv"
    if not hold_path.exists():
        sys.exit(f"{hold_path} not found: run scripts/09_inference_holdout.py (Emily) first.")
    boot = pd.read_csv(RESULTS_DIR / "inference" / "bootstrap_cis.csv", index_col="term")
    hold = pd.read_csv(hold_path, index_col="term")
    t = boot.loc[TERMS].copy()
    t["coef_hold"] = hold.loc[TERMS, "coef"]
    t["ci_low_hold"], t["ci_high_hold"] = hold.loc[TERMS, "ci_low_hc3"], hold.loc[TERMS, "ci_high_hc3"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    ncol = 4
    nrow = -(-len(TERMS) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5, 1.85 * nrow + 0.5))
    for ax, term in zip(axes.flat, TERMS):
        r = t.loc[term]
        for i, (lab, k, col) in enumerate(INTERVALS):
            y = len(INTERVALS) - 1 - i
            est = r.coef_hold if k == "hold" else r.coef
            lo, hi = r[f"ci_low_{k}"], r[f"ci_high_{k}"]
            ax.plot([lo, hi], [y, y], color=col, lw=2.2, solid_capstyle="butt")
            ax.plot(est, y, "o", color=col, ms=4, label=lab)
        ax.axvline(0, color="k", lw=0.6, ls=":")
        ax.set_title(LABELS.get(term, term))
        ax.set_yticks([])
        ax.set_ylim(-0.7, len(INTERVALS) - 0.3)
        ax.tick_params(axis="x", labelsize=7)
    for ax in list(axes.flat)[len(TERMS):]:
        ax.axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(INTERVALS), frameon=False, fontsize=7.5)
    fig.supxlabel("Change in deficiencies per unit (95% CI)", y=0.085, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "fig2.pdf")
    fig.savefig(out / "fig2.png", dpi=200)
    print("wrote figures/fig2.pdf")
