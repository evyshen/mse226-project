"""FROZEN inference specification for Part 2 (tag: spec-freeze). Chosen on development data only.

Do not edit after the spec-freeze tag: Section 3(b) refits exactly this model on the holdout, and
3(c)-(d) reuse it. Rationale for every choice is in DECISIONS.md ("Part 2: inference spec").

Model: OLS of the Part 1 outcome (deficiency count, original scale) on the columns below, with HC3
robust standard errors (Lecture 9). Missing values: complete cases on the spec's columns.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import OUTCOME

PRIOR = "Rating Cycle 2/3 Total Number of Health Deficiencies"
SPEC_NUM = [
    PRIOR,                                                        # inspection history (1 of 7 near-duplicates)
    "Reported Total Nurse Staffing Hours per Resident per Day",   # staffing level
    "rn_share",                                                   # RN share of nursing hours (0-1)
    "Total nursing staff turnover",                               # percent
    "Registered Nurse turnover",                                  # percent
    "Number of administrators who have left the nursing home",
    "log_beds",                                                   # log(1 + certified beds)
    "Nursing Case-Mix Index",                                     # resident acuity
    "occupancy",                                                  # residents / beds
]
SPEC_CAT = {                                  # column -> baseline level
    "ownership3": "for_profit",
    "in_chain": "N",
    "Provider Changed Ownership in Last 12 Months": "N",
    "Urban": "N",
    "State": None,                            # None = most frequent state in the data passed to design()
}
MISSING = "complete_case"
ALPHA = 0.05

# Short names used in every results table, the report and the figure.
SHORT = {
    PRIOR: "prior_deficiencies",
    "Reported Total Nurse Staffing Hours per Resident per Day": "nurse_hours",
    "rn_share": "rn_share",
    "Total nursing staff turnover": "nursing_turnover",
    "Registered Nurse turnover": "rn_turnover",
    "Number of administrators who have left the nursing home": "admin_departures",
    "log_beds": "log_beds",
    "Nursing Case-Mix Index": "case_mix",
    "occupancy": "occupancy",
}


def design(df, state_baseline=None):
    """Return (X, y, used_index). Complete cases on the spec columns; one-hot with fixed baselines.

    state_baseline: pass the dev-data baseline when fitting the holdout so both fits share it.
    """
    cols = SPEC_NUM + list(SPEC_CAT) + [OUTCOME]
    d = df.loc[df[cols].notna().all(axis=1), cols].copy()
    X = d[SPEC_NUM].rename(columns=SHORT).astype(float)
    for c, base in SPEC_CAT.items():
        if c == "State":
            base = state_baseline or d[c].value_counts().idxmax()
        levels = [lv for lv in sorted(d[c].astype(str).unique()) if lv != base]
        short = {"ownership3": "own", "in_chain": "chain", "Urban": "urban",
                 "Provider Changed Ownership in Last 12 Months": "owner_change", "State": "state"}[c]
        for lv in levels:
            X[f"{short}_{lv}"] = (d[c].astype(str) == lv).astype(float)
    X = sm.add_constant(X, has_constant="add")
    return X, d[OUTCOME].astype(float), d.index


def state_baseline(df):
    cols = SPEC_NUM + list(SPEC_CAT) + [OUTCOME]
    return df.loc[df[cols].notna().all(axis=1), "State"].value_counts().idxmax()


def fit(df, state_base=None):
    """Fit OLS; return (table, n, conventional_results, hc3_results)."""
    X, y, idx = design(df, state_base)
    conv = sm.OLS(y, X).fit()
    hc3 = sm.OLS(y, X).fit(cov_type="HC3")
    ci_c, ci_r = conv.conf_int(ALPHA), hc3.conf_int(ALPHA)
    tab = pd.DataFrame({
        "coef": conv.params,
        "se_conv": conv.bse, "ci_low_conv": ci_c[0], "ci_high_conv": ci_c[1], "p_conv": conv.pvalues,
        "se_hc3": hc3.bse, "ci_low_hc3": ci_r[0], "ci_high_hc3": ci_r[1], "p_hc3": hc3.pvalues,
    })
    tab["sig_hc3"] = tab["p_hc3"] < ALPHA
    tab.index.name = "term"
    return tab, len(y), conv, hc3
