"""Section 3(a): fit the frozen spec (src/inference.py) on development data. Dev data only.
Writes results/inference/dev_coefficients.csv and results/inference/dev_fit_summary.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DEV_CSV, ID, RESULTS_DIR      # noqa: E402
from src.features import build_features               # noqa: E402
from src.inference import SHORT, SPEC_NUM, design, fit, state_baseline  # noqa: E402

if __name__ == "__main__":
    out = RESULTS_DIR / "inference"
    out.mkdir(parents=True, exist_ok=True)
    df, y, _ = build_features(pd.read_csv(DEV_CSV, low_memory=False, dtype={ID: str}))
    base = state_baseline(df)
    tab, n, conv, hc3 = fit(df, base)
    tab.to_csv(out / "dev_coefficients.csv")
    nonstate = tab[~tab.index.str.startswith("state_") & (tab.index != "const")]
    states = tab[tab.index.str.startswith("state_")]
    summary = {
        "n_complete_case": n, "n_dev_with_outcome": int(len(df)), "share_kept": n / len(df),
        "state_baseline": base, "n_terms_excl_intercept": int(len(tab) - 1),
        "n_nonstate_terms": int(len(nonstate)), "n_state_terms": int(len(states)),
        "n_sig_hc3_nonstate": int(nonstate.sig_hc3.sum()), "n_sig_hc3_state": int(states.sig_hc3.sum()),
        "r2_in_sample": conv.rsquared, "alpha": 0.05, "se_type": "HC3",
        "mean_se_ratio_hc3_over_conv_nonstate": float((nonstate.se_hc3 / nonstate.se_conv).mean()),
    }
    # Practical size: effect of moving each numeric feature from its 25th to 75th percentile
    # (complete-case dev sample); binary terms: effect of the indicator switching 0 -> 1.
    X, _, _ = design(df, base)
    rows = []
    for term in nonstate.index:
        if term in SHORT.values():
            q25, q75 = X[term].quantile([0.25, 0.75])
            change, label = q75 - q25, f"25th->75th pct ({q25:.3g} -> {q75:.3g})"
        else:
            change, label = 1.0, "indicator 0 -> 1"
        r = tab.loc[term]
        rows.append({"term": term, "change": change, "change_label": label,
                     "effect": r.coef * change, "effect_ci_low": r.ci_low_hc3 * change,
                     "effect_ci_high": r.ci_high_hc3 * change, "p_hc3": r.p_hc3, "sig_hc3": r.sig_hc3})
    pd.DataFrame(rows).to_csv(out / "dev_practical_effects.csv", index=False)
    summary["outcome_mean_complete_case"] = float(y.loc[X.index].mean())
    (out / "dev_fit_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(nonstate[["coef", "se_conv", "se_hc3", "ci_low_hc3", "ci_high_hc3", "p_hc3", "sig_hc3"]].round(4).to_string())
