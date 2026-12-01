"""Section 3(c): bootstrap confidence intervals for the frozen spec (src/inference.py). Dev data only.

Two bootstraps, B = 10,000 each, seed 226 (Lecture 10):
  * case bootstrap: resample facilities with replacement
  * block bootstrap: resample chains with replacement, keeping all of a chain's facilities together;
    each independent facility is its own block (Lecture 10's Netflix example: resample the unit that
    is independent)
Each replicate refits OLS on exactly the frozen design matrix, using resampling weights.
Writes results/inference/bootstrap_cis.csv and results/inference/bootstrap_summary.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DEV_CSV, ID, RESULTS_DIR, SEED            # noqa: E402
from src.features import build_features                          # noqa: E402
from src.inference import design, state_baseline                 # noqa: E402

B = 10_000


def weighted_ols(X, y, w):
    """OLS with resampling weights. pinv keeps the fit defined when a resample omits every facility
    of a rare state (that state's indicator is then all zero); the other coefficients are unaffected."""
    Xw = X * w[:, None]
    return np.linalg.pinv(X.T @ Xw) @ (Xw.T @ y)


if __name__ == "__main__":
    t0 = time.time()
    df, _, groups = build_features(pd.read_csv(DEV_CSV, low_memory=False, dtype={ID: str}))
    groups = pd.Series(groups, index=df.index)
    X, y, idx = design(df, state_baseline(df))
    names = list(X.columns)
    Xa, ya = X.to_numpy(float), y.to_numpy(float)
    g = pd.factorize(groups.loc[idx])[0]
    n, G = len(ya), g.max() + 1
    rng = np.random.default_rng(SEED)
    case = np.empty((B, len(names)))
    block = np.empty((B, len(names)))
    singular = {"case": 0, "block": 0}
    for b in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        singular["case"] += int((w @ (Xa != 0) == 0).any())
        case[b] = weighted_ols(Xa, ya, w)
        wg = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)[g]
        singular["block"] += int((wg @ (Xa != 0) == 0).any())
        block[b] = weighted_ols(Xa, ya, wg)
    dev = pd.read_csv(RESULTS_DIR / "inference" / "dev_coefficients.csv", index_col="term")
    rows = []
    for j, term in enumerate(names):
        r = dev.loc[term]
        row = {"term": term, "coef": r.coef,
               "ci_low_conv": r.ci_low_conv, "ci_high_conv": r.ci_high_conv,
               "ci_low_hc3": r.ci_low_hc3, "ci_high_hc3": r.ci_high_hc3, "se_conv": r.se_conv, "se_hc3": r.se_hc3}
        for lab, arr in [("case", case[:, j]), ("block", block[:, j])]:
            a = arr[~np.isnan(arr)]
            se = a.std(ddof=1)
            row.update({f"se_{lab}": se,
                        f"ci_low_{lab}_normal": r.coef - 1.96 * se, f"ci_high_{lab}_normal": r.coef + 1.96 * se,
                        f"ci_low_{lab}_pct": np.percentile(a, 2.5), f"ci_high_{lab}_pct": np.percentile(a, 97.5),
                        f"skew_{lab}": float(pd.Series(a).skew())})
        for lab in ["conv", "case", "block"]:
            row[f"width_ratio_{lab}_vs_hc3"] = row[f"se_{lab}"] / r.se_hc3
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "inference" / "bootstrap_cis.csv", index=False)
    ns = out[~out.term.str.startswith("state_") & (out.term != "const")]
    summary = {"B": B, "seed": SEED, "n": n, "n_blocks": int(G), "replicates_missing_a_state": singular,
               "median_width_ratio_nonstate": {k: float(ns[f"width_ratio_{k}_vs_hc3"].median()) for k in ["conv", "case", "block"]},
               "max_abs_skew_nonstate": {k: float(ns[f"skew_{k}"].abs().max()) for k in ["case", "block"]},
               "seconds": round(time.time() - t0, 1)}
    (RESULTS_DIR / "inference" / "bootstrap_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    cols = ["term", "coef", "se_conv", "se_hc3", "se_case", "se_block", "width_ratio_block_vs_hc3",
            "ci_low_block_pct", "ci_high_block_pct", "skew_block"]
    print(ns[cols].round(3).to_string(index=False))
