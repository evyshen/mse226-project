"""Part 2, Section 3(b): refit the FROZEN inference spec on the holdout and compare with dev. Owner: Emily.

Run once, after the spec-freeze tag:
    python scripts/09_inference_holdout.py
Mechanics check without touching the holdout (fits a random quarter of dev, writes to /tmp only):
    python scripts/09_inference_holdout.py --test

Reuses design()/fit() from src/inference.py unchanged, with the dev-data state baseline (OH), so
dev and holdout coefficients are defined identically.

One technical step, which changes no estimate of interest: a state with exactly one complete-case
holdout facility has that facility fitted perfectly by its own indicator (leverage 1). Such a row
carries no information about any other coefficient, but HC3 divides by (1 - leverage)^2 = 0, which
would make every standard error undefined. Those rows (and their indicators) are dropped before the
fit, and the number dropped is reported. Point estimates of all other terms are unchanged by this.

Writes (aggregates only; no holdout rows are printed or saved):
  results/holdout/coefficients.csv   same columns as results/inference/dev_coefficients.csv
  results/holdout/comparison.csv     dev vs holdout by term: flags, a two-sample test of the
                                     difference (diff_z, diff_p), and practical effects
  results/holdout/fit_summary.json   n, dropped rows, counts of significant terms, CI width ratios
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR, DEV_CSV, ID, OUTCOME, RESULTS_DIR  # noqa: E402
from src.features import build_features  # noqa: E402
from src.inference import ALPHA, SPEC_CAT, SPEC_NUM, fit, state_baseline  # noqa: E402

HOLDOUT_CSV = DATA_DIR / "holdout.csv"
EXPECTED_HOLDOUT_SHA256 = "e4eeef335d68739e57d27c705a0dc9ce4fc2e07f3477efc369b56298ad6b2f02"


def spec_is_frozen():
    """True if src/inference.py is identical to its version at the spec-freeze tag."""
    try:
        subprocess.run(["git", "rev-parse", "spec-freeze"], cwd=ROOT, check=True, capture_output=True)
        return subprocess.run(["git", "diff", "--quiet", "spec-freeze", "--", "src/inference.py"],
                              cwd=ROOT).returncode == 0
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def drop_singleton_states(df):
    """Complete cases on the spec columns, minus states with a single complete-case facility."""
    cols = SPEC_NUM + list(SPEC_CAT) + [OUTCOME]
    cc = df.loc[df[cols].notna().all(axis=1)]
    counts = cc["State"].value_counts()
    singles = sorted(counts[counts == 1].index)
    return cc[~cc["State"].isin(singles)], len(cc), singles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="fit a random quarter of dev instead of the holdout")
    ap.add_argument("--force", action="store_true", help="overwrite existing holdout results")
    args = ap.parse_args()

    if not spec_is_frozen():
        sys.exit("src/inference.py differs from the spec-freeze tag (or the tag is missing). Stop.")

    dev, _, _ = build_features(pd.read_csv(DEV_CSV, low_memory=False, dtype={ID: str}))
    base = state_baseline(dev)
    dev_tab = pd.read_csv(RESULTS_DIR / "inference" / "dev_coefficients.csv", index_col="term")
    dev_n = json.loads((RESULTS_DIR / "inference" / "dev_fit_summary.json").read_text())["n_complete_case"]
    changes = pd.read_csv(RESULTS_DIR / "inference" / "dev_practical_effects.csv", index_col="term")["change"]

    if args.test:
        target = dev.sample(frac=0.25, random_state=226)
        out = Path("/tmp/09_test")
    else:
        out = RESULTS_DIR / "holdout"
        if (out / "coefficients.csv").exists() and not args.force:
            sys.exit("results/holdout/coefficients.csv exists: the holdout regression has been run.")
        raw = pd.read_csv(HOLDOUT_CSV, low_memory=False, dtype={ID: str})
        if hashlib.sha256("\n".join(sorted(raw[ID])).encode()).hexdigest() != EXPECTED_HOLDOUT_SHA256:
            sys.exit("data/holdout.csv is not the Part 1 holdout (facility-ID fingerprint differs).")
        target, _, _ = build_features(raw)

    n_with_outcome = len(target)
    kept, n_complete, singles = drop_singleton_states(target)
    tab, n, conv, hc3 = fit(kept, base)
    flag = "Provider Changed Ownership in Last 12 Months"
    if not np.isfinite(tab[["se_hc3", "p_hc3"]].to_numpy()).all():
        sys.exit("Non-finite HC3 standard errors: stop and inspect before writing anything.")

    # Dev vs holdout, term by term (terms in either fit; states absent from one side are NaN there).
    def side(t, tag):
        s = t[["coef", "ci_low_hc3", "ci_high_hc3", "p_hc3", "sig_hc3"]].copy()
        s["ci_width"] = s.ci_high_hc3 - s.ci_low_hc3
        return s.add_prefix(f"{tag}_")
    cmp = side(dev_tab, "dev").join(side(tab, "hold"), how="outer")
    cmp["is_state"] = cmp.index.str.startswith("state_")
    cmp["sign_changed"] = np.sign(cmp.dev_coef) != np.sign(cmp.hold_coef)
    cmp["sig_changed"] = cmp.dev_sig_hc3.astype("boolean") != cmp.hold_sig_hc3.astype("boolean")
    cmp["hold_outside_dev_ci"] = (cmp.hold_coef < cmp.dev_ci_low_hc3) | (cmp.hold_coef > cmp.dev_ci_high_hc3)
    cmp["ci_width_ratio"] = cmp.hold_ci_width / cmp.dev_ci_width
    cmp["change_in_dev_ses"] = (cmp.hold_coef - cmp.dev_coef) / dev_tab["se_hc3"].reindex(cmp.index)
    # Does the holdout estimate differ from dev by more than chance? The two samples are disjoint, so
    # the difference has SE sqrt(se_dev^2 + se_hold^2). Note "outside the dev CI" alone is a weak flag:
    # with no true difference it happens ~38% of the time, because the holdout estimate is noisy too.
    se_diff = np.sqrt(dev_tab["se_hc3"].reindex(cmp.index) ** 2 + tab["se_hc3"].reindex(cmp.index) ** 2)
    cmp["diff_z"] = (cmp.hold_coef - cmp.dev_coef) / se_diff
    cmp["diff_p"] = 2 * stats.norm.sf(cmp.diff_z.abs())
    # Practical size with the SAME realistic change as 3(a): 25th->75th dev percentile, or 0->1.
    cmp["realistic_change"] = changes.reindex(cmp.index)
    for tag in ("dev", "hold"):
        cmp[f"{tag}_effect"] = cmp[f"{tag}_coef"] * cmp.realistic_change
        cmp[f"{tag}_effect_ci_low"] = cmp[f"{tag}_ci_low_hc3"] * cmp.realistic_change
        cmp[f"{tag}_effect_ci_high"] = cmp[f"{tag}_ci_high_hc3"] * cmp.realistic_change
    cmp.index.name = "term"

    nonstate = cmp[~cmp.is_state & (cmp.index != "const")]
    summary = {
        "mode": "test (random quarter of dev)" if args.test else "holdout",
        "n_with_outcome": int(n_with_outcome), "n_complete_case": int(n_complete),
        "n_dropped_singleton_states": len(singles), "singleton_states": singles,
        "n_fit": int(n), "dev_n_fit": int(dev_n), "state_baseline": base, "alpha": ALPHA, "se_type": "HC3",
        "n_sig_hc3_nonstate": int(nonstate.hold_sig_hc3.sum()),
        "n_sig_hc3_state": int((cmp.loc[cmp.is_state, "hold_sig_hc3"].astype("boolean") == True).sum()),
        "n_state_terms": int(cmp.is_state.sum() - cmp.loc[cmp.is_state, "hold_coef"].isna().sum()),
        "median_ci_width_ratio_nonstate": float(nonstate.ci_width_ratio.median()),
        "expected_ci_width_ratio_sqrt_n": float(np.sqrt(dev_n / n)),
        "nonstate_sign_changes": nonstate.index[nonstate.sign_changed].tolist(),
        "nonstate_sig_changes": nonstate.index[nonstate.sig_changed.fillna(False).astype(bool)].tolist(),
        "nonstate_outside_dev_ci": nonstate.index[nonstate.hold_outside_dev_ci].tolist(),
        "nonstate_differ_p_lt_0.05": nonstate.index[nonstate.diff_p < ALPHA].tolist(),
        "r2_in_sample": float(conv.rsquared),
        "n_owner_change_in_fit": int(kept[flag].eq("Y").sum()),
        "dev_n_owner_change_in_fit": int(dev.loc[dev[SPEC_NUM + list(SPEC_CAT) + [OUTCOME]].notna().all(axis=1), flag].eq("Y").sum()),
    }

    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "coefficients.csv")
    cmp.to_csv(out / "comparison.csv")
    (out / "fit_summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    show = ["dev_coef", "hold_coef", "dev_ci_low_hc3", "dev_ci_high_hc3", "hold_ci_low_hc3", "hold_ci_high_hc3",
            "dev_p_hc3", "hold_p_hc3", "ci_width_ratio", "diff_z", "diff_p"]
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(nonstate.reindex(nonstate.diff_z.abs().sort_values(ascending=False).index)[show].to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
