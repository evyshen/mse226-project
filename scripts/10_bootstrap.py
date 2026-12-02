"""Section 3(c): bootstrap confidence intervals for the frozen spec (src/inference.py). Dev data only.

Two bootstraps, B = 10,000 each, seed 226 (Lecture 10):
  * case bootstrap  - resample the complete-case dev rows with replacement;
  * block bootstrap - resample chains with replacement, keeping all of a chain's facilities
                      (each independent facility is its own "chain"; groups from build_features()).

Each resample refits exactly the frozen OLS spec. The design matrix is built ONCE by src.inference.design()
on the full dev data (complete cases, fixed baselines incl. state = dev's most frequent state), and each
resample reuses those rows. Resampling the rows of that X is the same as resampling facilities and calling
design() again with the dev baseline, but avoids re-encoding 10,000 times.

Fast refit: a bootstrap resample is equivalent to OLS with integer frequency weights w (how often each row
was drawn), so beta_b solves (X'WX) beta = X'Wy. Checked against np.linalg.lstsq on an expanded resample
below. If a resample contains no facility with some indicator (e.g. PR has only 2 facilities), that
coefficient is not identified; it is recorded as NaN for that resample and n_valid_* reports how many remain.

Outputs
  results/inference/bootstrap_cis.csv      one row per term
  results/inference/bootstrap_summary.json run settings, timing, summary width ratios
  figures/bootstrap_hist.pdf / .png        bootstrap distributions of 3 coefficients (normal vs percentile check)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DEV_CSV, ID, RESULTS_DIR, ROOT, SEED   # noqa: E402
from src.features import build_features                         # noqa: E402
from src.inference import ALPHA, design, fit, state_baseline    # noqa: E402

B = 10_000
Z = stats.norm.ppf(1 - ALPHA / 2)
HIST_TERMS = ["prior_deficiencies", "nurse_hours", "occupancy"]


def wls_beta(XtX_w, Xty_w):
    """Solve the weighted normal equations; NaN for columns absent from the resample."""
    beta = np.full(XtX_w.shape[0], np.nan)
    act = np.diag(XtX_w) > 0
    if act.all():
        beta[:] = np.linalg.solve(XtX_w, Xty_w)
    else:
        beta[act] = np.linalg.solve(XtX_w[np.ix_(act, act)], Xty_w[act])
    return beta


def run_bootstrap(X, y, weight_draw, rng, label):
    draws = np.empty((B, X.shape[1]))
    t0 = time.perf_counter()
    for b in range(B):
        w = weight_draw(rng)
        Xw = X * w[:, None]
        draws[b] = wls_beta(Xw.T @ X, Xw.T @ y)
        if (b + 1) % 2500 == 0:
            print(f"  {label}: {b + 1:,}/{B:,} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return draws, time.perf_counter() - t0


def summarize(draws, coef, k):
    se = np.nanstd(draws, axis=0, ddof=1)
    lo_p, hi_p = np.nanpercentile(draws, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)], axis=0)
    return pd.DataFrame({
        f"se_{k}": se,
        f"ci_low_{k}_normal": coef - Z * se, f"ci_high_{k}_normal": coef + Z * se,
        f"ci_low_{k}_pct": lo_p, f"ci_high_{k}_pct": hi_p,
        f"bias_{k}": np.nanmean(draws, axis=0) - coef,
        f"skew_{k}": stats.skew(draws, axis=0, nan_policy="omit"),
        f"n_valid_{k}": np.isfinite(draws).sum(axis=0),
    })


if __name__ == "__main__":
    out = RESULTS_DIR / "inference"
    fig_dir = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    df, _, groups = build_features(pd.read_csv(DEV_CSV, low_memory=False, dtype={ID: str}))
    base = state_baseline(df)
    X_df, y_s, idx = design(df, base)
    terms = list(X_df.columns)
    X, y = X_df.to_numpy(float), y_s.to_numpy(float)
    n, p = X.shape

    # Original estimates + conventional/HC3 CIs come from Evy's file; check it matches the frozen spec.
    dev = pd.read_csv(out / "dev_coefficients.csv", index_col="term").loc[terms]
    tab, n_fit, _, _ = fit(df, base)
    assert n_fit == n and np.allclose(tab.loc[terms, "coef"], dev["coef"], atol=1e-10), "dev_coefficients.csv is stale"
    coef = dev["coef"].to_numpy()

    # Chain groups for the complete-case rows (groups is positional, aligned with df).
    g = pd.Series(groups, index=df.index).loc[idx]
    g_codes, g_uniques = pd.factorize(g)
    G = len(g_uniques)

    # Check: weighted solve == explicit lstsq on one expanded resample.
    rows = np.random.default_rng(0).integers(0, n, n)
    w_chk = np.bincount(rows, minlength=n).astype(float)
    Xw = X * w_chk[:, None]
    b_w = wls_beta(Xw.T @ X, Xw.T @ y)
    b_l = np.linalg.lstsq(X[rows], y[rows], rcond=None)[0]
    ok = np.isfinite(b_w)
    assert np.allclose(b_w[ok], b_l[ok], atol=1e-7), "weighted solve does not match lstsq"

    print(f"n = {n:,} complete-case dev rows, p = {p} terms, G = {G:,} chain groups, B = {B:,}, seed {SEED}")

    def case_w(rng):
        return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)

    def block_w(rng):
        return np.bincount(rng.integers(0, G, G), minlength=G).astype(float)[g_codes]

    case_draws, t_case = run_bootstrap(X, y, case_w, np.random.default_rng(SEED), "case")
    block_draws, t_block = run_bootstrap(X, y, block_w, np.random.default_rng(SEED), "block")

    res = pd.DataFrame({"term": terms, "coef": coef})
    for c in ["se_conv", "ci_low_conv", "ci_high_conv", "se_hc3", "ci_low_hc3", "ci_high_hc3", "p_hc3"]:
        res[c] = dev[c].to_numpy()
    res = pd.concat([res, summarize(case_draws, coef, "case"), summarize(block_draws, coef, "block")], axis=1)

    w_hc3 = res.ci_high_hc3 - res.ci_low_hc3
    res["ratio_conv_to_hc3"] = (res.ci_high_conv - res.ci_low_conv) / w_hc3
    for k in ["case", "block"]:
        for m in ["normal", "pct"]:
            res[f"ratio_{k}_{m}_to_hc3"] = (res[f"ci_high_{k}_{m}"] - res[f"ci_low_{k}_{m}"]) / w_hc3
    res["ratio_block_to_case_se"] = res.se_block / res.se_case
    for k in ["case", "block"]:
        res[f"pct_excludes_0_{k}"] = (res[f"ci_low_{k}_pct"] > 0) | (res[f"ci_high_{k}_pct"] < 0)
    res["family"] = np.where(res.term == "const", "intercept",
                             np.where(res.term.str.startswith("state_"), "state", "substantive"))
    res.to_csv(out / "bootstrap_cis.csv", index=False)

    sub, st = res[res.family == "substantive"], res[res.family == "state"]
    ug = pd.Series(g_uniques)
    summary = {
        "B": B, "seed": SEED, "n": n, "p": p, "n_chain_groups": G,
        "n_groups_chains": int(ug.str.startswith("chain_").sum()),
        "n_groups_independent": int(ug.str.startswith("ind_").sum()),
        "seconds_case": round(t_case, 1), "seconds_block": round(t_block, 1),
        "n_substantive_terms": int(len(sub)), "n_state_terms": int(len(st)),
        "median_ratio_conv_to_hc3_substantive": float(sub.ratio_conv_to_hc3.median()),
        "median_ratio_case_normal_to_hc3_substantive": float(sub.ratio_case_normal_to_hc3.median()),
        "median_ratio_block_normal_to_hc3_substantive": float(sub.ratio_block_normal_to_hc3.median()),
        "median_ratio_block_to_case_se_substantive": float(sub.ratio_block_to_case_se.median()),
        "median_ratio_block_to_case_se_state": float(st.ratio_block_to_case_se.median()),
        "max_abs_skew_case_substantive": float(sub.skew_case.abs().max()),
        "max_abs_skew_block_substantive": float(sub.skew_block.abs().max()),
        "n_substantive_sig_hc3": int((sub.p_hc3 < ALPHA).sum()),
        "n_substantive_pct_excl0_case": int(sub.pct_excludes_0_case.sum()),
        "n_substantive_pct_excl0_block": int(sub.pct_excludes_0_block.sum()),
        "terms_with_missing_draws": {t: {"case": int(B - a), "block": int(B - b)} for t, a, b in
                                     zip(res.term, res.n_valid_case, res.n_valid_block) if a < B or b < B},
    }

    # ---- Diagnostic 1: why is the occupancy bootstrap distribution skewed? Influence of single rows on the
    # occupancy coefficient (exact leave-one-out change, DFBETA = (X'X)^-1 x_i e_i / (1 - h_i)).
    import statsmodels.api as sm
    XtXi = np.linalg.inv(X.T @ X)
    e = y - X @ (XtXi @ (X.T @ y))
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    j_occ = terms.index("occupancy")
    dfbeta = (X @ XtXi[:, j_occ]) * e / (1 - h)
    i_top = int(np.argmax(np.abs(dfbeta)))
    occ = X[:, j_occ]
    keep = np.arange(n) != i_top
    hc3_drop1 = sm.OLS(y[keep], X[keep]).fit(cov_type="HC3")
    summary["occupancy_check"] = {
        "occupancy_median": float(np.median(occ)), "occupancy_max": float(occ.max()),
        "n_occupancy_above_1": int((occ > 1).sum()),
        "most_influential_row_occupancy": float(occ[i_top]),
        "most_influential_row_leverage": float(h[i_top]),
        "coef_change_if_dropped": float(-dfbeta[i_top]),
        "second_largest_abs_change": float(np.sort(np.abs(dfbeta))[-2]),
        "coef_without_that_row": float(hc3_drop1.params[j_occ]),
        "hc3_ci_without_that_row": [float(v) for v in hc3_drop1.conf_int(ALPHA)[j_occ]],
        "p_hc3_without_that_row": float(hc3_drop1.pvalues[j_occ]),
        "share_case_resamples_including_a_given_row": float(1 - (1 - 1 / n) ** n),
    }
    # ---- Diagnostic 2: are a state's facilities concentrated in a few chains (would explain why block SEs
    # inflate more for state indicators)?
    states = df.loc[idx, "State"].astype(str).to_numpy()
    blk = pd.DataFrame({"state": states, "g": g.to_numpy()})
    top_share = blk.groupby("state").g.agg(lambda s: s.value_counts().iloc[0] / len(s))
    in_chain = blk.g.str.startswith("chain_")
    n_states_per_chain = blk[in_chain].groupby("g").state.nunique()
    st_ratio = st.set_index(st.term.str[6:]).ratio_block_to_case_se
    summary["state_chain_check"] = {
        "median_share_of_state_in_its_largest_chain": float(top_share.median()),
        "chains_in_more_than_one_state": int((n_states_per_chain > 1).sum()),
        "n_chains": int(len(n_states_per_chain)),
        "share_of_chain_facilities_in_multistate_chains": float(blk[in_chain].g.map(n_states_per_chain).gt(1).mean()),
        "corr_state_se_ratio_vs_largest_chain_share": float(np.corrcoef(st_ratio, top_share.loc[st_ratio.index])[0, 1]),
    }
    (out / "bootstrap_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # ---- Histograms: symmetric (normal CI fine) or skewed (use percentile)?
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(HIST_TERMS), figsize=(9, 2.9))
    for ax, t in zip(axes, HIST_TERMS):
        j = terms.index(t)
        r = res.iloc[j]
        for draws, k, col in [(case_draws, "case", "#4C72B0"), (block_draws, "block", "#DD8452")]:
            ax.hist(draws[:, j], bins=80, density=True, alpha=0.45, color=col,
                    label=f"{k} bootstrap (skew {r[f'skew_{k}']:.2f})")
        xs = np.linspace(*ax.get_xlim(), 300)
        ax.plot(xs, stats.norm.pdf(xs, r.coef, r.se_hc3), color="k", lw=1, label="normal with HC3 SE")
        ax.axvline(r.coef, color="k", ls=":", lw=1)
        ax.set_title(t)
        ax.set_xlabel("coefficient (deficiencies per unit)")
        ax.set_yticks([])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.4)   # headroom so the legend doesn't cover the histogram
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.suptitle(f"Bootstrap distributions, B = {B:,} each (dotted line: dev estimate)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "bootstrap_hist.pdf")
    fig.savefig(fig_dir / "bootstrap_hist.png", dpi=200)

    pd.set_option("display.width", 250)
    cols = ["term", "coef", "ratio_conv_to_hc3", "ratio_case_normal_to_hc3", "ratio_case_pct_to_hc3",
            "ratio_block_normal_to_hc3", "ratio_block_pct_to_hc3", "skew_case", "skew_block"]
    print(sub[cols].round(3).to_string(index=False))
