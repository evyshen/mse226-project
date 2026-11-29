"""Part 2, Section 2: score the saved Part 1 pipeline on the holdout. Owner: Emily.

Run once, after the Part 1 pipeline was frozen (tag part1):
    python scripts/07_holdout_prediction.py

What it does
  1. Checks that data/holdout.csv is the exact 20% holdout from Part 1 (facility-ID
     fingerprint written by 01_dedup_and_split.py). Stops otherwise.
  2. Builds features with the shared build_features(), which drops rows with a
     missing outcome, and reports how many were dropped.
  3. Scores the saved pipeline (models/final_pipeline.joblib, lasso on FS2) unchanged,
     and the baseline that predicts the development-data mean for every facility.
  4. Writes results/holdout/prediction.csv: holdout RMSE and MAE for both models, with
     the Part 1 cross-validation numbers (results/cv_results.csv) beside them.

Only aggregate metrics are printed or saved; no holdout rows leave this script.
Refuses to overwrite an existing results file, so the holdout is scored once.
Built for scikit-learn 1.7.2, the version the pipeline was saved with.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR, DEV_CSV, ID, MODELS_DIR, RESULTS_DIR  # noqa: E402
from src.features import build_features  # noqa: E402

HOLDOUT_CSV = DATA_DIR / "holdout.csv"
OUT_CSV = RESULTS_DIR / "holdout" / "prediction.csv"
# Fingerprint of the 2,938 holdout facility IDs, from 01_dedup_and_split.py.
EXPECTED_HOLDOUT_SHA256 = "e4eeef335d68739e57d27c705a0dc9ce4fc2e07f3477efc369b56298ad6b2f02"
PIPELINE_SKLEARN = "1.7.2"


def rmse_mae(y, yhat):
    return root_mean_squared_error(y, yhat), mean_absolute_error(y, yhat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing results file")
    args = ap.parse_args()

    if OUT_CSV.exists() and not args.force:
        sys.exit(f"{OUT_CSV} already exists: the holdout has been scored. Use --force only to rerun on purpose.")
    if sklearn.__version__ != PIPELINE_SKLEARN:
        sys.exit(f"scikit-learn {sklearn.__version__} installed; the pipeline was saved with {PIPELINE_SKLEARN}.")

    raw = pd.read_csv(HOLDOUT_CSV, low_memory=False, dtype={ID: str})
    fp = hashlib.sha256("\n".join(sorted(raw[ID])).encode()).hexdigest()
    if fp != EXPECTED_HOLDOUT_SHA256:
        sys.exit("data/holdout.csv is not the Part 1 holdout (facility-ID fingerprint differs).")

    hold, y, _ = build_features(raw)
    n_raw, n = len(raw), len(hold)

    # Baseline: the development-data mean, the same rule as the Part 1 baseline.
    _, y_dev, _ = build_features(pd.read_csv(DEV_CSV, low_memory=False, dtype={ID: str}))
    dev_mean = float(y_dev.mean())

    pipe = joblib.load(MODELS_DIR / "final_pipeline.joblib")
    yhat = pipe.predict(hold)
    lasso = rmse_mae(y, yhat)
    base = rmse_mae(y, np.full(n, dev_mean))

    cv = pd.read_csv(RESULTS_DIR / "cv_results.csv")
    cv_lasso = cv[(cv.algorithm == "Lasso") & (cv.feature_set == "FS2")].iloc[0]
    cv_base = cv[cv.algorithm.str.startswith("Baseline")].iloc[0]

    table = pd.DataFrame([
        {"model": "Lasso, FS2 (final pipeline)",
         "holdout_rmse": lasso[0], "holdout_mae": lasso[1],
         "cv_rmse_mean": cv_lasso.rmse_mean, "cv_rmse_sd": cv_lasso.rmse_sd, "cv_mae": cv_lasso.mae_mean},
        {"model": f"Baseline (dev mean = {dev_mean:.2f})",
         "holdout_rmse": base[0], "holdout_mae": base[1],
         "cv_rmse_mean": cv_base.rmse_mean, "cv_rmse_sd": cv_base.rmse_sd, "cv_mae": cv_base.mae_mean},
    ])
    table["n_holdout_scored"] = n
    table["n_holdout_dropped_missing_outcome"] = n_raw - n
    table["n_dev_rows"] = len(y_dev)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False)

    print(f"holdout rows: {n_raw}; dropped (missing outcome): {n_raw - n}; scored: {n}")
    print(f"dev mean used by baseline: {dev_mean:.3f} (n={len(y_dev)})")
    with pd.option_context("display.width", 140, "display.float_format", "{:.3f}".format):
        print(table.iloc[:, :6].to_string(index=False))
    print(f"wrote {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
