# Decision log: Person C (Evy), Part 1

Every modeling choice, the alternatives considered, and why. Lecture numbers refer to the MS&E 226 slides.
Choices marked **provisional** belong to Emily (outcome, stakeholder) or Alex (feature sets, Model 1). They were set
so the pipeline could run, and they change in one place (`src/config.py`, `src/features.py`).

## Reconciled with Emily's Overleaf text (2026-11-06)

- **Outcome, stakeholder and leakage rule:** Emily's Sections 1–2 match P1–P3 below, so no change was needed.
- **QM ratings:** Emily's rule in 1(b) allows the QM ratings and the chain-average staffing and QM ratings. We still leave them out by choice (P5), and the report labels this "not used by choice" rather than leakage. It's an open item for Alex/Emily; adding them means rerunning `02` through `04`.
- **Log target:** Emily's Section 2 commits to also fitting on log(1+Y). Done as C18; all log variants are worse on count-scale RMSE.

## Section 5 EDA (Alex, merged 2026-11-06)

`scripts/06_eda.py` reproduces every CSV in Alex's deliverable byte for byte from `data/dev.csv`. It loads data through
`build_features()`, uses Pearson correlations only, and has no tests or p-values. One change on merge: Figure 1(a)'s axis
label said "most recent standard inspection". It now says "most recent rating cycle", to match Emily's outcome
definition (standard inspection plus complaint investigations).

**Open feature-set questions raised by the EDA** (see `reviews/B_feature_set_suggestions.md`). Any change means rerunning 02–05:

- Staffing Rating (r = −0.25 with the outcome) is stronger than any reported-hours column, and its largest correlation
  with an FS2 column is only 0.57. That weakens P5's "redundant" reason for leaving it out.
- `With a Resident and Family Council`: blank (5.1%) probably means "none", but mode imputation codes it as "Resident".
- Near-duplicate pairs (r ≥ 0.95) make OLS coefficients hard to read. Lasso handles them.

## Inputs assumed (provisional, owned by A and B)

| # | Decision | Rationale |
|---|---|---|
| P1 | Outcome = `Rating Cycle 1 Total Number of Health Deficiencies` (state survey agency stakeholder) | Avoids recomputing CMS's Overall Rating formula; a count in the agency's units (L1, L5). |
| P2 | Drop 31 dev rows with missing outcome, leaving 11,717 | You can't evaluate a prediction without the outcome. That's 0.3% of rows, so the loss is negligible. |
| P3 | Leakage list in `src/features.py` (`LEAKAGE`), enforced by an assert | Everything from, or built on, the inspection being predicted: Cycle 1 columns, the weighted score, health and overall ratings and their chain averages, icons, fines and penalties, the ">2 years ago" flag (L4: the prediction must use only information available beforehand). |
| P4 | FS1 = facility profile, staffing, turnover, case mix, state (24 columns). FS2 = FS1 + Cycle 2/3 inspection history + 4 engineered features (35 columns) | Tests the stakeholder question "how much does inspection history add?" The engineered features (occupancy, RN share, years certified, log beds) give linear models some nonlinearity (L2). |
| P5 | Excluded QM ratings and Staffing Rating from both sets | The Staffing Rating is computed from the staffing hours already included, so it is redundant. QM ratings are another CMS rating, and leaving them out keeps the story clean. Alex can test adding them. |
| P6 | Ownership collapsed from 13 levels to 3 (for-profit / non-profit / government); dates turned into years certified relative to the fixed processing date 2026-10-01 | Fewer sparse dummy columns, so lower variance (L7). The handout bans raw time features; facility age is like house age (L2). The reference date is a documented constant, not estimated from the data. |

## Section 6b: evaluation procedure

| # | Decision | Alternatives | Rationale |
|---|---|---|---|
| C1 | 5-fold `KFold(shuffle=True, random_state=226)`, created once in `src/pipeline.py` and used by every model | 10-fold; a single validation split | K = 5 to 10 is standard. 5 keeps the nested random forest affordable, and each model still trains on 80% of the data. One fold object means identical splits for every comparison, as the handout requires (L4). |
| C2 | Preprocessing inside the `Pipeline`: median imputation with missing-indicator columns, one-hot encoding (drop first, ignore unseen levels), standardization | Imputing once on all the data | Imputation and scaling are estimated from data, so they must be fit on training folds only (L4, handout 6b). Missing indicators keep the signal that "turnover not reported" may itself be informative. Standardization is required for lasso (L3). |
| C3 | Feature engineering is row-wise only, so it runs before CV | Engineering inside the folds | Ratios, logs and age use only a row's own values plus constants, so no information crosses folds. |
| C4 | Tuning by **nested CV**: GridSearchCV over 3 inner folds inside each outer training fold | Tuning on the same 5 folds that are reported | Tuning on the reported folds gives an optimistic score, the winner's curse (L3, L4). Nested CV keeps the reported scores honest for the tuned models. |
| C5 | Metrics: RMSE primary; MAE secondary | R², Spearman rank correlation (dropped 2026-11-06: not covered in lectures, hard for every member to defend) | RMSE is in deficiencies and penalizes big misses, which are the facilities an agency must catch (L2). MAE is the typical error and is less driven by the skewed tail. Both come from Lecture 2. |
| C6 | Clustering check: refit the FS2 models on chain-grouped folds (`GroupKFold`; each independent facility is its own group) | Ignore clustering | 69% of facilities are in chains, so plain CV may leak chain-level information across folds (L10). |

## Section 6c: baseline

| # | Decision | Rationale |
|---|---|---|
| C7 | `DummyRegressor(strategy="mean")`, which recomputes the training-fold mean in each fold | The constant that minimizes squared error is the mean (L2). It answers "what if the agency just assumes the national average?" |

## Section 6d: algorithms and tuning

| # | Decision | Alternatives | Rationale |
|---|---|---|---|
| C8 | Model 2 = **lasso** | Ridge | FS2 has near-duplicate columns (weekday vs weekend staffing; several history scores). Lasso can zero out redundant ones and gives a shorter list of features to explain (L3, L7). Ridge would also be defensible. |
| C9 | Lasso grid: alpha in 30 log-spaced values from 1e-4 to 1 (sklearn alpha = lambda/2n) | A wider grid | The selected alphas (0.0017 to 0.0033) sit well inside the grid, so the optimum is not at an edge (L3). |
| C10 | Model 3 = **random forest** | Gradient boosting / XGBoost | Few hyperparameters that matter, robust under time pressure, no scaling needed (L6). Boosting was checked as a sensitivity (C14). |
| C11 | RF grid: max_depth {None, 15} x min_samples_leaf {1, 5, 20} x max_features {sqrt, 0.33}, giving 12 settings; 300 trees; seed 226 | A larger grid | 12 settings x 3 inner folds x 5 outer folds = 180 fits per feature set is affordable. Depth and leaf size control the bias-variance tradeoff (L7). Tree count isn't tuned because more trees only lowers variance. |
| C12 | OLS (Model 1) run in the same harness so the 6e table is complete | Wait for Alex | Same folds and preprocessing as every other model. Alex owns its write-up and can replace it. |

## Section 6e: results (dev data, 5-fold CV, seed 226)

| Algorithm | FS | RMSE mean +/- SD | MAE | Tuning (tried -> selected) |
|---|---|---|---|---|
| Baseline (mean) | -- | 8.065 +/- 0.176 | 5.870 | -- |
| OLS | FS1 | 6.649 +/- 0.179 | 4.729 | none |
| OLS | FS2 | 5.912 +/- 0.112 | 4.207 | none |
| Lasso | FS1 | 6.649 +/- 0.179 | 4.727 | 30 alphas -> 0.0013 to 0.0024 |
| **Lasso** | **FS2** | **5.904 +/- 0.104** | **4.199** | 30 alphas -> 0.0017 to 0.0033 |
| Random forest | FS1 | 6.620 +/- 0.149 | 4.754 | 12 settings -> depth None, leaf 1, sqrt (4 of 5 folds) |
| Random forest | FS2 | 6.031 +/- 0.086 | 4.332 | 12 settings -> depth None, leaf 1, sqrt (5 of 5 folds) |

**Reading the table:**

- **Every model beats the baseline by a wide margin.** FS2 models cut RMSE by about 27% (8.07 to 5.90), which explains roughly 46% of the variance out of fold.
- **Adding inspection history (FS1 to FS2) is the biggest gain:** about 0.74 deficiencies for the linear models and 0.59 for RF. That is 4 to 7 times the fold SD, so it's real and matters to the agency. Prior-cycle deficiencies alone have a correlation of 0.62 with the outcome.
- **Algorithm differences within a feature set are small.** Lasso and OLS are tied: 0.008 apart, with the per-fold differences changing sign. The lasso chose very small alphas, so the variance reduction over OLS is slight; n = 11,717 is large relative to about 105 encoded features, so OLS variance is already low (L7).
- **RF is slightly worse on FS2** (+0.13 RMSE, worse in all 5 folds). The strongest signal (prior deficiencies to current deficiencies) is close to linear, so the forest's flexibility adds variance without reducing bias much. On FS1, RF ties the linear models.
- **Practically meaningful?** For the agency, a gap of 0.1 deficiencies is not meaningful; choosing FS2 (history) is.

## Robustness checks

| # | Check | Result | Decision |
|---|---|---|---|
| C13 | Chain-grouped CV vs plain CV (FS2, fixed hyperparameters) | OLS +0.061, lasso +0.027, RF +0.074 RMSE | Plain CV is slightly optimistic because of chain clustering, but the ranking of models doesn't change. Report this in 6b and 7b. |
| C14 | RF beyond the grid edge (max_features 0.1 / 0.5 / 1.0) and untuned gradient boosting | 6.031 / 6.056 / 6.096; boosting 5.940 +/- 0.054 | Widening the grid doesn't help RF. Untuned boosting comes close to lasso but doesn't beat it. Nonlinear methods don't buy accuracy here. |

| C18 | Log-target variants (Emily's Section 2): fit on log(1+Y), back-transform with expm1, score on the count scale (FS2, nested CV) | OLS 6.894 +/- 0.976; lasso 6.962 +/- 1.132; RF 6.254 +/- 0.138, all worse than the count-scale versions | Fitting on the log scale targets the conditional *median*. Back-transforming underpredicts the mean, and expm1 blows up a few extreme predictions (one lasso fold had RMSE 8.93). Because RMSE on counts is the primary metric, the final model stays on the count scale. The lasso-log alpha hit the grid's lower edge (1e-4), which in effect is OLS-log, already shown to be worse. |

## Section 6f: final model

| # | Decision | Rationale |
|---|---|---|
| C15 | **Lasso on FS2**, alpha re-chosen on all dev data with the shared folds (alpha = 0.0024; 84 of 105 coefficients nonzero; non-nested CV RMSE 5.905), refit on all 11,717 dev rows | It has the lowest RMSE on the primary metric. It is tied with OLS, but the shrinkage stabilizes collinear staffing and history columns, and it was the least optimistic model under chain-grouped CV (C13). It is also interpretable for the agency, unlike RF (L6). |
| C16 | Save one sklearn Pipeline (`models/final_pipeline.joblib`, gitignored, regenerated by `scripts/04_final_model.py`) plus `results/final_model.json` | The handout requires saving the fitted preprocessing, feature definitions and tuning choices. There is no classification threshold (continuous outcome). |
| C17 | Part 2 script `scripts/predict_holdout.py` prints only aggregate metrics; Emily runs it once | Keeps the holdout untouched and never displayed (handout Section 4). |

**Interpretation (standardized coefficients, holding the other features fixed; associations, not causes):**

- Prior-cycle deficiencies are the strongest predictor: +5.0 deficiencies per SD.
- Positive associations: larger facilities (+0.9 per SD of log beds), a recent ownership change (+0.8), administrator turnover (+0.5 per SD), RN and nursing turnover (+0.5 each).
- Non-profit (−0.6) and government (−0.5) ownership are associated with fewer deficiencies than for-profit.
- More nurse staffing hours: −0.4 per SD.
- 40 of 52 state dummies are nonzero, with large spreads (e.g. DC +11.4 and AR −4.9 relative to AK). State differences likely reflect inspector strictness as well as care quality, which is a key limitation for 7b.

## Reproduce

```bash
python 01_dedup_and_split.py                      # Emily; needs the raw CMS file
python scripts/02_cv_models.py all                # ~10 min on 4 cores; resumable (cached per fold)
python scripts/03_summarize_and_checks.py --group --edge
python scripts/04_final_model.py
```

Tested with Python 3.10.12, pandas 2.3.3, numpy 2.2.6, scikit-learn 1.7.2, scipy 1.15.3. `GroupKFold(shuffle=...)` needs scikit-learn 1.6 or later.

---

# Part 2: inference spec (Evy, frozen 2026-11-29, tag `spec-freeze`)

Chosen on development data only, before any holdout regression. Code: `src/inference.py`. Results:
`results/inference/dev_coefficients.csv`, `dev_practical_effects.csv`, `dev_fit_summary.json` (`scripts/08_inference_dev.py`).

| # | Decision | Alternatives | Rationale |
|---|---|---|---|
| I1 | OLS on the Part 1 outcome (deficiency count, original scale) | Lasso (the Part 1 winner); log(1+Y) | Standard errors and p-values exist for M-estimators like OLS, but not for lasso or random forests (L9, limitation 3). The handout allows a model that isn't the best predictor. Keeping the original scale makes coefficients read in deficiencies, and the log-target models predicted worse in Part 1. |
| I2 | 9 numeric terms: prior-cycle deficiencies, nurse hours, RN share, nursing turnover, RN turnover, administrator departures, log beds, case mix, occupancy. Plus ownership (3 levels), chain, recent ownership change, urban, and state indicators | All 35 set-2 columns | Set 2 has near-duplicates (r up to 0.98), which make coefficients unstable and uninterpretable (collinearity, L2 appendix; Alex's 5c). Only one history variable is kept (the count, matching the outcome's units). The largest pairwise \|r\| in the spec is 0.66 (nursing vs RN turnover). |
| I3 | State indicators as controls (baseline = most frequent state, OH), not interpreted | Drop state | State absorbs differences in inspector strictness, which would otherwise confound every other coefficient. |
| I4 | Complete cases on the spec columns: n = 9,580 of 11,717 (81.8%) | Median imputation plus indicators (as in Part 1) | Imputed values understate uncertainty. Caveat: kept rows are 75.5% for-profit vs 66.0% of dropped rows; mean outcome is similar (9.15 vs 9.27). |
| I5 | HC3 robust SEs, alpha = 0.05 two-sided | Conventional SEs | L9: "always use robust standard errors." HC3 SEs average 1.20x conventional for the non-state terms. Occupancy is significant with conventional SEs (SE 0.29) but not with HC3 (SE 0.81). |
| I6 | Practical size: 25th->75th percentile change for numeric terms, 0->1 for indicators | 1 SD | Percentiles are robust to the skewed variables (prior deficiencies, turnover) and easy to explain to the agency. Emily's 4(a) uses the same convention. |

## Part 2: 3(c)-(d) choices (Alex, confirmed 2026-12-01)

- **Scripts:** Alex's `scripts/10_bootstrap.py` and `11_multiple_testing.py` replace Evy's fallback versions. Rerun from
  a clean copy, they reproduce Alex's CSVs exactly. Coefficients not identified in a resample (states with 1-2
  facilities, e.g. PR) are recorded as missing for that draw, not discarded or set to zero.
- **Interval reported to the agency:** HC3. The case bootstrap reproduces it (median width ratio 1.00). The block-by-chain
  bootstrap is only about 4% wider (up to 18% for nursing turnover), so chain correlation changes little.
- **Occupancy:** one development facility records 11.7 residents per bed (median 0.86). Dropping it moves the coefficient
  from 1.16 to 0.37. This record explains occupancy's skewed bootstrap distribution and its conventional-vs-HC3 gap. We
  report occupancy's percentile interval and don't interpret it. The frozen spec is unchanged.
- **Multiple testing:** family A (14 substantive terms) is the count of claims. BH for screening, Bonferroni for a single
  high-stakes claim. All 8 findings survive both.
