# MS&E 226 Project: Nursing home ratings (CMS Provider Information, Oct 2026)

Team: Emily (Person A), Alex (Person B), Evy (Person C).

## Layout

```
01_dedup_and_split.py   Step 1: duplicate checks + seeded 80/20 split (Person A)
src/                    shared code: config.py (outcome, seed), features.py (feature sets,
                        leakage list), pipeline.py (CV folds, in-fold preprocessing, evaluate())
scripts/                02 CV for all models, 03 results table + checks, 04 final model,
                        05 subgroup errors, 06 EDA for Section 5 (Alex), predict_holdout.py (Part 2 only)
figures/                Figure 1 for the report (written by 06_eda.py)
results/                aggregate CV results (no data rows)
DECISIONS.md            every modeling decision with its rationale
notebooks/              EDA and modeling notebooks, one per person/topic
reviews/                code and write-up review notes
data/                   local only, never committed (see data/README.md)
```

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# dev.csv is already in data/. To rebuild the split, put NH_ProviderInfo_Oct2026.csv in data/ and run:
python 01_dedup_and_split.py
python scripts/02_cv_models.py all
python scripts/03_summarize_and_checks.py --group --edge
python scripts/04_final_model.py
python scripts/05_subgroup_errors.py
python scripts/06_eda.py
```

### Part 2 run order

```bash
python scripts/07_holdout_prediction.py      # Section 2 (Emily; needs data/holdout.csv, runs once)
python scripts/08_inference_dev.py           # Section 3(a), frozen spec in src/inference.py (tag spec-freeze)
python scripts/09_inference_holdout.py       # Section 3(b) (Emily; needs data/holdout.csv)
python scripts/10_bootstrap.py               # Section 3(c) (Alex)
python scripts/11_multiple_testing.py        # Section 3(d) (Alex)
python scripts/12_figures_part2.py           # Figure 1 data (drawn in LaTeX); 12b_figure_pdf_alex.py makes a PDF version
python scripts/13_ownership_change_profile.py  # Section 4(c) ownership-change facts (Emily). Every Section 4 number must come from this script
```

**Before submitting, check the code:** every script above exists in `scripts/` and runs from a clean clone. Every number
in the report traces to a CSV one of them writes. **Script 13 in particular**: Section 4(c)'s figures (44 facilities
changed owners; 20 inspected before the 12-month window; prior deficiencies 15.2 vs 12.6; occupancy 72% vs 81%;
nurse hours 3.65 vs 3.91; 98% vs 74% for-profit) must come from `scripts/13_ownership_change_profile.py` (writes
`results/inference/ownership_change_profile.csv`), not from a notebook or chat.

Expected output: 14,686 raw rows, 11,748 dev, 2,938 holdout, seed 226, and a holdout ID fingerprint matching the one in the script.

## Ground rules

1. **Only `data/dev.csv` and `data/split_ccns.csv` are in git.** `.gitignore` blocks every other CSV in `data/`, and the raw file and holdout by name. Check `git status` before every commit.
2. **The holdout is untouched until Part 2.** Only Person A keeps `holdout.csv`. Nobody loads it, and nobody gives it, its folder, or the raw file plus `split_ccns.csv` to an AI tool.
3. **One fold object for every model.** Import the CV folds from `src/`. Don't create your own `KFold`.
4. **Fit preprocessing inside the folds.** Imputation, scaling and feature selection go inside an sklearn `Pipeline`.
5. **Branch, then pull request.** Work on `name/topic` branches and open a PR into `main`. Evy reviews before merging.
6. **Fixed seeds everywhere:** `random_state=226`.
