# CENG 463 Take-Home Midterm

Classification dataset (Q1, Q2, Q4, Q5): **Hotel Booking Demand** (Antonio, de Almeida & Nunes, 2019),
via the TidyTuesday mirror. Target: `is_canceled`.

Regression dataset (Q3): **Superconductivity** (Hamidieh, 2018; UCI id 464). Target: `critical_temp` (K).

## Reproduce

Everything at once (about 1 hour; `--clean` also discards cached grid searches):

```bash
./run_all.sh --clean
```

Step by step:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m src.q1_data_leakage      # ~40 s on an Apple M5
.venv/bin/python -m src.q2_classification    # several minutes; k-NN dominates
.venv/bin/python -m src.q3_regression        # several minutes; random forest dominates
.venv/bin/python -m src.q4_trees_ensembles   # several minutes; boosting grids dominate
.venv/bin/python -m src.q5_model_selection   # several minutes; writes results/q5_frozen.json
# once, at the very end, after all Q3 choices are frozen:
# .venv/bin/python -m src.q3_regression --final-test
# .venv/bin/python -m src.q5_model_selection --final-test   (refuses to run twice)
cd report && latexmk -pdf main.tex
```

The raw file is `data/raw/hotels.csv`. Its SHA-256 is checked on every load (see `src/config.py`).
To download it again (the Superconductivity files are `data/raw/superconductivity/train.csv` and
`unique_m.csv`, checksums in `SHA256SUMS`):

```bash
curl -L -o data/raw/hotels.csv https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv
curl -L -o sc.zip "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip" && unzip sc.zip -d data/raw/superconductivity
```

## Layout

| Path | Contents |
|---|---|
| `src/config.py` | seed, split fractions, feature lists, excluded columns and reasons |
| `src/data.py` | loading, label-agnostic cleaning, the fixed stratified split |
| `src/preprocess.py` | leakage-safe `ColumnTransformer` builders (one-hot + scaling; ordinal for trees) |
| `src/q1_data_leakage.py` | Question 1: audit, split comparison, preprocessing, leakage demo, failure modes |
| `src/models.py` | model factories and search spaces shared by Q2, Q4 and Q5 |
| `src/q2_classification.py` | Question 2: tuning, validation metrics, imbalance interventions, error analysis |
| `src/q3_regression.py` | Question 3: audit, grouped split, OLS/Ridge/Lasso/tree/forest, complexity curves, residuals |
| `src/q4_trees_ensembles.py` | Question 4: tree, forest, AdaBoost, gradient boosting, importance |
| `results/q4_best_configs.json` | tuned tree-model configurations (plus the Q2 reference) |
| `src/q5_model_selection.py` | Question 5: fresh-fold CV, robustness, bootstrap, multi-criteria selection, final test |
| `results/q5_frozen.json` | frozen candidates, weights, scores and selected model (written before any test use) |
| `results/splits/q3_split_seed42.csv` | Q3 partition per row (grouped by identical feature vector) |
| `results/q2_best_configs.json` | tuned configuration per model (rebuilt with `models.make_from_record`) |
| `results/predictions/` | validation probabilities and predictions per model |
| `results/cache/` | cached grid-search results (safe to delete; not part of the submission) |
| `results/splits/split_seed42.csv` | partition label for every cleaned row (keyed by raw row position) |
| `results/tables/` | every table as `.csv` (full precision) and `.tex` (included by the report) |
| `results/figures/` | every figure as `.pdf` and `.png` |
| `results/q1_summary.json` | key numbers from Question 1 |
| `results/environment.txt` | hardware and package versions |
| `report/main.tex` | report; red `TODO (student)` markers show text still to be written |

## Protocol in brief

- Cleaning before the split uses fixed row-level rules only (drop exact duplicates, zero-guest
  bookings and impossible `adr`; recode `Undefined` levels). Nothing is learned from the data.
- Stratified 60/20/20 split with seed 42: 52,336 train, 17,446 validation and 17,446 test rows.
- Imputation, scaling and encoding live inside `Pipeline`s, so they are fitted on training folds only.
- Hyperparameters are chosen by 5-fold stratified CV on the training partition, using Macro-F1.
- Validation data is used for error analysis, importance, robustness and the bootstrap.
- The test partition is evaluated once, in Q5e.
- Columns excluded as leakage: `reservation_status`, `reservation_status_date`, `assigned_room_type`,
  `required_car_parking_spaces`. The evidence is in `results/tables/q1_problematic_predictors.csv`.

## Notes on the leakage demonstration (Q1d)

- **Pair A:** adds `reservation_status`, which is derived from the target.
- **Pair B:** fits scaling and feature selection on all training rows.
- **Pair C:** target-mean encodes `country`/`agent`/`company` on all training rows. It uses a decision
  tree with `min_samples_leaf=20`, because logistic regression barely exploits the leaked encoding of
  rare levels (+0.003 CV Macro-F1 in a trial run).
- **Pair D:** keeps the duplicate rows and compares ordinary folds with folds grouped by duplicate
  group. Each evaluation fold is scored on one row per duplicate group, so the CV estimate targets the
  same population as the deduplicated validation set.

## Submission archive

```bash
./make_submission.sh <StudentID>            # dist/CENG463_Midterm_<StudentID>.zip, raw data included
./make_submission.sh <StudentID> --no-data  # without data/raw
```

The script warns if the report still contains `TODO (student)` markers or if a final test has not been run.
`results/key_numbers.md` (generated by `src/key_numbers.py`) lists the saved numbers per report section.
