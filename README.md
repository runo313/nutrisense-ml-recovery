# nutrisense-ml-recovery

Next-Day Recovery Prediction for [NutriSense](https://github.com/runo313/nutrisense).
Estimates the risk that the next day will be a poor recovery day, defined as HRV more than
25% below the person's own 30-day baseline, from their recent HRV, resting heart rate,
activity, and sleep.

## Results

Given one bad day and one normal day from the same person, the model ranks the bad day as
riskier **62%** of the time (guessing: 50%; ranking by today's HRV alone: 56%). Among the
10% of days it rates riskiest, **38%** turn out to be bad recovery days, compared with 16%
of all days.

*Measured once on 260 users the model had never seen.*

The signal is real but modest. It supports "elevated risk tomorrow", not "tomorrow will be
a bad day". This is a wellness signal, not medical advice.

## Approach

- **Data:** OpenMHC (MyHeart Counts), daily Apple Watch HRV (SDNN) and resting heart rate,
  plus hourly activity and sleep. 853 users and 809,402 user-days after filtering.
- **Split:** OpenMHC's official split by user, with 593 users for training and 260 held out
  for the final test.
- **Model:** scikit-learn `HistGradientBoostingClassifier` on 16 features, mostly relative
  to the person's own baseline. It was chosen over logistic regression with 5-fold
  cross-validation grouped by user.
- **No look-ahead:** `tests/test_no_leakage.py` changes all data after a given day and
  checks that no feature up to that day moves.

## Limitations

- Most flagged days still turn out fine: 62% of the riskiest 10%.
- Sleep is missing on more than half of the training days and has only hourly resolution.
- Trained on Apple Watch data only, so other wearables are untested.

## How it relates to NutriSense

- **Input:** records exported by the NutriSense Apple Health parser
  (`clients/apple-health-parser`, run with `-e`). One Parquet file per section:
  `point_metrics`, `sleep_sessions`, `workouts`, `workout_statistics`.
- **Thresholds:** `config/thresholds.json` is copied unchanged from the NutriSense
  thresholds module. The label uses its hard bound for HRV (-25%), so the model and the
  rules engine agree on what a bad day is. `config/recovery.json` holds the ML-specific
  choices.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# strip notebook outputs on every commit (run once per clone)
nbstripout --install --attributes .gitattributes
```

To rebuild the training table or rerun the notebooks, point `OPEN_MHC_DIR` at your local
copy of the OpenMHC release. The data is not included in this repo.

Run the tests:

```bash
pytest
```

## Layout

```
config/       thresholds.json (copied from NutriSense), recovery.json (ML choices)
src/recovery_ml/
  config.py   config and DATA_DIR loading
  loaders/    canonical Parquet exports and the OpenMHC release
  features/   daily feature builder and baselines
  labels/     next-day bad-recovery label
  modeling/   training table, user split, and evaluation
scripts/      entry points
notebooks/    exploration, model selection, and final evaluation
reports/      aggregate results only
tests/        tests
```