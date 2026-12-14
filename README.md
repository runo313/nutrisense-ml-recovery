# nutrisense-ml-recovery

Next-Day Recovery Prediction for [NutriSense](https://github.com/runo313/nutrisense).
Predicts whether the next day will be a poor recovery day, defined as HRV more than
15% below the person's own baseline, from the previous days' sleep, activity,
resting heart rate, and HRV.

## How it relates to NutriSense

- **Input:** records exported by the NutriSense Apple Health parser
  (`clients/apple-health-parser`, run with `-e`). One Parquet file per section:
  `point_metrics`, `sleep_sessions`, `workouts`, `workout_statistics`.
- **Thresholds:** `config/thresholds.json` is copied unchanged from the NutriSense
  thresholds module, so the model and the rules engine agree on what a bad day is.
  `config/recovery.json` holds the ML-specific choices.


## Setup

```bash
# from the repo root, with conda's base env deactivated
conda deactivate
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# strip notebook outputs on every commit (run once per clone)
nbstripout --install --attributes .gitattributes

# point DATA_DIR at your parser export folder
cp .env.example .env
```

Run the tests:

```bash
pytest
```

## Layout

```
config/   thresholds.json (copied from NutriSense), recovery.json (ML choices)
src/recovery_ml/
  config.py  config and DATA_DIR loading
  loaders/ read the canonical Parquet exports
  features/ daily feature builder and baselines
  labels/   next-day bad-recovery label
  audit/    audit report
scripts/    entry points
notebooks/  exploration
reports/    aggregate results only
tests/      tests
```
