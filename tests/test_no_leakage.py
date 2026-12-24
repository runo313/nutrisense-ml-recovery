# Opus 5.6
import numpy as np
import pandas as pd
import pytest

from recovery_ml.config import load_recovery_config
from recovery_ml.labels.next_day import build_labeled
from recovery_ml.modeling.dataset import build_training_table

N_DAYS = 200
VALUE_COLUMNS = ["hrv_mean", "resting_hr", "steps", "active_energy", "sleep_total_min"]


def make_daily() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "local_date": pd.date_range("2025-01-01", periods=N_DAYS).strftime("%Y-%m-%d"),
        "hrv_mean": rng.normal(50, 12, N_DAYS).clip(10),
        "resting_hr": rng.normal(60, 3, N_DAYS),
        "steps": rng.normal(8000, 2000, N_DAYS).clip(100),
        "steps_source": "watch",
        "active_energy": rng.normal(500, 100, N_DAYS).clip(50),
        "sleep_total_min": rng.normal(440, 50, N_DAYS).clip(180, 900),
        "usable": True,
    })


def features_up_to(daily: pd.DataFrame, day: str, features: list) -> pd.DataFrame:
    table = build_training_table(build_labeled(daily), features)
    return table.loc[table["local_date"] <= day, features].reset_index(drop=True)


@pytest.mark.parametrize("cut", [120, 150, 180])
def test_features_ignore_everything_after_day_d(cut):
    features = load_recovery_config()["features"]
    original = make_daily()
    changed = original.copy()
    changed.loc[cut + 1:, VALUE_COLUMNS] *= 3  # rewrite every day after D

    day_d = original.loc[cut, "local_date"]
    before = features_up_to(original, day_d, features)
    after = features_up_to(changed, day_d, features)
    assert len(before) > 0
    pd.testing.assert_frame_equal(before, after)