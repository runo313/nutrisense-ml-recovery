from pandas import DataFrame

from recovery_ml.config import get_threshold
from recovery_ml.features.baseline import add_baselines
# Opus 5.5

def add_label(daily: DataFrame, soft_bound: float) -> DataFrame:
    out = daily.copy()
    dev = out['hrv_deviation']

    # True below the bound, False at or above it, empty when there is no deviation
    out['is_bad_day'] = (dev < soft_bound).astype('boolean').mask(dev.isna())

    # day D's row carries day D+1's flag
    out['label_next_day_bad'] = out['is_bad_day'].shift(-1)
    out['labelable'] = out['usable'] & out['label_next_day_bad'].notna()
    return out


def build_labeled(daily: DataFrame) -> DataFrame:
    """Baselines, deviations and the next-day label, using the HRV row in config/thresholds.json."""
    hrv = get_threshold('hrv_sdnn_baseline_deviation')
    with_baselines = add_baselines(daily, hrv['baseline_window_days'], hrv['min_data_days'])
    return add_label(with_baselines, hrv['soft_bound'])