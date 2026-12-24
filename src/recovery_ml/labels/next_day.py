from pandas import DataFrame

from recovery_ml.config import get_threshold, load_recovery_config
from recovery_ml.features.baseline import add_baselines


def add_label(daily: DataFrame, bound: float) -> DataFrame:
    """Flag bad days strictly below bound and shift by one day to create the next-day target.

    Adds: is_bad_day, label_next_day_bad, labelable.
    """
    out = daily.copy()
    dev = out["hrv_deviation"]

    out["is_bad_day"] = (dev < bound).astype("boolean").mask(dev.isna())
    out["label_next_day_bad"] = out["is_bad_day"].shift(-1)
    out["labelable"] = out["usable"] & out["label_next_day_bad"].notna()
    return out


def build_labeled(daily: DataFrame) -> DataFrame:
    """Add baselines, deviations, and the next-day bad-recovery label defined in config/recovery.json."""
    label_cfg = load_recovery_config()["label"]
    threshold = get_threshold(label_cfg["threshold_id"])
    bound = threshold[label_cfg["bound_field"]]

    with_baselines = add_baselines(daily, threshold["baseline_window_days"], threshold["min_data_days"])
    return add_label(with_baselines, bound)
