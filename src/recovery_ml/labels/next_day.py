# Gemini
import numpy as np
import pandas as pd
from pandas import DataFrame

from recovery_ml.config import get_threshold, load_recovery_config


def _configured_bound() -> float:
    label_cfg = load_recovery_config()["label"]
    threshold = get_threshold(label_cfg["threshold_id"])
    return threshold[label_cfg["bound_field"]]


def build_training_table(labeled: DataFrame, features: list, bound: float | None = None) -> DataFrame:
    """Build causal rolling features through day D and align them with the day D+1 target.

    Adds:
        HRV history & cutoff distance: hrv_deviation_lag1, hrv_ewm_to_tomorrow_cutoff,
            hrv_7d_to_tomorrow_cutoff_z, bad_days_last_7d
        Autonomic dynamics: resting_hr_deviation_7d, autonomic_divergence
        Activity & calendar: active_energy_deviation_3d, day_of_week
        Target: target (0/1)
    """
    cutoff_bound = _configured_bound() if bound is None else bound
    df = labeled.sort_values("local_date").copy()

    is_bad = df["is_bad_day"].astype("float64")
    df["is_bad_day"] = is_bad

    # HRV lag and recent bad-day count (computed on the full calendar before filtering)
    df["hrv_deviation_lag1"] = df["hrv_deviation"].shift(1)
    df["bad_days_last_7d"] = is_bad.rolling(window=7, min_periods=1).sum()

    # Distance from recent HRV to tomorrow's exact threshold cutoff
    tmrw_cutoff = (1.0 + cutoff_bound) * df["tomorrow_hrv_baseline"]
    hrv_mean_7d = df["hrv_mean"].rolling(window=7, min_periods=1).mean()
    hrv_ewm_5d = df["hrv_mean"].ewm(span=5, min_periods=1, ignore_na=False).mean()
    df["hrv_7d_to_tomorrow_cutoff_z"] = (hrv_mean_7d - tmrw_cutoff) / df["tomorrow_hrv_std"].replace(0, np.nan)
    df["hrv_ewm_to_tomorrow_cutoff"] = (hrv_ewm_5d - tmrw_cutoff) / df["tomorrow_hrv_baseline"].replace(0, np.nan)

    # Resting HR trend, HRV-RHR coupling, activity trend, and calendar
    df["resting_hr_deviation_7d"] = df["resting_hr_deviation"].rolling(window=7, min_periods=1).mean()
    df["autonomic_divergence"] = df["rhr_zscore"] - df["hrv_zscore"]
    df["active_energy_deviation_3d"] = df["active_energy_deviation"].rolling(window=3, min_periods=1).mean()
    df["day_of_week"] = pd.to_datetime(df["local_date"]).dt.dayofweek.astype(int)

    df["target"] = df["label_next_day_bad"].astype("float64")

    df_filtered = df[df["target"].notna() & df["hrv_deviation"].notna()].copy()
    df_filtered["target"] = df_filtered["target"].astype(int)
    df_filtered["is_bad_day"] = df_filtered["is_bad_day"].astype(int)

    return df_filtered[["local_date"] + features + ["target"]].reset_index(drop=True)
