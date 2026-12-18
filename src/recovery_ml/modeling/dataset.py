import pandas as pd
from pandas import DataFrame

def build_training_table(labeled: DataFrame, features: list) -> DataFrame:
    df = labeled.sort_values("local_date").copy()

    # Binary indicator features
    df["on_watch"] = (df["steps_source"] == "watch").astype(int)
    df["sleep_missing"] = df["sleep_total_min"].isna().astype(int)
    df["is_bad_day"] = df["is_bad_day"].map({True: 1, False: 0})

    # HRV historical features (computed on the full calendar, before filtering)
    df["hrv_deviation_lag1"] = df["hrv_deviation"].shift(1)
    df["hrv_deviation_3d"] = df["hrv_deviation"].rolling(window=3, min_periods=1).mean()
    df["hrv_deviation_7d"] = df["hrv_deviation"].rolling(window=7, min_periods=1).mean()

    # Sleep and activity rolling features
    df["sleep_total_3d"] = df["sleep_total_min"].rolling(window=3, min_periods=1).mean()
    df["active_energy_3d"] = df["active_energy"].rolling(window=3, min_periods=1).mean()

    # Binary prediction target
    df["target"] = df["label_next_day_bad"].map({True: 1, False: 0})

    # Keep only rows with a known target and an HRV deviation
    df_filtered = df[df["target"].notna() & df["hrv_deviation"].notna()].copy()
    df_filtered["target"] = df_filtered["target"].astype(int)
    df_filtered["is_bad_day"] = df_filtered["is_bad_day"].astype(int)

    # Columns in config order
    return df_filtered[["local_date"] + features + ["target"]].reset_index(drop=True)