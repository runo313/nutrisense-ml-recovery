"""Read the Parquet exports written by the NutriSense Apple Health parser."""
import pandas as pd
from typing import Tuple
from pandas import DataFrame
from typing import NamedTuple
from pathlib import Path

EXPECTED_COLUMNS = {
    "point_metrics": [
        "user_id", "metric_type", "value", "recorded_at", "duration_seconds", "source_device",
    ],
    "sleep_sessions": [
        "user_id", "stage", "start_time", "end_time", "source_device",
    ],
    "workouts": [
        "workout_index", "user_id", "activity_type", "start_time", "end_time",
        "source_device", "duration", "duration_unit",
    ],
    "workout_statistics": [
        "workout_index", "metric_type", "start_time", "end_time", "sum_value",
        "average_value", "minimum_value", "maximum_value", "unit",
    ],
}

REQUIRED_SECTIONS = {"point_metrics"}

class Exports(NamedTuple):
    point_metrics: DataFrame
    sleep_sessions: DataFrame
    workouts: DataFrame
    workout_statistics: DataFrame

def _load_section(folder: Path, section: str) -> DataFrame:
    path = folder / f"{section}.parquet"
    columns = EXPECTED_COLUMNS[section]

    if not path.exists() :
        if section in REQUIRED_SECTIONS:
            raise FileNotFoundError(f"Required export file missing: {path}")
        return pd.DataFrame(columns)
    
    df = pd.read_parquet(path)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing expected columns: {missing}")
    return df

def load_exports(data_root: Path, user_id: str) -> Tuple[DataFrame, DataFrame, DataFrame, DataFrame]:
    """ Load one user's export """
    folder = Path(data_root) / user_id
    if not folder.is_dir:
        raise FileNotFoundError(f"No export folder for user '{user_id}': {folder}")
    return Exports(**{section: _load_section(folder, section) for section in EXPECTED_COLUMNS})
