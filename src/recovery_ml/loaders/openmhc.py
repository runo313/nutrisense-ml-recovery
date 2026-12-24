"""Turn the OpenMHC release into the same per-user daily table build_daily produces for an Apple Health export."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from pandas import DataFrame

from recovery_ml.labels.next_day import build_labeled
from recovery_ml.modeling.dataset import build_training_table

HRV_LABEL = "Watch_HeartRateVariabilitySDNN"
RESTING_HR_LABEL = "Watch_RestingHeartRate"

CHANNELS = {
    "watch_steps": "hk_watch:HKQuantityTypeIdentifierStepCount",
    "phone_steps": "hk_iphone:HKQuantityTypeIdentifierStepCount",
    "active_energy": "hk_watch:HKQuantityTypeIdentifierActiveEnergyBurned",
    "asleep": "sleep:asleep",
}


def load_hk_daily(data_dir: Path) -> dict[str, DataFrame]:
    """Daily HRV and resting HR per user, indexed by 'YYYY-MM-DD'."""
    hk = pd.read_parquet(data_dir / "labels" / "healthkit_daily.parquet")
    daily = (
        hk[hk["label"].isin([HRV_LABEL, RESTING_HR_LABEL])]
        .pivot_table(index=["user_id", "date"], columns="label", values="value", aggfunc="mean")
        .rename(columns={HRV_LABEL: "hrv_mean", RESTING_HR_LABEL: "resting_hr"})
        .reset_index()
    )
    daily.columns.name = None
    daily["date"] = daily["date"].astype(str).str[:10]
    return {uid: g.set_index("date")[["hrv_mean", "resting_hr"]] for uid, g in daily.groupby("user_id")}


def load_devices(data_dir: Path) -> dict:
    return json.loads((data_dir / "labels" / "user_device_info.json").read_text())


def watch_days(devices: dict, user_id: str) -> set:
    days = set()
    for start, end, _model in devices.get(user_id, {}).get("watch", []):
        days.update(pd.date_range(start, end).strftime("%Y-%m-%d"))
    return days


def hourly_to_daily(row: dict,sleep_scale: float, night_start_hour: int,
                    sleep_valid_min: list | tuple | None = None,) -> DataFrame:
    """Daily steps (Watch first, iPhone fallback), active energy, and sleep attached to the morning it ends."""
    names = row["channel_names"]
    values = np.array(row["values"], dtype=float)
    hourly = DataFrame({key: values[:, names.index(channel)] for key, channel in CHANNELS.items()})

    ts = pd.to_datetime(pd.Series(row["timestamps"]))
    hourly["local_date"] = ts.dt.strftime("%Y-%m-%d")
    # hours from night_start_hour onward belong to the next morning's night
    next_day = (ts.dt.hour >= night_start_hour).astype(int)
    hourly["night"] = (ts + pd.to_timedelta(next_day, unit="D")).dt.strftime("%Y-%m-%d")

    # a whole day (or night) of zeros means no data, not zero activity
    day = (
        hourly.groupby("local_date")[["watch_steps", "phone_steps", "active_energy"]]
        .sum(min_count=1)
        .replace(0, np.nan)
    )
    sleep = hourly.groupby("night")["asleep"].sum(min_count=1).replace(0, np.nan) * sleep_scale
    if sleep_valid_min is not None:
        sleep = sleep.where(sleep.between(sleep_valid_min[0], sleep_valid_min[1], inclusive="both"))

    day = day.reindex(day.index.union(sleep.index))
    daily = DataFrame(index=day.index)
    daily["steps"] = day["watch_steps"].fillna(day["phone_steps"])
    daily["steps_source"] = pd.Series(
        np.where(day["watch_steps"].notna(), "watch", "phone"), index=day.index
    ).where(daily["steps"].notna())
    daily["active_energy"] = day["active_energy"]
    daily["sleep_total_min"] = sleep
    daily.index.name = "local_date"
    return daily


def user_daily_table( row: dict, hk_by_user: dict[str, DataFrame], devices: dict, sleep_scale: float, 
                     night_start_hour: int,sleep_valid_min: list | tuple | None = None,) -> DataFrame | None:
    """One user's daily table on a full calendar, limited to watch days. None if there's no HRV."""
    user_id = row["user_id"]
    if user_id not in hk_by_user:
        return None

    daily = hourly_to_daily(
        row, sleep_scale, night_start_hour, sleep_valid_min=sleep_valid_min
    ).join(hk_by_user[user_id], how="outer")
    daily = daily[daily.index.isin(watch_days(devices, user_id))]
    if daily.empty or daily["hrv_mean"].notna().sum() == 0:
        return None

    all_dates = pd.date_range(daily.index.min(), daily.index.max()).strftime("%Y-%m-%d")
    daily = daily.reindex(all_dates)
    daily.index.name = "local_date"

    # sleep is optional
    daily["usable"] = (
        daily["hrv_mean"].notna()
        & daily["resting_hr"].notna()
        & (daily["steps"].notna() | daily["active_energy"].notna())
    )
    return daily.reset_index()


def build_openmhc_training_table(data_dir: str | Path, features: list, openmhc_cfg: dict) -> DataFrame:
    """Training rows for every user with at least min_labelable_days, stacked with a user_id column."""
    data_dir = Path(data_dir)
    hk_by_user = load_hk_daily(data_dir)
    devices = load_devices(data_dir)
    traj = load_from_disk(str(data_dir / "hourly_trajectory"))
    sleep_valid_min = openmhc_cfg.get("sleep_valid_min")

    tables = []
    for i in range(len(traj)):
        row = traj[i]
        daily = user_daily_table(
            row,
            hk_by_user,
            devices,
            openmhc_cfg["sleep_scale"],
            openmhc_cfg["night_start_hour"],
            sleep_valid_min=sleep_valid_min,
        )
        if daily is None:
            continue

        table = build_training_table(build_labeled(daily), features)
        if len(table) < openmhc_cfg["min_labelable_days"]:
            continue

        table.insert(0, "user_id", row["user_id"])
        tables.append(table)

    return pd.concat(tables, ignore_index=True)
