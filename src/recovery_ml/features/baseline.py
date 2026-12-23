import numpy as np
from pandas import DataFrame, Series


def rolling_baseline(values: Series, window_days: int, min_days: int) -> tuple[Series, Series]:
    """Return the trailing mean and valid-day count over the prior window_days (day T excluded)."""
    prior = values.shift(1).rolling(window_days, min_periods=0)
    days = prior.count().astype(int)
    baseline = prior.mean().where(days >= min_days)
    return baseline, days


def rolling_stats(values: Series, window_days: int, min_days: int, include_current: bool = False) -> tuple[Series, Series, Series]:
    """Return trailing mean, sample std, and valid-day count over window_days.

    Uses [T-window_days, ..., T-1] by default, or [T-window_days+1, ..., T] when include_current=True.
    """
    source = values if include_current else values.shift(1)
    window = source.rolling(window_days, min_periods=0)
    days = window.count().astype(int)
    valid = days >= min_days
    return window.mean().where(valid), window.std(ddof=1).where(valid), days


def deviation(values: Series, baseline: Series) -> Series:
    """Relative deviation from baseline: (values - baseline) / baseline."""
    return (values - baseline) / baseline.replace(0, np.nan)


def zscore(values: Series, baseline: Series, std: Series) -> Series:
    """Standardized deviation from baseline: (values - baseline) / std."""
    return (values - baseline) / std.replace(0, np.nan)


def add_baselines(daily: DataFrame, window_days: int, min_days: int) -> DataFrame:
    """Add causal trailing baselines, deviations, volatility, and z-scores to a daily table.

    Adds:
        HRV (day T baseline): hrv_baseline, hrv_baseline_days, hrv_deviation, hrv_zscore
        HRV (day T+1 baseline & 90d stability): tomorrow_hrv_baseline, tomorrow_hrv_std,
            tomorrow_hrv_cv_30d, hrv_cv_90d, hrv_30d_to_90d_ratio
        Other signals: resting_hr_deviation, rhr_zscore, active_energy_deviation, sleep_deviation
    """
    out = daily.copy()

    hrv_mean, hrv_std, hrv_days = rolling_stats(out["hrv_mean"], window_days, min_days)
    out["hrv_baseline"] = hrv_mean
    out["hrv_baseline_days"] = hrv_days
    out["hrv_deviation"] = deviation(out["hrv_mean"], hrv_mean)
    out["hrv_zscore"] = zscore(out["hrv_mean"], hrv_mean, hrv_std)

    tmrw_mean, tmrw_std, _ = rolling_stats(out["hrv_mean"], window_days, min_days, include_current=True)
    out["tomorrow_hrv_baseline"] = tmrw_mean
    out["tomorrow_hrv_std"] = tmrw_std
    out["tomorrow_hrv_cv_30d"] = tmrw_std / tmrw_mean.replace(0, np.nan)

    hrv_mean_90, hrv_std_90, _ = rolling_stats(out["hrv_mean"], window_days * 3, min_days, include_current=True)
    out["hrv_cv_90d"] = hrv_std_90 / hrv_mean_90.replace(0, np.nan)
    out["hrv_30d_to_90d_ratio"] = tmrw_mean / hrv_mean_90.replace(0, np.nan)

    rhr_mean, rhr_std, _ = rolling_stats(out["resting_hr"], window_days, min_days)
    out["resting_hr_deviation"] = deviation(out["resting_hr"], rhr_mean)
    out["rhr_zscore"] = zscore(out["resting_hr"], rhr_mean, rhr_std)

    ae_base, _ = rolling_baseline(out["active_energy"], window_days, min_days)
    out["active_energy_deviation"] = deviation(out["active_energy"], ae_base)

    if "sleep_total_min" in out.columns:
        sleep_base, _ = rolling_baseline(out["sleep_total_min"], window_days, min(min_days, 7))
        out["sleep_deviation"] = deviation(out["sleep_total_min"], sleep_base)

    return out
