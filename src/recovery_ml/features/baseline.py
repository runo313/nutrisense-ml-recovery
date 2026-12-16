from pandas import DataFrame, Series
# Opus 5.5
def rolling_baseline(values: Series, window_days: int, min_days: int) -> tuple[Series, Series]:
    """Average of the prior window_days rows (day T excluded), only where at least min_days had data.

    The daily table has one row per calendar day, so window_days rows = window_days calendar days.
    """
    prior = values.shift(1).rolling(window_days, min_periods=0)
    days = prior.count().astype(int)
    baseline = prior.mean().where(days >= min_days)
    return baseline, days


def deviation(values: Series, baseline: Series) -> Series:
    return (values - baseline) / baseline


def add_baselines(daily: DataFrame, window_days: int, min_days: int) -> DataFrame:
    out = daily.copy()

    out['hrv_baseline'], out['hrv_baseline_days'] = rolling_baseline(out['hrv_mean'], window_days, min_days)
    out['hrv_deviation'] = deviation(out['hrv_mean'], out['hrv_baseline'])

    # same method, used as model features (not part of the label)
    for column in ['resting_hr', 'active_energy']:
        baseline, _ = rolling_baseline(out[column], window_days, min_days)
        out[f'{column}_deviation'] = deviation(out[column], baseline)

    return out