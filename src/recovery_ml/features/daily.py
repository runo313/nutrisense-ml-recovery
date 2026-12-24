import pandas as pd
from pandas import DataFrame, Series

from recovery_ml.config import load_recovery_config

STAGES = ['core', 'deep', 'rem', 'unspecified']

COLUMNS = [
    'local_date', 'hrv_mean', 'hrv_readings', 'hrv_sleep_mean', 'resting_hr',
    'steps', 'steps_source', 'active_energy', 'active_energy_source',
    'sleep_total_min', 'sleep_core_min', 'sleep_deep_min', 'sleep_rem_min',
    'sleep_unspecified_min', 'usable',
]

def source_class(device) -> str:
    device = str(device)
    if 'Watch' in device:
        return 'watch'
    if 'iPhone' in device:
        return 'phone'
    return 'other'

def watch_first(pm: DataFrame, metric_type: str, name: str) -> DataFrame:
    """Daily total per source, then the Watch total if there is one, otherwise the iPhone total."""
    rows = pm[(pm['metric_type'] == metric_type) & pm['source_class'].isin(['watch', 'phone'])]
    totals = rows.groupby(['local_date', 'source_class'])['value'].sum().unstack()
    totals = totals.reindex(columns=['watch', 'phone'])

    result = DataFrame(index=totals.index)
    result[name] = totals['watch'].fillna(totals['phone'])
    result[f'{name}_source'] = totals['watch'].notna().map({True: 'watch', False: 'phone'})
    return result


def point_metrics_per_day(point_metrics: DataFrame) -> DataFrame:
    pm = point_metrics.copy()
    pm['local_date'] = pm['recorded_at'].str[:10]
    pm['source_class'] = pm['source_device'].apply(source_class)

    hrv = pm[pm['metric_type'] == 'hrv'].groupby('local_date').agg(
        hrv_mean=('value', 'mean'),
        hrv_readings=('value', 'count'),
    )
    resting_hr = pm[pm['metric_type'] == 'resting_heart_rate'].groupby('local_date').agg(
        resting_hr=('value', 'mean'),
    )
    steps = watch_first(pm, 'step_count', 'steps')
    energy = watch_first(pm, 'active_energy_burned', 'active_energy')

    return pd.concat([hrv, resting_hr, steps, energy], axis=1)

def night_of(end_time: Series, night_start_hour: int) -> Series:
    """Date of the morning a sleep segment belongs to. Local time, night_start_hour onward counts toward the next day."""
    local = pd.to_datetime(end_time.str[:19])  # drop the offset, keep local clock time
    return (local + pd.Timedelta(hours=24 - night_start_hour)).dt.strftime('%Y-%m-%d')


def sleep_per_night(sleep_sessions: DataFrame, night_start_hour: int, valid_min: list) -> DataFrame:
    """Minutes per stage and in total for each night. Nights outside valid_min are dropped, so they end up missing."""
    columns = [f'sleep_{s}_min' for s in STAGES] + ['sleep_total_min']
    if sleep_sessions.empty:
        return DataFrame(columns=columns)

    ss = sleep_sessions.copy()
    ss['night'] = night_of(ss['end_time'], night_start_hour)
    start = pd.to_datetime(ss['start_time'], utc=True)
    end = pd.to_datetime(ss['end_time'], utc=True)
    ss['minutes'] = (end - start).dt.total_seconds() / 60

    sleep = ss.groupby(['night', 'stage'])['minutes'].sum().unstack(fill_value=0)
    sleep = sleep.reindex(columns=STAGES, fill_value=0)
    sleep.columns = [f'sleep_{s}_min' for s in STAGES]
    sleep['sleep_total_min'] = sleep.sum(axis=1)
    return sleep[sleep['sleep_total_min'].between(*valid_min)]

def sleep_window_hrv(point_metrics: DataFrame, sleep_sessions: DataFrame, night_start_hour: int) -> DataFrame:
    """Mean HRV of readings taken during each night's sleep, keyed by the morning the night ends."""
    hrv = point_metrics[point_metrics['metric_type'] == 'hrv'].copy()
    if hrv.empty or sleep_sessions.empty:
        return DataFrame(columns=['hrv_sleep_mean'])

    ss = sleep_sessions.copy()
    ss['night'] = night_of(ss['end_time'], night_start_hour)
    ss['start'] = pd.to_datetime(ss['start_time'], utc=True)
    ss['end'] = pd.to_datetime(ss['end_time'], utc=True)
    windows = (
        ss.groupby('night')
        .agg(window_start=('start', 'min'), window_end=('end', 'max'))
        .reset_index()
        .sort_values('window_start')
    )

    hrv['time'] = pd.to_datetime(hrv['recorded_at'], utc=True)
    hrv = hrv.sort_values('time')

    matched = pd.merge_asof(hrv, windows, left_on='time', right_on='window_start', direction='backward')
    matched = matched[matched['time'] <= matched['window_end']]
    return matched.groupby('night').agg(hrv_sleep_mean=('value', 'mean'))


def build_daily(exports) -> DataFrame:
    cfg = load_recovery_config()['openmhc']  # same night rules as the pretraining data
    night_start_hour = cfg['night_start_hour']

    daily = pd.concat([
        point_metrics_per_day(exports.point_metrics),
        sleep_window_hrv(exports.point_metrics, exports.sleep_sessions, night_start_hour),
        sleep_per_night(exports.sleep_sessions, night_start_hour, cfg['sleep_valid_min']),
    ], axis=1)

    # one row for every calendar day, so gaps show up as empty rows
    all_dates = pd.date_range(daily.index.min(), daily.index.max()).strftime('%Y-%m-%d')
    daily = daily.reindex(all_dates)
    daily.index.name = 'local_date'

    daily['hrv_readings'] = daily['hrv_readings'].fillna(0).astype(int)
    # sleep is optional, as in the OpenMHC loader
    daily['usable'] = (
        daily['hrv_mean'].notna()
        & daily['resting_hr'].notna()
        & (daily['steps'].notna() | daily['active_energy'].notna())
    )
    return daily.reset_index()[COLUMNS]