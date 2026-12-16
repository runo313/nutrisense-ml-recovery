import pandas as pd
from pandas import DataFrame

def build_daily(exports) -> DataFrame:
    pass

def point_metrics_per_day(point_metrics:DataFrame) -> DataFrame: 
    
    point_metrics['local_date'] = (point_metrics['recorded_at'].apply(lambda x: pd.Timestamp(x).date()))

    hrv_daily = (
        point_metrics[point_metrics['metric_type'] == 'hrv']
        .groupby('local_date')
        .agg(
            hrv_mean=('value', 'mean'),
            hrv_readings=('value', 'count'),
            hrv_source=('source_device', 'first')
        )
    )

    step_count_daily = (
        point_metrics[point_metrics['metric_type'] == 'step_count']
        .groupby('local_date')
        .agg(
            steps=('value', 'sum'),
            steps_source=('source_device', 'first')
        )
    )

    active_energy_daily = (
        point_metrics[point_metrics['metric_type'] == 'active_energy_burned']
        .groupby('local_date')
        .agg(
            active_energy=('value', 'sum'),
            ae_source=('source_device', 'first')
        )
    )

    resting_hr_daily = (
        point_metrics[point_metrics['metric_type'] == 'resting_heart_rate']
        .groupby('local_date')
        .agg(
            resting_hr=('value', 'sum'),
            resting_hr_source=('source_device', 'first')
        )
    )
    daily_point_metrics = pd.concat(
        [hrv_daily, step_count_daily, active_energy_daily,resting_hr_daily],
        axis=1
    ).reset_index()
    return daily_point_metrics

def sleep_per_night(sleep_sessions: DataFrame) -> DataFrame:
    sleep_sessions['start_time'] = pd.to_datetime(sleep_sessions['start_time'], utc=True)
    sleep_sessions['end_time'] = pd.to_datetime(sleep_sessions['end_time'], utc=True)

    sleep_sessions['sleep_date'] = (
        sleep_sessions['end_time']
        .apply(lambda x: (x + pd.Timedelta(hours=12)).date())
    )

    sleep_sessions['duration_min'] = (
        sleep_sessions['end_time'] - sleep_sessions['start_time']
    ).dt.total_seconds() / 60

    sleep_daily = (sleep_sessions.pivot_table(
        index='sleep_date',
        columns='stage',
        values='duration_min',
        aggfunc='sum',
        fill_value=0
    ).reset_index())
    sleep_cols = ['core', 'rem','unspecified']
    sleep_daily['sleep_total_min'] = sleep_daily[sleep_cols].sum(axis=1)
    return sleep_daily

def sleep_window_hrv(point_metrics:DataFrame) -> DataFrame:
    pass