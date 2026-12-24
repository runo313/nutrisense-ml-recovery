import pandas as pd
import pytest

from recovery_ml.features.daily import sleep_per_night, sleep_window_hrv

SLEEP = pd.DataFrame(
    [
        # nights of Jan 2 and Jan 3: 480 min each, both cross midnight
        ("2026-01-01T22:30:00-05:00", "2026-01-01T23:40:00-05:00", "core"),
        ("2026-01-01T23:40:00-05:00", "2026-01-02T06:30:00-05:00", "core"),
        ("2026-01-02T22:30:00-05:00", "2026-01-02T23:40:00-05:00", "deep"),
        ("2026-01-02T23:40:00-05:00", "2026-01-03T06:30:00-05:00", "core"),
        # night of Jan 4: 60 min, below the valid range
        ("2026-01-04T02:00:00-05:00", "2026-01-04T03:00:00-05:00", "core"),
    ],
    columns=["start_time", "end_time", "stage"],
)


def test_sleep_before_midnight_counts_toward_next_morning():
    sleep = sleep_per_night(SLEEP, 18, [180, 900])
    assert sleep["sleep_total_min"].to_dict() == {"2026-01-02": 480, "2026-01-03": 480}
    assert sleep.loc["2026-01-03", "sleep_deep_min"] == 70


def test_daytime_hrv_is_not_sleep_hrv():
    hrv = pd.DataFrame(
        [("hrv", "2026-01-02T03:00:00-05:00", 60.0), ("hrv", "2026-01-02T15:00:00-05:00", 20.0)],
        columns=["metric_type", "recorded_at", "value"],
    )
    result = sleep_window_hrv(hrv, SLEEP, 18)
    assert result["hrv_sleep_mean"].to_dict() == {"2026-01-02": pytest.approx(60.0)}