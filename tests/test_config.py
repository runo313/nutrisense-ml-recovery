"""Config sanity checks. Also guards against accidental edits to the copied thresholds."""
from recovery_ml.config import get_threshold, load_recovery_config, load_thresholds


def test_hrv_label_threshold_matches_nutrisense():
    hrv = get_threshold("hrv_sdnn_baseline_deviation")
    assert hrv["soft_bound"] == -0.15
    assert hrv["bound_mode"] == "pct_of_base"
    assert hrv["baseline_window_days"] == 30
    assert hrv["min_data_days"] == 14


def test_label_points_at_an_existing_threshold():
    label = load_recovery_config()["label"]
    row = get_threshold(label["threshold_id"])
    assert label["bound_field"] in row


def test_metric_key_map_covers_every_threshold_row():
    metric_keys = {row["metric_key"] for row in load_thresholds()["baselineRows"]}
    mapped = set(load_recovery_config()["metric_key_map"])
    assert metric_keys == mapped
