# Opus 5.6
import pytest

from recovery_ml.modeling.evaluate import best_f1_threshold, probability_metrics, threshold_metrics,best_mcc_threshold


def test_threshold_metrics_by_hand():
    # 2 true positives, 1 false positive, 1 false negative, 2 true negatives
    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 1, 0, 1, 0, 0]
    m = threshold_metrics(y_true, y_pred)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["mcc"] == pytest.approx(1 / 3)


def test_no_positive_predictions_gives_zero_not_error():
    m = threshold_metrics([1, 0, 0], [0, 0, 0])
    assert m["precision"] == 0 and m["recall"] == 0 and m["f1"] == 0


def test_probability_metrics_perfect_ranking():
    m = probability_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["brier"] == pytest.approx((0.01 + 0.04 + 0.04 + 0.01) / 4)


def test_best_f1_threshold_finds_clean_cutoff():
    y_true = [0, 0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.3, 0.6, 0.7]
    t = best_f1_threshold(y_true, y_prob)
    assert t == pytest.approx(0.6)
    preds = [int(p >= t) for p in y_prob]
    assert preds == y_true

def test_best_mcc_threshold_finds_clean_cutoff():
    y_true = [0, 0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.3, 0.6, 0.7]
    t = best_mcc_threshold(y_true, y_prob)
    assert 0.3 < t <= 0.6
    assert [int(p >= t) for p in y_prob] == y_true


def test_best_mcc_threshold_does_not_flag_everything():
    # weak ranking on a 40% base rate: best-F1 flags every row, MCC does not
    y_true = [0, 1, 0, 0, 0, 0, 0, 1, 1, 1]
    y_prob = [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.3, 0.2, 0.1]
    assert all(p >= best_f1_threshold(y_true, y_prob) for p in y_prob)
    t = best_mcc_threshold(y_true, y_prob)
    assert sum(p >= t for p in y_prob) < len(y_prob)