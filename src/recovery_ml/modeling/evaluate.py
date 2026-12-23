# Opus 5.5
"""Metrics shared by cross-validation, the final test run and personalization."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def threshold_metrics(y_true, y_pred) -> dict:
    """Precision, recall, F1 and MCC for yes/no predictions."""
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }


def probability_metrics(y_true, y_prob) -> dict:
    """PR-AUC, ROC-AUC and Brier score for predicted probabilities."""
    return {
        "pr_auc": average_precision_score(y_true, y_prob),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
    }


def best_f1_threshold(y_true, y_prob) -> float:
    """The probability cutoff with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # the last precision/recall pair has no threshold
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[np.argmax(f1)])

def best_mcc_threshold(y_true, y_prob, step: float = 0.01) -> float:
    """The probability cutoff with the highest MCC, scanned from step to 1 - step."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    thresholds = np.arange(step, 1, step)
    scores = [matthews_corrcoef(y_true, (y_prob >= t).astype(int)) for t in thresholds]
    return float(round(thresholds[int(np.argmax(scores))], 4))