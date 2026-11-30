from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from scipy.ndimage import distance_transform_edt


def to_numpy(value):
    if torch is not None and torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _ratio(numerator, denominator, fallback=0.0):
    if denominator == 0:
        return float(fallback)
    return float(numerator / denominator)


def _hd95(prediction, target):
    prediction = np.squeeze(prediction)
    target = np.squeeze(target)
    if np.array_equal(prediction, target):
        return 0.0
    if not prediction.any() or not target.any():
        return float(np.hypot(*prediction.shape))
    distance_to_target = distance_transform_edt(~target)
    distance_to_prediction = distance_transform_edt(~prediction)
    distances = np.concatenate(
        [distance_to_target[prediction], distance_to_prediction[target]]
    )
    return float(np.percentile(distances, 95))


def compute_metrics(probabilities, ground_truth, threshold=0.5):
    probability = to_numpy(probabilities)
    ground_truth = to_numpy(ground_truth)
    prediction = probability >= float(threshold)
    target = ground_truth > 0.5

    prediction_count = int(prediction.sum())
    target_count = int(target.sum())
    intersection = int((prediction & target).sum())
    union = int((prediction | target).sum())
    denominator = prediction_count + target_count
    true_positive = intersection
    false_positive = prediction_count - intersection
    false_negative = target_count - intersection
    true_negative = int(prediction.size) - (
        true_positive + false_positive + false_negative
    )

    dice = 1.0 if denominator == 0 else 2.0 * intersection / denominator
    iou = 1.0 if union == 0 else intersection / union
    hd95 = _hd95(prediction, target)
    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    specificity = _ratio(true_negative, true_negative + false_positive)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "hd95": float(hd95),
        "prediction_foreground": prediction_count,
        "ground_truth_foreground": target_count,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative,
    }


def aggregate_confusion(rows):
    tp = sum(int(row["tp"]) for row in rows)
    fp = sum(int(row["fp"]) for row in rows)
    fn = sum(int(row["fn"]) for row in rows)
    tn = sum(int(row["tn"]) for row in rows)

    foreground_denominator = 2 * tp + fp + fn
    union = tp + fp + fn

    return {
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "dice": 1.0 if foreground_denominator == 0 else 2 * tp / foreground_denominator,
        "iou": 1.0 if union == 0 else tp / union,
    }


def summarize(
    rows, keys=("dice", "iou", "hd95", "precision", "recall", "specificity")
):
    pooled = aggregate_confusion(rows)
    summary = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary[f"{key}_mean"] = pooled.get(key, float(values.mean()))
        summary[f"{key}_std"] = float(values.std())
    return summary
