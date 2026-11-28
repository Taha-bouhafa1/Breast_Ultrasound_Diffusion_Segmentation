from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _hd95(prediction, target):
    prediction = np.squeeze(prediction)
    target = np.squeeze(target)
    if np.array_equal(prediction, target):
        return 0.0
    if not prediction.any() or not target.any():
        return float(np.hypot(*prediction.shape[-2:]))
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

    dice = 1.0 if denominator == 0 else 2.0 * intersection / denominator
    iou = 1.0 if union == 0 else intersection / union
    hd95 = _hd95(prediction, target)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "hd95": float(hd95),
        "prediction_foreground": prediction_count,
        "ground_truth_foreground": target_count,
    }


def summarize(rows, keys=("dice", "iou", "hd95")):
    summary = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std())
    return summary
