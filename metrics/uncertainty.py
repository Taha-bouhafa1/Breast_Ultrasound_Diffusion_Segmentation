from __future__ import annotations

import numpy as np

from metrics.segmentation import aggregate_confusion, to_numpy


def stack_probability_samples(samples, expected_k=None):
    stack = np.stack([to_numpy(sample) for sample in samples], axis=0).astype(np.float32)
    if stack.ndim == 4 and stack.shape[1] == 1:
        stack = stack[:, 0]
    if stack.ndim != 3:
        raise ValueError(f"Expected (K,H,W) probability samples, received {stack.shape}")
    if expected_k is not None and stack.shape[0] != int(expected_k):
        raise ValueError(f"Expected {int(expected_k)} samples, received {stack.shape[0]}")
    if not np.isfinite(stack).all():
        raise ValueError("Probability maps contain NaN or Inf.")
    if stack.min() < -1.0e-5 or stack.max() > 1.00001:
        raise ValueError(
            "Inputs must be probabilities in [0,1], not logits or raw noise predictions."
        )
    return np.clip(stack, 0.0, 1.0)


def binary_entropy(probability, epsilon=1.0e-7):
    values = np.clip(to_numpy(probability).astype(np.float32), epsilon, 1.0 - epsilon)
    return (
        -values * np.log(values)
        - (1.0 - values) * np.log(1.0 - values)
    )


def compute_uncertainty(prob_samples, epsilon=1.0e-7):
    probs = stack_probability_samples(prob_samples)
    clipped = np.clip(probs, epsilon, 1.0 - epsilon)
    mean_prob = clipped.mean(axis=0)
    entropy = binary_entropy(mean_prob, epsilon=epsilon) / np.log(2.0)
    variance = np.var(probs, axis=0)
    return mean_prob, np.clip(entropy, 0.0, 1.0), variance


def average_probability(samples):
    return stack_probability_samples(samples).mean(axis=0)


def normalized_binary_entropy(samples, epsilon=1.0e-7):
    _, entropy, _ = compute_uncertainty(samples, epsilon=epsilon)
    return entropy


def sample_variance(samples):
    _, _, variance = compute_uncertainty(samples)
    return variance


def expected_binary_entropy(samples, epsilon=1.0e-7):
    probs = stack_probability_samples(samples)
    return binary_entropy(probs, epsilon=epsilon).mean(axis=0) / np.log(2.0)


def mutual_information(samples, epsilon=1.0e-7):
    _, entropy, _ = compute_uncertainty(samples, epsilon=epsilon)
    expected = expected_binary_entropy(samples, epsilon=epsilon)
    return np.clip(entropy - expected, 0.0, 1.0)


def probability_statistics(samples, ground_truth=None):
    probs = stack_probability_samples(samples)
    report = {
        "sample_count": int(probs.shape[0]),
        "global_min": float(probs.min()),
        "global_max": float(probs.max()),
        "global_mean": float(probs.mean()),
        "global_std": float(probs.std()),
        "samples": [],
    }
    mask = None
    if ground_truth is not None:
        mask = to_numpy(ground_truth).squeeze() > 0.5
    for index in range(probs.shape[0]):
        values = probs[index]
        item = {
            "index": index,
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "std": float(values.std()),
        }
        if mask is not None:
            item["foreground_mean"] = float(values[mask].mean()) if mask.any() else float("nan")
            item["foreground_std"] = float(values[mask].std()) if mask.any() else float("nan")
            item["background_mean"] = float(values[~mask].mean()) if (~mask).any() else float("nan")
            item["background_std"] = float(values[~mask].std()) if (~mask).any() else float("nan")
        report["samples"].append(item)
    return report


def print_probability_statistics(samples, ground_truth=None, prefix=""):
    report = probability_statistics(samples, ground_truth=ground_truth)
    label = f"{prefix} " if prefix else ""
    print(
        f"{label}prob_stats k={report['sample_count']} "
        f"min={report['global_min']:.6f} max={report['global_max']:.6f} "
        f"mean={report['global_mean']:.6f} std={report['global_std']:.6f}",
        flush=True,
    )
    for item in report["samples"]:
        suffix = ""
        if "foreground_mean" in item:
            suffix = (
                f" fg_mean={item['foreground_mean']:.6f} fg_std={item['foreground_std']:.6f} "
                f"bg_mean={item['background_mean']:.6f} bg_std={item['background_std']:.6f}"
            )
        print(
            f"{label}sample={item['index']} min={item['min']:.6f} "
            f"max={item['max']:.6f} mean={item['mean']:.6f} "
            f"std={item['std']:.6f}{suffix}",
            flush=True,
        )
    return report


def auroc(scores, labels):
    score_values = to_numpy(scores).reshape(-1)
    label_values = to_numpy(labels).reshape(-1).astype(bool)
    positive = int(label_values.sum())
    negative = int(len(label_values) - positive)
    if positive == 0 or negative == 0:
        return float("nan")

    order = np.argsort(score_values)
    ranks = np.empty(len(score_values), dtype=np.float64)
    start = 0
    while start < len(score_values):
        end = start
        while (
            end + 1 < len(score_values)
            and score_values[order[end + 1]] == score_values[order[start]]
        ):
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1

    return float(
        (ranks[label_values].sum() - positive * (positive + 1) / 2.0)
        / (positive * negative)
    )


def expected_calibration_error(probabilities, targets, bins=10):
    probability = to_numpy(probabilities).reshape(-1)
    target = to_numpy(targets).reshape(-1).astype(bool)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        mask = (probability >= edges[index]) & (probability < edges[index + 1])
        if index == bins - 1:
            mask = mask | (probability == 1.0)
        if not mask.any():
            continue
        confidence = probability[mask].mean()
        accuracy = target[mask].mean()
        error += mask.mean() * abs(confidence - accuracy)
    return float(error)
