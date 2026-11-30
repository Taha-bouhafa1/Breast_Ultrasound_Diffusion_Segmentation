from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

from metrics.segmentation import to_numpy
from metrics.uncertainty import (
    compute_uncertainty,
    mutual_information as compute_mutual_information,
)


def _plane(value):
    array = to_numpy(value)
    array = np.squeeze(array)
    if array.ndim == 3:
        array = array[0]
    return array


def _condition(value):
    return np.clip(_plane(value), 0.0, 1.0)


def _binary(value, threshold=0.5):
    return (_plane(value) >= float(threshold)).astype(np.float32)


def _probability(value):
    return np.clip(_plane(value), 0.0, 1.0)


def _prepare_axes(axes, rows, columns):
    axes = np.asarray(axes)
    if axes.ndim == 1:
        axes = axes.reshape(1, -1)
    if axes.shape != (rows, columns):
        raise ValueError("Unexpected axes shape")
    return axes


def _add_colorbar(figure, axis, image, label):
    divider = make_axes_locatable(axis)
    colorbar_axis = divider.append_axes("bottom", size="5%", pad=0.18)
    colorbar = figure.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label(label, fontsize=8)
    colorbar.ax.tick_params(labelsize=7)


def save_training_figure(rows, save_path):
    if not rows:
        return
    timesteps = sorted((int(value) for value in rows[0]["steps"]), reverse=True)
    columns = ["original ultrasound", "GT (black background)"]
    columns.extend(f"t={timestep}" for timestep in timesteps)
    columns.append("final binary prediction")
    figure, axes = plt.subplots(
        len(rows),
        len(columns),
        figsize=(3.4 * len(columns), 3.0 * len(rows)),
        squeeze=False,
    )
    axes = _prepare_axes(axes, len(rows), len(columns))
    for row_index, row in enumerate(rows):
        images = [
            (_condition(row["image"]), "gray"),
            (_binary(row["mask"]), "gray"),
        ]
        images.extend(
            (_probability(row["steps"][timestep]["x0"]), "gray")
            for timestep in timesteps
        )
        images.append((_binary(row["prediction"]), "gray"))
        for column_index, axis in enumerate(axes[row_index]):
            array, colormap = images[column_index]
            axis.imshow(
                array,
                cmap=colormap,
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
            )
            axis.axis("off")
            if row_index == 0:
                axis.set_title(columns[column_index], fontsize=10)
    figure.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_validation_figure(
    condition,
    ground_truth,
    samples,
    mean_probability,
    entropy,
    information,
    variance,
    save_path,
    cam=None,
    denoising_steps=None,
):
    sample_count = len(samples)
    if not 1 <= sample_count <= 10:
        raise ValueError("Between one and ten samples are required")
    columns = 5
    panel_count = 9 + sample_count
    if denoising_steps:
        panel_count += len(denoising_steps)
    rows = max(3, (panel_count + columns - 1) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(17.0, 3.0 * rows), squeeze=False)
    axes = _prepare_axes(axes, rows, columns)
    flat_axes = axes.ravel()

    panels = [
        (_condition(condition), "gray", 0.0, 1.0, "original ultrasound", None),
        (_binary(ground_truth), "gray", 0.0, 1.0, "GT (black background)", None),
    ]
    panels.extend(
        (_binary(sample), "gray", 0.0, 1.0, f"sample {index + 1}", None)
        for index, sample in enumerate(samples)
    )
    if denoising_steps:
        panels.extend(
            (
                _probability(x0_array),
                "gray",
                0.0,
                1.0,
                f"t={timestep}",
                None,
            )
            for timestep, x0_array in denoising_steps
        )
    panels.extend(
        [
            (_probability(mean_probability), "gray", 0.0, 1.0, "mean probability", "Probability"),
            (_binary(mean_probability), "gray", 0.0, 1.0, "binary final prediction", None),
            (
                _probability(entropy),
                "jet",
                0.0,
                1.0,
                "predictive entropy",
                "Entropy",
            ),
            (_probability(variance), "jet", 0.0, 0.25, "prediction variance", "Variance"),
            (
                _probability(information),
                "jet",
                0.0,
                1.0,
                "mutual information",
                "Mutual information",
            ),
        ]
    )
    for index, (array, colormap, vmin, vmax, title, label) in enumerate(panels):
        axis = flat_axes[index]
        image = axis.imshow(
            array,
            cmap=colormap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        axis.set_title(title, fontsize=10)
        axis.axis("off")
        if label is not None:
            _add_colorbar(figure, axis, image, label)

    overlay_axis = flat_axes[len(panels)]
    overlay_axis.imshow(
        _condition(condition),
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    overlay_image = overlay_axis.imshow(
        _probability(entropy),
        cmap="inferno",
        alpha=0.55,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    overlay_axis.set_title("uncertainty overlay", fontsize=10)
    overlay_axis.axis("off")
    _add_colorbar(figure, overlay_axis, overlay_image, "Normalized entropy")

    cam_axis = flat_axes[len(panels) + 1]
    cam_axis.imshow(
        _condition(condition),
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    if cam is None:
        cam_axis.text(
            0.5,
            0.5,
            "No Grad-CAM available",
            transform=cam_axis.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 3},
        )
    else:
        cam_image = cam_axis.imshow(
            _probability(cam),
            cmap="jet",
            alpha=0.55,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        _add_colorbar(figure, cam_axis, cam_image, "Grad-CAM score")
    cam_axis.set_title("Grad-CAM overlay", fontsize=10)
    cam_axis.axis("off")

    for axis in flat_axes[panel_count:]:
        axis.axis("off")

    figure.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _save_single_map(array, title, cmap, label, save_path, vmin=0.0, vmax=1.0):
    figure, axis = plt.subplots(figsize=(5.0, 4.2))
    image = axis.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    axis.set_title(title, fontsize=10)
    axis.axis("off")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label=label)
    figure.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_uncertainty_visualization(original_image, prob_samples, output_path):
    mean_probability, entropy, variance = compute_uncertainty(prob_samples)
    information = compute_mutual_information(prob_samples)
    figure, axes = plt.subplots(1, 5, figsize=(22.0, 5.0))
    axes[0].imshow(_condition(original_image), cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title("Original ultrasound")
    axes[1].imshow(mean_probability, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title("Mean probability")
    entropy_image = axes[2].imshow(entropy, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[2].set_title("Predictive entropy")
    figure.colorbar(
        entropy_image,
        ax=axes[2],
        fraction=0.046,
        pad=0.04,
        label="Normalized entropy",
    )
    variance_max = max(float(variance.max()), 1.0e-8)
    variance_image = axes[3].imshow(variance, cmap="inferno", vmin=0.0, vmax=variance_max)
    axes[3].set_title("Prediction variance")
    figure.colorbar(
        variance_image,
        ax=axes[3],
        fraction=0.046,
        pad=0.04,
        label="Variance",
    )
    information_image = axes[4].imshow(information, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[4].set_title("Mutual information")
    figure.colorbar(
        information_image,
        ax=axes[4],
        fraction=0.046,
        pad=0.04,
        label="Mutual information",
    )
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return mean_probability, entropy, variance, information


def save_uncertainty_diagnostics(
    original_image,
    mean_probability,
    entropy,
    variance,
    information,
    output_dir,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mean_probability = _probability(mean_probability)
    entropy = _probability(entropy)
    variance = np.clip(to_numpy(variance), 0.0, None)
    information = _probability(information)
    _save_single_map(
        mean_probability,
        "Mean probability",
        "gray",
        "Probability",
        output_dir / "mean_probability.png",
    )
    _save_single_map(
        entropy,
        "Predictive entropy",
        "inferno",
        "Normalized entropy",
        output_dir / "predictive_entropy.png",
    )
    _save_single_map(
        variance,
        "Prediction variance",
        "inferno",
        "Variance",
        output_dir / "prediction_variance.png",
        vmax=max(float(variance.max()), 1.0e-8),
    )
    _save_single_map(
        information,
        "Mutual information",
        "inferno",
        "Mutual information",
        output_dir / "mutual_information.png",
    )
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    axis.imshow(_condition(original_image), cmap="gray", vmin=0.0, vmax=1.0)
    overlay = axis.imshow(entropy, cmap="inferno", alpha=0.55, vmin=0.0, vmax=1.0)
    axis.set_title("Uncertainty overlay: entropy on ultrasound")
    axis.axis("off")
    figure.colorbar(
        overlay,
        ax=axis,
        fraction=0.046,
        pad=0.04,
        label="Normalized entropy",
    )
    figure.tight_layout()
    figure.savefig(output_dir / "uncertainty_overlay.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_grad_cam_overlay(original_image, cam, save_path):
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    axis.imshow(_condition(original_image), cmap="gray", vmin=0.0, vmax=1.0)
    overlay = axis.imshow(
        _probability(cam),
        cmap="jet",
        alpha=0.55,
        vmin=0.0,
        vmax=1.0,
    )
    axis.set_title("Grad-CAM: predicted tumor region")
    axis.axis("off")
    figure.colorbar(
        overlay,
        ax=axis,
        fraction=0.046,
        pad=0.04,
        label="Grad-CAM score",
    )
    figure.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_explainability_figure(original_image, cam, save_path):
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), squeeze=False)
    axes = axes[0]
    axes[0].imshow(_condition(original_image), cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title("original ultrasound", fontsize=10)
    axes[0].axis("off")
    if cam is None:
        axes[1].text(0.5, 0.5, "No predicted tumor region", ha="center", va="center")
        axes[2].imshow(_condition(original_image), cmap="gray", vmin=0.0, vmax=1.0)
        axes[2].text(0.5, 0.5, "No predicted tumor region", ha="center", va="center")
    else:
        heatmap_image = axes[1].imshow(
            _probability(cam),
            cmap="jet",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        axes[1].set_title("Grad-CAM", fontsize=10)
        _add_colorbar(figure, axes[1], heatmap_image, "Grad-CAM score")
        axes[2].imshow(_condition(original_image), cmap="gray", vmin=0.0, vmax=1.0)
        overlay_image = axes[2].imshow(
            _probability(cam),
            cmap="jet",
            alpha=0.55,
            vmin=0.0,
            vmax=1.0,
        )
        axes[2].set_title("Grad-CAM overlay", fontsize=10)
        _add_colorbar(figure, axes[2], overlay_image, "Grad-CAM score")
    axes[1].axis("off")
    axes[2].axis("off")
    figure.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_explainability_summary(
    original_image,
    ground_truth,
    mean_probability,
    entropy,
    variance,
    information,
    cam,
    save_path,
):
    columns = [
        "original ultrasound",
        "GT (black background)",
        "mean probability",
        "binary predicted mask",
        "predictive entropy",
        "prediction variance",
        "mutual information",
        "uncertainty overlay",
        "Grad-CAM overlay",
    ]
    figure, axes = plt.subplots(3, 3, figsize=(15.0, 14.0))
    axes = axes.ravel()
    variance_max = max(float(np.asarray(variance).max()), 1.0e-8)
    images = [
        (_condition(original_image), "gray", 0.0, 1.0),
        (_binary(ground_truth), "gray", 0.0, 1.0),
        (_probability(mean_probability), "gray", 0.0, 1.0),
        (_binary(mean_probability), "gray", 0.0, 1.0),
        (_probability(entropy), "inferno", 0.0, 1.0),
        (np.clip(to_numpy(variance), 0.0, None), "inferno", 0.0, variance_max),
        (_probability(information), "inferno", 0.0, 1.0),
        (_probability(entropy), "inferno", 0.0, 1.0),
        (_probability(cam) if cam is not None else None, "jet", 0.0, 1.0),
    ]
    for index, (axis, title) in enumerate(zip(axes, columns)):
        array, cmap, vmin, vmax = images[index]
        if array is None:
            axis.text(
                0.5,
                0.5,
                "No predicted tumor region",
                ha="center",
                va="center",
            )
            axis.axis("off")
            continue
        if index in (7, 8):
            axis.imshow(_condition(original_image), cmap="gray", vmin=0.0, vmax=1.0)
            axis.imshow(array, cmap=cmap, alpha=0.55, vmin=vmin, vmax=vmax)
        else:
            axis.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        axis.set_title(title, fontsize=10)
        axis.axis("off")
        if index in (4, 5, 6, 8):
            figure.colorbar(
                axis.images[-1],
                ax=axis,
                fraction=0.046,
                pad=0.04,
                label=(
                    "Normalized entropy"
                    if index == 4
                    else "Variance"
                    if index == 5
                    else "Mutual information"
                    if index == 6
                    else "Grad-CAM score"
                ),
            )
    figure.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_publication_figure(
    condition,
    ground_truth,
    samples,
    mean_probability,
    final_binary,
    entropy,
    variance,
    grad_cam,
    save_path,
    diffusion_cam=None,
    max_samples=5,
    denoising_steps=None,
):
    
    sample_list = list(samples)[: int(max_samples)]
    while len(sample_list) < int(max_samples):
        sample_list.append(sample_list[-1] if sample_list else mean_probability)

    panels = [
        (_condition(condition), "gray", 0.0, 1.0, "Original ultrasound", None),
        (_binary(ground_truth), "gray", 0.0, 1.0, "Ground truth", None),
    ]
    panels.extend(
        (_binary(sample), "gray", 0.0, 1.0, f"Sample {index + 1}", None)
        for index, sample in enumerate(sample_list)
    )
    if denoising_steps:
        panels.extend(
            (
                _probability(x0_array),
                "gray",
                0.0,
                1.0,
                f"t={timestep}",
                None,
            )
            for timestep, x0_array in denoising_steps
        )
    panels.extend(
        [
            (_probability(mean_probability), "gray", 0.0, 1.0, "Mean probability", "Probability"),
            (_binary(final_binary), "gray", 0.0, 1.0, "Final binary", None),
            (_probability(entropy), "jet", 0.0, 1.0, "Predictive entropy", "Entropy"),
            (
                _probability(variance),
                "jet",
                0.0,
                max(0.25, float(np.asarray(variance).max())),
                "Predictive variance",
                "Variance",
            ),
        ]
    )

    columns = 5
    rows = (len(panels) + 2 + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.4 * rows), squeeze=False)
    axes = _prepare_axes(axes, rows, columns)
    flat_axes = axes.ravel()

    for index, (array, colormap, vmin, vmax, title, label) in enumerate(panels):
        axis = flat_axes[index]
        image = axis.imshow(
            array, cmap=colormap, vmin=vmin, vmax=vmax, interpolation="nearest"
        )
        axis.set_title(title, fontsize=10)
        axis.axis("off")
        if label is not None:
            _add_colorbar(figure, axis, image, label)

    overlay_specs = [
        (grad_cam, "Grad-CAM", "jet"),
        (diffusion_cam, "Diffusion-CAM", "jet"),
    ]
    for offset, (overlay, title, colormap) in enumerate(overlay_specs):
        axis = flat_axes[len(panels) + offset]
        axis.imshow(
            _condition(condition), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest"
        )
        if overlay is None:
            axis.text(
                0.5,
                0.5,
                "Not available",
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color="white",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 3},
            )
        else:
            overlay_image = axis.imshow(
                _probability(overlay),
                cmap=colormap,
                alpha=0.55,
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
            )
            _add_colorbar(figure, axis, overlay_image, "Score")
        axis.set_title(title, fontsize=10)
        axis.axis("off")

    for axis in flat_axes[len(panels) + len(overlay_specs):]:
        axis.axis("off")

    figure.suptitle(
        "Conditional DDPM — uncertainty-aware breast ultrasound segmentation",
        fontsize=13,
    )
    figure.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
