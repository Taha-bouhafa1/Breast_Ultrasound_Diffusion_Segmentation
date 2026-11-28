from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT_FOR_IMPORTS = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT_FOR_IMPORTS not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_FOR_IMPORTS)

from datasets.busi_dataset import build_datasets
from diffusion.noise_scheduler import NoiseScheduler
from diffusion.sampler import DDIMSampler
from metrics.segmentation import compute_metrics, summarize
from metrics.uncertainty import (
    auroc,
    compute_uncertainty,
    expected_calibration_error,
    mutual_information,
    print_probability_statistics,
)
from models.conditional_ddpm.diffusion_cam import compute_tumor_grad_cam
from models.conditional_ddpm.unet import build_conditional_unet
from training.train_conditional_ddpm import sample_masks
from utils.visualization import save_explainability_figure, save_validation_figure


def load_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text())


def save_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2))


def finite_mean(values):
    array = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if len(array) == 0:
        return float("nan")
    return float(array.mean())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="configs/conditional_ddpm.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-images", default=None, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    data_root = Path(args.data_root).resolve() if args.data_root else project_root
    config = load_yaml(project_root / args.config)
    dataset_config = load_yaml(project_root / config["dataset_config"])
    seed = int(config["seed"])

    checkpoint_path = (
        Path(args.checkpoint).resolve()
        if args.checkpoint
        else project_root / config["checkpoint"]["dir"] / "best.pth"
    )
    if not args.checkpoint and not checkpoint_path.exists():
        fallback = checkpoint_path.with_name("latest.pth")
        if fallback.exists():
            checkpoint_path = fallback
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else project_root / config["paths"]["results_dir"] / "final_evaluation"
    )
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    print(f"checkpoint={checkpoint_path}", flush=True)

    _, _, test_dataset = build_datasets(
        data_root,
        dataset_config,
        seed=seed,
        validation_subset=None,
    )
    if args.max_images is not None:
        indices = list(range(min(int(args.max_images), len(test_dataset))))
        test_dataset = torch.utils.data.Subset(test_dataset, indices)
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=int(config["training"]["eval_batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    print(f"test_images={len(test_dataset)}", flush=True)

    model = build_conditional_unet(config, int(dataset_config["image_size"][0])).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    scheduler = NoiseScheduler(
        num_timesteps=int(config["diffusion"]["timesteps"]),
        schedule=config["diffusion"]["noise_schedule"],
    )
    sampler = DDIMSampler(
        model,
        scheduler,
        num_steps=int(config["diffusion"]["ddim_steps"]),
        eta=float(config["diffusion"]["ddim_eta"]),
    )

    k_values = [int(value) for value in config["uncertainty"]["k_values"]]
    entropy_epsilon = float(config["uncertainty"]["entropy_eps"])
    compute_variance = bool(config["uncertainty"]["variance"])
    fieldnames = [
        "k",
        "path",
        "class",
        "dice",
        "iou",
        "hd95",
        "prediction_foreground",
        "ground_truth_foreground",
        "entropy_mean",
        "variance_mean",
        "calibration_error",
    ]
    summaries = {}

    for k in k_values:
        metric_rows = []
        entropy_aurocs = []
        variance_aurocs = []
        calibration_errors = []
        saved_figures = 0
        cam_saved = False

        for batch_index, batch in enumerate(test_loader):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            samples, _ = sample_masks(
                sampler,
                images,
                k=k,
                seed=seed + 10000,
                capture=False,
            )
            samples = samples.cpu()

            for index in range(images.shape[0]):
                image_samples = [samples[sample_index, index, 0] for sample_index in range(k)]
                ground_truth = masks[index].cpu()
                mean_probability, entropy, variance = compute_uncertainty(
                    image_samples,
                    epsilon=entropy_epsilon,
                )
                information = mutual_information(image_samples, epsilon=entropy_epsilon)
                if not compute_variance:
                    variance = np.zeros_like(entropy)
                metrics = compute_metrics(
                    mean_probability,
                    ground_truth,
                    threshold=0.5,
                )
                prediction = mean_probability >= 0.5
                target = ground_truth.numpy() > 0.5
                error = prediction != target
                entropy_aurocs.append(auroc(entropy, error))
                variance_aurocs.append(auroc(variance, error))
                calibration_errors.append(
                    expected_calibration_error(mean_probability, target, bins=10)
                )
                metric_rows.append(
                    {
                        "k": k,
                        "path": batch["path"][index],
                        "class": batch["class"][index],
                        "dice": metrics["dice"],
                        "iou": metrics["iou"],
                        "hd95": metrics["hd95"],
                        "prediction_foreground": metrics["prediction_foreground"],
                        "ground_truth_foreground": metrics["ground_truth_foreground"],
                        "entropy_mean": float(entropy.mean()),
                        "variance_mean": float(variance.mean()),
                        "calibration_error": float(calibration_errors[-1]),
                    }
                )

                if saved_figures >= 5:
                    continue
                example_number = saved_figures + 1
                figure_samples = [
                    samples[sample_index, index, 0]
                    for sample_index in range(min(5, k))
                ]
                print_probability_statistics(
                    image_samples,
                    ground_truth,
                    prefix=f"test_k{k:02d}_example_{example_number:02d}",
                )
                figure_path = figures_dir / f"test_k{k:02d}_example_{example_number:02d}.png"
                save_validation_figure(
                    images[index].cpu(),
                    ground_truth,
                    figure_samples,
                    mean_probability,
                    entropy,
                    information,
                    variance,
                    figure_path,
                )
                if not cam_saved:
                    try:
                        cam = compute_tumor_grad_cam(
                            model,
                            scheduler,
                            images[index : index + 1],
                            250,
                            seed + 30000 + batch_index * 1000 + index,
                        )
                    except RuntimeError as error:
                        print(f"grad_cam_skipped reason={error}", flush=True)
                    else:
                        save_explainability_figure(
                            images[index].cpu(),
                            cam[0, 0],
                            figures_dir / f"explainability_k{k:02d}_example_{example_number:02d}.png",
                        )
                        cam_saved = True
                saved_figures += 1

        csv_path = output_dir / f"test_metrics_k{k:02d}.csv"
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metric_rows)

        summary = summarize(metric_rows)
        summary.update(
            {
                "k": k,
                "entropy_auroc_mean": finite_mean(entropy_aurocs),
                "variance_auroc_mean": finite_mean(variance_aurocs),
                "calibration_error_mean": finite_mean(calibration_errors),
            }
        )
        summaries[f"k_{k}"] = summary
        print(
            f"k={k} dice={summary['dice_mean']:.4f} "
            f"iou={summary['iou_mean']:.4f} "
            f"entropy_auroc={summary['entropy_auroc_mean']:.4f} "
            f"variance_auroc={summary['variance_auroc_mean']:.4f}",
            flush=True,
        )

    save_json(output_dir / "final_evaluation_summary.json", summaries)
    print(f"FINISHED final_evaluation={output_dir}", flush=True)


if __name__ == "__main__":
    main()
