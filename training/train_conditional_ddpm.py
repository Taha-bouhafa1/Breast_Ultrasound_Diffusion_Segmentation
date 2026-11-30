from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

PROJECT_ROOT_FOR_IMPORTS = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT_FOR_IMPORTS not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_FOR_IMPORTS)

from datasets.busi_dataset import build_datasets
from diffusion.noise_scheduler import NoiseScheduler
from diffusion.sampler import DDIMSampler
from metrics.segmentation import compute_metrics, summarize
from metrics.uncertainty import (
    compute_uncertainty,
    mutual_information,
    print_probability_statistics,
)
from models.conditional_ddpm.diffusion_cam import (
    compute_diffusion_cam,
    compute_tumor_grad_cam,
)
from models.conditional_ddpm.unet import build_conditional_unet
from utils.plotting import save_loss_plot
from utils.visualization import (
    save_explainability_figure,
    save_publication_figure,
    save_training_figure,
    save_validation_figure,
)


def log(message):
    print(message, flush=True)


def config_hash(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_checkpoint_state(
    epoch,
    model_raw,
    optimizer,
    scaler,
    lr_scheduler,
    train_generator,
    best_dice,
    config,
    dataset_config,
    config_fingerprint,
    dataset_fingerprint,
    history,
    device,
):
    return {
        "epoch": epoch,
        "model": model_raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "train_generator_state": train_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "random_state": random.getstate(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state_all() if device.type == "cuda" else None
        ),
        "history": history,
        "best_dice": best_dice,
        "config": config,
        "dataset_config": dataset_config,
        "config_hash": config_fingerprint,
        "dataset_config_hash": dataset_fingerprint,
    }


def set_seed(seed):
    value = int(seed)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def load_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text())


def save_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2))


def append_csv_rows(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def build_optimizer(parameters, training_config):
    learning_rate = float(training_config["learning_rate"])
    weight_decay = float(training_config.get("weight_decay", 0.0))
    name = str(training_config.get("optimizer", "adam")).lower()
    if name == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    return torch.optim.Adam(
        parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )


def build_lr_scheduler(optimizer, epochs, warmup_epochs, name="cosine"):
    schedule = str(name).lower()
    if schedule in ("none", "constant", "fixed"):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.0)

    def multiplier(epoch):
        warmup = max(1, int(warmup_epochs))
        if epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = float(epoch - warmup) / float(max(1, int(epochs) - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def diffusion_steps(config):
    diffusion_config = config["diffusion"]
    return int(diffusion_config.get("ddpm_steps", diffusion_config.get("ddim_steps", 100)))


def validation_steps(config):
    return int(config["diffusion"].get("validation_steps", 100))


def capture_steps(config):
    values = config["diffusion"].get("capture_timesteps", (0.75, 0.5, 0.25))
    total = int(config["diffusion"]["timesteps"])
    steps = []
    for value in values:
        if isinstance(value, float) and 0.0 <= value <= 1.0:
            steps.append(int(round(value * total)))
        else:
            steps.append(int(value))
    return sorted(set(steps), reverse=True)


def sample_masks(sampler, conditions, k, seed, capture=False, batch_size=None):
    k = int(k)
    B = int(conditions.shape[0])
    if batch_size is None:
        batch_size = B
    batch_size = max(1, min(batch_size, B))

    per_image = [[] for _ in range(B)]
    captured_parts = {timestep: [] for timestep in sampler.capture_timesteps}

    for start in range(0, B, batch_size):
        end = min(start + batch_size, B)
        batch_conditions = conditions[start:end]
        b = batch_conditions.shape[0]

        
        expanded = batch_conditions.repeat_interleave(k, dim=0)

        generator = torch.Generator(device=conditions.device)
        
        
        generator.manual_seed(int(seed) + start * 1000003)

        prediction, captured = sampler.sample(
            expanded,
            generator=generator,
            capture=capture,
        )
        prediction = prediction.view(b, k, *prediction.shape[1:])

        for image_index in range(b):
            global_index = start + image_index
            for sample_index in range(k):
                per_image[global_index].append(
                    prediction[image_index, sample_index]
                )

        if capture:
            for timestep, value in captured.items():
                for image_index in range(b):
                    global_index = start + image_index
                    slice_ = slice(image_index * k, (image_index + 1) * k)
                    captured_parts[timestep].append(
                        {
                            "x_t": value["x_t"][slice_],
                            "x0": value["x0"][slice_],
                        }
                    )

    
    result = torch.stack(
        [torch.stack(samples, dim=0) for samples in per_image], dim=0
    )  
    result = result.transpose(0, 1)  

    captured = {}
    for timestep, values in captured_parts.items():
        if values:
            captured[timestep] = {
                key: torch.cat([v[key] for v in values], dim=0)
                for key in values[0]
            }

    return result, captured


def collect_loader(loader, device):
    conditions = []
    masks = []
    paths = []
    classes = []
    for batch in loader:
        conditions.append(batch["image"])
        masks.append(batch["mask"])
        paths.extend(batch["path"])
        classes.extend(batch["class"])
    return (
        torch.cat(conditions, dim=0).to(device),
        torch.cat(masks, dim=0).to(device),
        paths,
        classes,
    )


@torch.no_grad()
def compute_validation_noise_mse(model_raw, scheduler, val_loader, device, max_batches=1):
    was_training = model_raw.training
    model_raw.eval()
    total_loss = 0.0
    batches = 0
    for batch_index, batch in enumerate(val_loader):
        if batch_index >= int(max_batches):
            break
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        timesteps = scheduler.sample_timesteps(images.shape[0], device)
        noise = torch.randn_like(masks)
        noisy_masks = scheduler.q_sample(masks, timesteps, noise)
        predicted_noise = model_raw(noisy_masks, images, timesteps)
        loss = ((predicted_noise.float() - noise) ** 2).mean()
        total_loss += float(loss.detach())
        batches += 1
    if was_training:
        model_raw.train()
    return total_loss / max(1, batches)


def run_validation(
    model_raw,
    scheduler,
    sampler,
    val_loader,
    train_example_loader,
    config,
    uncertainty_config,
    device,
    epoch,
    results_dir,
    seed,
    full_uncertainty=False,
):
    model_raw.eval()
    training_config = config["training"]
    k = int(
        training_config["sample_k_full_validation"]
        if full_uncertainty
        else training_config["sample_k_validation"]
    )
    compute_variance = bool(uncertainty_config["variance"]) and full_uncertainty
    threshold = 0.5
    validation_start = time.time()
    log(
        f"validation_start epoch={epoch} "
        f"mode={'full' if full_uncertainty else 'light'} "
        f"k={k} sampler={type(sampler).__name__} "
        f"steps={int(sampler.num_steps)}"
    )

    eval_batch_size = max(1, int(training_config["eval_batch_size"]))
    sample_parts = [[] for _ in range(k)]
    all_paths = []
    all_classes = []
    all_masks = []
    all_conditions = []
    all_captured = []
    total_conditions = 0

    
    val_dataset = val_loader.dataset
    tumor_indices = []
    normal_indices = []
    for idx in range(len(val_dataset)):
        mask = val_dataset[idx]["mask"]
        if float(mask.max()) > 0.5:
            tumor_indices.append(idx)
        else:
            normal_indices.append(idx)
    selected_indices = tumor_indices[:3] + normal_indices[:1]
    log(
        f"validation_selection epoch={epoch} "
        f"tumor={len(tumor_indices)} normal={len(normal_indices)} "
        f"selected={selected_indices}"
    )
    selected_subset = torch.utils.data.Subset(val_dataset, selected_indices)
    selected_loader = torch.utils.data.DataLoader(
        selected_subset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    for batch in selected_loader:
        images = batch["image"].to(device, non_blocking=True)
        masks_batch = batch["mask"].to(device, non_blocking=True)
        b = images.shape[0]
        all_conditions.append(images.detach().cpu())
        sample_batch, captured = sample_masks(
            sampler,
            images,
            k=k,
            seed=seed + 1000,
            capture=True,
            batch_size=b,
        )
        for sample_index in range(k):
            sample_parts[sample_index].append(sample_batch[sample_index].cpu())
        all_captured.append(captured)
        all_paths.extend(batch["path"])
        all_classes.extend(batch["class"])
        all_masks.append(masks_batch.cpu())
        total_conditions += b
        log(
            f"validation_progress epoch={epoch} "
            f"sampled={total_conditions} k={k}"
        )
    samples = [torch.cat(parts, dim=0) for parts in sample_parts]
    masks = torch.cat(all_masks, dim=0)
    conditions = torch.cat(all_conditions, dim=0)
    paths = all_paths
    classes = all_classes
    cpu_samples = samples

    
    combined_captured = {}
    for captured in all_captured:
        for timestep, data in captured.items():
            if timestep not in combined_captured:
                combined_captured[timestep] = {"x_t": [], "x0": []}
            combined_captured[timestep]["x_t"].append(data["x_t"].cpu())
            combined_captured[timestep]["x0"].append(data["x0"].cpu())
    for timestep in combined_captured:
        combined_captured[timestep]["x_t"] = torch.cat(
            combined_captured[timestep]["x_t"], dim=0
        )
        combined_captured[timestep]["x0"] = torch.cat(
            combined_captured[timestep]["x0"], dim=0
        )
    sampling_seconds = time.time() - validation_start
    log(f"validation_timing epoch={epoch} stage=sampling seconds={sampling_seconds:.1f}")
    epsilon = float(uncertainty_config["entropy_eps"])
    if full_uncertainty:
        uncertainty_rows = [
            compute_uncertainty(
                [cpu_samples[sample_index][index, 0] for sample_index in range(k)],
                epsilon=epsilon,
            )
            for index in range(conditions.shape[0])
        ]
        mean_probability = np.stack([row[0] for row in uncertainty_rows], axis=0)
        entropy = np.stack([row[1] for row in uncertainty_rows], axis=0)
        variance = (
            np.stack([row[2] for row in uncertainty_rows], axis=0)
            if compute_variance
            else np.zeros_like(entropy)
        )
        information = np.stack(
            [
                mutual_information(
                    [cpu_samples[sample_index][index, 0] for sample_index in range(k)],
                    epsilon=epsilon,
                )
                for index in range(conditions.shape[0])
            ],
            axis=0,
        )
    else:
        mean_probability = np.stack(
            [
                np.stack(
                    [
                        cpu_samples[sample_index][index, 0].numpy().astype(np.float32)
                        for sample_index in range(k)
                    ],
                    axis=0,
                ).mean(axis=0)
                for index in range(conditions.shape[0])
            ],
            axis=0,
        )
        entropy = np.zeros_like(mean_probability)
        variance = np.zeros_like(mean_probability)
        information = np.zeros_like(mean_probability)

    metric_rows = []
    for index in range(conditions.shape[0]):
        metrics = compute_metrics(
            mean_probability[index],
            masks[index].cpu(),
            threshold=threshold,
        )
        metric_rows.append(
            {
                "epoch": epoch,
                "path": paths[index],
                "class": classes[index],
                "dice": metrics["dice"],
                "iou": metrics["iou"],
                "hd95": metrics["hd95"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "specificity": metrics["specificity"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tn": metrics["tn"],
                "prediction_foreground": metrics["prediction_foreground"],
                "ground_truth_foreground": metrics["ground_truth_foreground"],
            }
        )

    fieldnames = [
        "epoch",
        "path",
        "class",
        "dice",
        "iou",
        "hd95",
        "precision",
        "recall",
        "specificity",
        "tp",
        "fp",
        "fn",
        "tn",
        "prediction_foreground",
        "ground_truth_foreground",
    ]
    append_csv_rows(results_dir / "validation_metrics.csv", metric_rows, fieldnames)
    summary = summarize(metric_rows)

    figure_seconds = 0.0
    if full_uncertainty:
        figure_start = time.time()
        mean_tensor = torch.from_numpy(mean_probability).to(device)
        entropy_tensor = torch.from_numpy(entropy).to(device)
        figure_count = min(
            int(training_config["validation_figure_examples"]), conditions.shape[0]
        )
        scheduled_steps = capture_steps(config)
        cam_timestep = (
            scheduled_steps[len(scheduled_steps) // 2]
            if scheduled_steps
            else int(config["diffusion"]["timesteps"]) // 2
        )
        for index in range(figure_count):
            figure_samples = [
                samples[sample_index][index, 0].cpu() for sample_index in range(k)
            ]
            print_probability_statistics(
                figure_samples,
                masks[index].cpu(),
                prefix=f"validation_epoch_{epoch:03d}_example_{index + 1:02d}",
            )
        cam = None
        diffusion_cam = None
        if index == 0:
            try:
                
                
                cam_condition = conditions[0:1].to(device)
                cam_generator = torch.Generator(device=device)
                cam_generator.manual_seed(seed + 40000 + epoch * 1000)
                _, cam_captured = sampler.sample(
                    cam_condition,
                    generator=cam_generator,
                    capture=True,
                )
                cam_x_t = None
                if cam_timestep in cam_captured:
                    cam_x_t = cam_captured[cam_timestep]["x_t"][0:1]
                cam = compute_tumor_grad_cam(
                    model_raw,
                    scheduler,
                    cam_condition,
                    cam_timestep,
                    seed + 40000 + epoch * 1000,
                    x_t=cam_x_t,
                )
                
                diffusion_cam = compute_diffusion_cam(
                    model_raw,
                    scheduler,
                    cam_condition,
                    timesteps=[cam_timestep],
                    seed=seed + 50000 + epoch * 1000,
                )
            except RuntimeError as error:
                log(f"cam_skipped epoch={epoch + 1} reason={error}")
        
        denoising_steps = []
        if combined_captured:
            scheduled = capture_steps(config)
            for timestep in scheduled:
                if timestep in combined_captured:
                    x0_for_image = combined_captured[timestep]["x0"][index]
                    denoising_steps.append((timestep, x0_for_image))
        save_validation_figure(
            conditions[index].cpu(),
            masks[index].cpu(),
            figure_samples,
            mean_tensor[index].cpu(),
            entropy_tensor[index].cpu(),
            information[index],
            variance[index],
            results_dir
            / "figures"
            / f"validation_epoch_{epoch:03d}_example_{index + 1:02d}.png",
            cam[0, 0] if cam is not None else None,
            denoising_steps=denoising_steps,
        )
        save_publication_figure(
            conditions[index].cpu(),
            masks[index].cpu(),
            figure_samples,
            mean_tensor[index].cpu(),
            mean_tensor[index].cpu() >= 0.5,
            entropy_tensor[index].cpu(),
            variance[index],
            cam[0, 0] if cam is not None else None,
            results_dir
            / "figures"
            / f"publication_epoch_{epoch:03d}_example_{index + 1:02d}.png",
            diffusion_cam[0, 0] if diffusion_cam is not None else None,
            denoising_steps=denoising_steps,
        )
        if cam is not None:
            save_explainability_figure(
                conditions[index].cpu(),
                cam[0, 0],
                results_dir
                / "figures"
                / f"explainability_epoch_{epoch:03d}_example_{index + 1:02d}.png",
            )

        train_conditions, train_masks, _, _ = collect_loader(train_example_loader, device)
        final_prediction, captured = sample_masks(
            sampler,
            train_conditions,
            k=1,
            seed=seed + 2000,
            capture=True,
        )
        for timestep in scheduled_steps:
            if timestep not in captured:
                raise RuntimeError(f"Sampler did not capture t={timestep}")

        figure_rows = []
        for index in range(train_conditions.shape[0]):
            figure_rows.append(
                {
                    "image": train_conditions[index].cpu(),
                    "mask": train_masks[index].cpu(),
                    "steps": {
                        timestep: {"x0": captured[timestep]["x0"][index].cpu()}
                        for timestep in scheduled_steps
                    },
                    "prediction": final_prediction[0][index].cpu(),
                }
            )

        examples_per_figure = int(training_config["validation_figure_examples"])
        figures = int(training_config["validation_figure_groups"])
        for group in range(figures):
            start = group * examples_per_figure
            end = start + examples_per_figure
            selected = figure_rows[start:end]
            if not selected:
                break
            save_training_figure(
                selected,
                results_dir
                / "figures"
                / f"training_epoch_{epoch:03d}_group_{group + 1:02d}.png",
            )
        figure_seconds = time.time() - figure_start
        log(
            f"validation_timing epoch={epoch} stage=figures_and_cam "
            f"seconds={figure_seconds:.1f}"
        )

    summary["epoch"] = epoch
    summary["checkpoint_dice"] = summary["dice_mean"]
    if full_uncertainty:
        summary["entropy_mean"] = float(entropy.mean())
        summary["variance_mean"] = float(variance.mean())
        summary["mutual_information_mean"] = float(information.mean())
    log(
        f"validation_done epoch={epoch} "
        f"mode={'full' if full_uncertainty else 'light'} "
        f"total_s={time.time() - validation_start:.1f}"
    )
    return summary, metric_rows


def apply_smoke_settings(config, dataset_config):
    dataset_config["image_size"] = [64, 64]
    config["model"]["attention_resolutions"] = [16, 8]
    config["model"]["rsu_depths"] = [3, 2, 2, 2, 2]
    config["diffusion"]["ddpm_steps"] = 20
    config["diffusion"]["ddim_steps"] = 20
    config["diffusion"]["validation_steps"] = 20
    config["diffusion"]["capture_timesteps"] = [0.75, 0.5, 0.25]
    config["training"]["epochs"] = 1
    config["training"]["validation_frequency"] = 1
    config["training"]["validation_subset_size"] = 4
    config["training"]["validation_figure_examples"] = 2
    config["training"]["validation_figure_groups"] = 1
    config["training"]["sample_k_validation"] = 2
    config["training"]["sample_k_full_validation"] = 2
    config["training"]["full_uncertainty_epochs"] = [1]
    config["training"]["log_every_steps"] = 1
    config["paths"]["results_dir"] = "results/ddpm_smoke"
    config["checkpoint"]["dir"] = "checkpoints/ddpm_smoke"
    return 4


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="configs/conditional_ddpm.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    config_path = project_root / args.config
    config = load_yaml(config_path)
    dataset_config = load_yaml(project_root / config["dataset_config"])
    data_root = Path(args.data_root).resolve() if args.data_root else project_root
    seed = int(config["seed"])
    set_seed(seed)

    limit_batches = None
    if args.smoke_test:
        limit_batches = apply_smoke_settings(config, dataset_config)
        log("SMOKE TEST MODE: short run, small images, no full training")

    training_config = config["training"]
    diffusion_config = config["diffusion"]
    uncertainty_config = config["uncertainty"]
    results_dir = project_root / config["paths"]["results_dir"]
    checkpoint_dir = project_root / config["checkpoint"]["dir"]
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    marker_path = results_dir / "training_complete.json"
    if marker_path.exists():
        marker_path.unlink()
    save_json(results_dir / "config.json", config)
    save_json(results_dir / "dataset_config.json", dataset_config)
    config_fingerprint = config_hash(config)
    dataset_fingerprint = config_hash(dataset_config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")
    if device.type == "cuda":
        log(f"gpu_count={torch.cuda.device_count()}")
        log(f"gpu_name={torch.cuda.get_device_name(0)}")

    num_workers = 0 if args.smoke_test else int(dataset_config["dataloader"]["num_workers"])
    pin_memory = device.type == "cuda"
    train_dataset, val_dataset, _ = build_datasets(
        data_root,
        dataset_config,
        seed=seed,
        validation_subset=int(training_config["validation_subset_size"]),
    )
    log(
        f"dataset train={len(train_dataset)} val={len(val_dataset)} "
        f"val_subset={min(len(val_dataset), int(training_config['validation_subset_size']))}"
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=int(training_config["batch_size_per_gpu"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=train_generator,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=int(training_config["eval_batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
    example_count = int(training_config["validation_figure_examples"]) * int(
        training_config["validation_figure_groups"]
    )
    example_count = min(example_count, len(train_dataset))
    example_indices = list(range(example_count))
    train_example_dataset = torch.utils.data.Subset(train_dataset, example_indices)
    train_example_loader = torch.utils.data.DataLoader(
        train_example_dataset,
        batch_size=max(1, example_count),
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=False,
    )

    image_size = int(dataset_config["image_size"][0])
    model_raw = build_conditional_unet(config, image_size).to(device)
    model = (
        nn.DataParallel(model_raw)
        if device.type == "cuda" and torch.cuda.device_count() > 1
        else model_raw
    )
    scheduler = NoiseScheduler(
        num_timesteps=int(diffusion_config["timesteps"]),
        schedule=diffusion_config["noise_schedule"],
    )
    sampler = DDIMSampler(
        model_raw,
        scheduler,
        num_steps=validation_steps(config),
        capture_timesteps=diffusion_config.get("capture_timesteps", (0.75, 0.5, 0.25)),
    )

    optimizer = build_optimizer(model_raw.parameters(), training_config)
    lr_scheduler = build_lr_scheduler(
        optimizer,
        int(training_config["epochs"]),
        int(training_config["warmup_epochs"]),
        training_config.get("lr_scheduler", "cosine"),
    )
    amp_enabled = bool(training_config["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    criterion = nn.MSELoss()

    start_epoch = 0
    best_dice = -1.0
    resume_path = args.resume
    if args.resume_latest and not resume_path:
        candidate = checkpoint_dir / "latest.pth"
        if candidate.exists():
            resume_path = str(candidate)
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model_raw.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        if "lr_scheduler" in checkpoint:
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        if "train_generator_state" in checkpoint:
            train_generator.set_state(checkpoint["train_generator_state"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if "numpy_rng_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng_state"])
        if "random_state" in checkpoint:
            random.setstate(checkpoint["random_state"])
        if "cuda_rng_state" in checkpoint and device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_dice = float(checkpoint.get("best_dice", -1.0))
        best_checkpoint = checkpoint_dir / "best.pth"
        if best_checkpoint.exists():
            best_state = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
            best_dice = float(best_state.get("best_dice", best_dice))
        log(f"resumed from {resume_path} at epoch {start_epoch} best_dice={best_dice:.4f}")

    history_path = results_dir / "history.json"
    if resume_path and "history" in checkpoint:
        history = checkpoint["history"]
    else:
        history = json.loads(history_path.read_text()) if history_path.exists() else []
    accumulation = max(1, int(training_config["gradient_accumulation_steps"]))
    epochs = int(training_config["epochs"])
    validation_frequency = max(1, int(training_config["validation_frequency"]))
    full_uncertainty_epochs = {
        int(value) for value in training_config.get("full_uncertainty_epochs", [10])
    }
    no_improvement = 0
    early_stopped = False
    last_completed_epoch = start_epoch

    log("starting training")
    for epoch in range(start_epoch, epochs):
        last_completed_epoch = epoch + 1
        model.train()
        progress = tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{epochs}",
            leave=False,
            dynamic_ncols=True,
            file=sys.stdout,
        )
        running_loss = torch.zeros((), device=device)
        micro_batches = 0
        global_step = epoch * max(1, len(train_loader) // accumulation)

        for batch_index, batch in enumerate(progress):
            if limit_batches is not None and batch_index >= limit_batches:
                break
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            timesteps = scheduler.sample_timesteps(images.shape[0], device)
            noise = torch.randn_like(masks)
            noisy_masks = scheduler.q_sample(masks, timesteps, noise)

            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                predicted_noise = model(noisy_masks, images, timesteps)
                loss = criterion(predicted_noise, noise)

            scaler.scale(loss / accumulation).backward()
            running_loss += loss.detach()
            micro_batches += 1

            if micro_batches % accumulation == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % int(training_config["log_every_steps"]) == 0:
                    progress.set_postfix(
                        loss=f"{running_loss.item() / max(1, micro_batches):.4f}",
                        step=global_step,
                        lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                        refresh=True,
                    )
                    progress.refresh()
                    sys.stdout.flush()

        if micro_batches % accumulation != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        lr_scheduler.step()
        mean_loss = running_loss.item() / max(1, micro_batches)
        validation_noise_mse = compute_validation_noise_mse(
            model_raw,
            scheduler,
            val_loader,
            device,
            max_batches=training_config["validation_noise_batches"],
        )
        log(
            f"epoch {epoch + 1}/{epochs} "
            f"train_mse={mean_loss:.6f} "
            f"val_mse={validation_noise_mse:.6f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        (results_dir / "heartbeat.txt").write_text(
            f"epoch={epoch + 1} time={time.time()}\n"
        )

        should_validate = (epoch + 1) % validation_frequency == 0 or epoch + 1 == epochs
        improved = False
        if should_validate:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            summary, _ = run_validation(
                model_raw,
                scheduler,
                sampler,
                val_loader,
                train_example_loader,
                config,
                uncertainty_config,
                device,
                epoch + 1,
                results_dir,
                seed,
                full_uncertainty=(
                    epoch + 1 in full_uncertainty_epochs or epoch + 1 == epochs
                ),
            )
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_mse": mean_loss,
                    "val_mse": validation_noise_mse,
                    **summary,
                }
            )
            save_json(history_path, history)
            save_loss_plot(history, results_dir / "loss_plot.png")
            log(
                "validation "
                f"dice={summary['dice_mean']:.4f} "
                f"iou={summary['iou_mean']:.4f} "
                f"precision={summary['precision_mean']:.4f} "
                f"recall={summary['recall_mean']:.4f} "
                f"specificity={summary['specificity_mean']:.4f} "
                f"hd95={summary['hd95_mean']:.2f}"
            )
            artifact_paths = [
                results_dir / "validation_metrics.csv",
                results_dir / "loss_plot.png",
            ]
            artifact_paths.extend(
                sorted(figures_dir.glob(f"validation_epoch_{epoch + 1:03d}_*.png"))
            )
            artifact_paths.extend(
                sorted(figures_dir.glob(f"training_epoch_{epoch + 1:03d}_*.png"))
            )
            artifact_paths.extend(
                sorted(
                    path
                    for path in figures_dir.rglob("*")
                    if path.is_file()
                    and (
                        f"epoch_{epoch + 1:03d}_" in path.name
                        or f"epoch_{epoch:03d}_" in path.name
                    )
                )
            )
            artifact_text = ",".join(str(path) for path in artifact_paths if path.exists())
            log(f"validation_artifacts epoch={epoch + 1} files={artifact_text}")
            if summary["dice_mean"] > best_dice:
                improved = True
                best_dice = summary["dice_mean"]
                no_improvement = 0
            else:
                no_improvement += 1

            if no_improvement >= int(training_config["early_stopping_evaluations"]):
                log("early stopping triggered")
                early_stopped = True

        checkpoint_state = build_checkpoint_state(
            epoch,
            model_raw,
            optimizer,
            scaler,
            lr_scheduler,
            train_generator,
            best_dice,
            config,
            dataset_config,
            config_fingerprint,
            dataset_fingerprint,
            history,
            device,
        )
        torch.save(checkpoint_state, checkpoint_dir / "latest.pth")
        log(f"checkpoint_saved epoch={epoch + 1} path={checkpoint_dir / 'latest.pth'}")
        if improved:
            torch.save(checkpoint_state, checkpoint_dir / "best.pth")
            log(f"new best.pth saved with dice={best_dice:.4f}")
        if (epoch + 1) % int(training_config["snapshot_every_epochs"]) == 0:
            torch.save(checkpoint_state, checkpoint_dir / f"epoch_{epoch + 1:03d}.pth")

        if early_stopped:
            break

    save_json(
        results_dir / "training_complete.json",
        {
            "status": "complete",
            "epoch": last_completed_epoch,
            "best_dice": float(best_dice),
            "config_hash": config_fingerprint,
            "dataset_config_hash": dataset_fingerprint,
            "early_stopped": early_stopped,
        },
    )
    log(f"finished best_dice={best_dice:.4f}")
    log(f"results={results_dir}")
    log(f"checkpoints={checkpoint_dir}")


if __name__ == "__main__":
    main()
