from __future__ import annotations

import argparse
import csv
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
from models.conditional_ddpm.diffusion_cam import compute_tumor_grad_cam
from models.conditional_ddpm.unet import build_conditional_unet
from utils.plotting import save_loss_plot
from utils.visualization import (
    save_explainability_figure,
    save_training_figure,
    save_validation_figure,
)


def log(message):
    print(message, flush=True)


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


def build_lr_scheduler(optimizer, epochs, warmup_epochs):
    def multiplier(epoch):
        warmup = max(1, int(warmup_epochs))
        if epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = float(epoch - warmup) / float(max(1, int(epochs) - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def sample_masks(sampler, conditions, k, seed, capture=False):
    per_image = []
    captured_parts = {timestep: [] for timestep in sampler.capture_timesteps}
    for image_index in range(conditions.shape[0]):
        image_samples = []
        for sample_index in range(int(k)):
            generator = torch.Generator(device=conditions.device)
            generator.manual_seed(int(seed) + image_index * 1000003 + int(sample_index))
            prediction, current = sampler.sample(
                conditions[image_index : image_index + 1],
                generator=generator,
                capture=capture,
            )
            image_samples.append(prediction[0])
            if capture and sample_index == 0:
                for timestep, value in current.items():
                    captured_parts[timestep].append(
                        {key: item[0] for key, item in value.items()}
                    )
        per_image.append(torch.stack(image_samples, dim=0))
    captured = {
        timestep: {
            key: torch.stack([value[key] for value in values], dim=0)
            for key in values[0]
        }
        for timestep, values in captured_parts.items()
        if values
    }
    return torch.stack(per_image, dim=1), captured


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
def compute_validation_noise_mse(model_raw, scheduler, val_loader, device, amp_enabled, max_batches=1):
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
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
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
        f"k={k} ddim_steps={int(config['diffusion']['ddim_steps'])}"
    )

    conditions, masks, paths, classes = collect_loader(val_loader, device)
    eval_batch_size = max(1, int(training_config["eval_batch_size"]))
    sample_parts = [[] for _ in range(k)]
    for start in range(0, conditions.shape[0], eval_batch_size):
        sample_batch, _ = sample_masks(
            sampler,
            conditions[start : start + eval_batch_size],
            k=k,
            seed=seed + 1000,
            capture=False,
        )
        for sample_index in range(k):
            sample_parts[sample_index].append(sample_batch[sample_index].cpu())
        if device.type == "cuda":
            torch.cuda.empty_cache()
    samples = [torch.cat(parts, dim=0) for parts in sample_parts]
    cpu_samples = [sample.cpu() for sample in samples]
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
                cpu_samples[0][index, 0].numpy().astype(np.float32)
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
        cam_saved = False
        for index in range(figure_count):
            figure_samples = [
                samples[sample_index][index, 0].cpu() for sample_index in range(k)
            ]
            print_probability_statistics(
                figure_samples,
                masks[index].cpu(),
                prefix=f"validation_epoch_{epoch:03d}_example_{index + 1:02d}",
            )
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
            )
            if not cam_saved:
                try:
                    cam = compute_tumor_grad_cam(
                        model_raw,
                        scheduler,
                        conditions[index : index + 1],
                        250,
                        seed + 40000 + epoch * 1000 + index,
                    )
                except RuntimeError as error:
                    log(f"grad_cam_skipped epoch={epoch + 1} reason={error}")
                else:
                    save_explainability_figure(
                        conditions[index].cpu(),
                        cam[0, 0],
                        results_dir
                        / "figures"
                        / f"explainability_epoch_{epoch:03d}_example_{index + 1:02d}.png",
                    )
                    cam_saved = True

        train_conditions, train_masks, _, _ = collect_loader(train_example_loader, device)
        final_prediction, captured = sample_masks(
            sampler,
            train_conditions,
            k=1,
            seed=seed + 2000,
            capture=True,
        )
        for timestep in (750, 500, 250):
            if timestep not in captured:
                raise RuntimeError(f"DDIM schedule did not capture t={timestep}")

        figure_rows = []
        for index in range(train_conditions.shape[0]):
            figure_rows.append(
                {
                    "image": train_conditions[index].cpu(),
                    "mask": train_masks[index].cpu(),
                    "steps": {
                        timestep: {"x0": captured[timestep]["x0"][index].cpu()}
                        for timestep in (750, 500, 250)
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
    dataset_config["image_size"] = [128, 128]
    config["model"]["attention_resolutions"] = [16, 8]
    config["diffusion"]["ddim_steps"] = 20
    config["training"]["epochs"] = 1
    config["training"]["validation_frequency"] = 1
    config["training"]["validation_subset_size"] = 4
    config["training"]["validation_figure_examples"] = 2
    config["training"]["validation_figure_groups"] = 1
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
    save_json(results_dir / "config.json", config)
    save_json(results_dir / "dataset_config.json", dataset_config)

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
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=int(training_config["eval_batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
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
        num_steps=int(diffusion_config["ddim_steps"]),
        eta=float(diffusion_config["ddim_eta"]),
    )

    optimizer = torch.optim.AdamW(
        model_raw.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    lr_scheduler = build_lr_scheduler(
        optimizer,
        int(training_config["epochs"]),
        int(training_config["warmup_epochs"]),
    )
    amp_enabled = bool(training_config["amp"]) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    criterion = nn.MSELoss()

    start_epoch = 0
    best_dice = -1.0
    resume_path = args.resume
    if args.resume_latest and not resume_path:
        candidate = checkpoint_dir / "latest.pth"
        if candidate.exists():
            resume_path = str(candidate)
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device)
        model_raw.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_dice = float(checkpoint.get("best_dice", -1.0))
        best_checkpoint = checkpoint_dir / "best.pth"
        if best_checkpoint.exists():
            best_state = torch.load(best_checkpoint, map_location="cpu")
            best_dice = float(best_state.get("best_dice", best_dice))
        log(f"resumed from {resume_path} at epoch {start_epoch} best_dice={best_dice:.4f}")

    history_path = results_dir / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    accumulation = max(1, int(training_config["gradient_accumulation_steps"]))
    epochs = int(training_config["epochs"])
    validation_frequency = max(1, int(training_config["validation_frequency"]))
    full_uncertainty_epochs = {
        int(value) for value in training_config.get("full_uncertainty_epochs", [10])
    }
    no_improvement = 0

    log("starting training")
    for epoch in range(start_epoch, epochs):
        model.train()
        progress = tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{epochs}",
            leave=False,
            dynamic_ncols=True,
            file=sys.stdout,
        )
        running_loss = 0.0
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
            running_loss += float(loss.detach())
            micro_batches += 1

            if micro_batches % accumulation == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % int(training_config["log_every_steps"]) == 0:
                    progress.set_postfix(
                        loss=f"{running_loss / max(1, micro_batches):.4f}",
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
        mean_loss = running_loss / max(1, micro_batches)
        validation_noise_mse = compute_validation_noise_mse(
            model_raw,
            scheduler,
            val_loader,
            device,
            amp_enabled,
            max_batches=training_config["validation_noise_batches"],
        )
        log(
            f"epoch {epoch + 1}/{epochs} "
            f"train_mse={mean_loss:.6f} "
            f"val_mse={validation_noise_mse:.6f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        checkpoint_state = {
            "epoch": epoch,
            "model": model_raw.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "best_dice": best_dice,
            "config": config,
            "dataset_config": dataset_config,
        }
        torch.save(checkpoint_state, checkpoint_dir / "latest.pth")
        log(f"checkpoint_saved epoch={epoch + 1} path={checkpoint_dir / 'latest.pth'}")
        (results_dir / "heartbeat.txt").write_text(
            f"epoch={epoch + 1} time={time.time()}\n"
        )

        should_validate = (epoch + 1) % validation_frequency == 0 or epoch + 1 == epochs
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
                best_dice = summary["dice_mean"]
                no_improvement = 0
                checkpoint_state["best_dice"] = best_dice
                torch.save(checkpoint_state, checkpoint_dir / "best.pth")
                log(f"new best.pth saved with dice={best_dice:.4f}")
            else:
                no_improvement += 1

            if no_improvement >= int(training_config["early_stopping_evaluations"]):
                log("early stopping triggered")
                break

        if (epoch + 1) % int(training_config["snapshot_every_epochs"]) == 0:
            torch.save(checkpoint_state, checkpoint_dir / f"epoch_{epoch + 1:03d}.pth")

    log(f"finished best_dice={best_dice:.4f}")
    log(f"results={results_dir}")
    log(f"checkpoints={checkpoint_dir}")


if __name__ == "__main__":
    main()
