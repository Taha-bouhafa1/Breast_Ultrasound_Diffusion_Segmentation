from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT_FOR_IMPORTS = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT_FOR_IMPORTS not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_FOR_IMPORTS)

from datasets.busi_dataset import build_datasets
from diffusion.noise_scheduler import NoiseScheduler
from diffusion.sampler import DDIMSampler, DDPMSampler
from metrics.segmentation import compute_metrics
from metrics.uncertainty import (
    compute_uncertainty,
    mutual_information,
    print_probability_statistics,
)
from models.conditional_ddpm.diffusion_cam import compute_tumor_grad_cam
from models.conditional_ddpm.unet import build_conditional_unet
from training.train_conditional_ddpm import (
    capture_steps,
    diffusion_steps,
    validation_steps,
)
from utils.visualization import save_explainability_figure, save_validation_figure


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def require(path, description):
    if not Path(path).exists():
        raise FileNotFoundError(f"{description} missing: {path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="configs/conditional_ddpm.yaml")
    parser.add_argument("--data-root", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    data_root = Path(args.data_root).resolve() if args.data_root else project_root

    config = load_yaml(project_root / args.config)
    dataset_config = load_yaml(project_root / config["dataset_config"])

    require(project_root / args.config, "config")
    require(project_root / config["dataset_config"], "dataset config")
    require(data_root / dataset_config["split_file"], "split file")
    if dataset_config.get("ambiguous_resolution"):
        require(data_root / dataset_config["ambiguous_resolution"], "ambiguous map")
    for folder in ("benign", "malignant", "normal"):
        require(data_root / "data" / "raw" / "BUSI" / folder, f"BUSI {folder}")

    dataset_config["image_size"] = [64, 64]
    config["model"]["attention_resolutions"] = [16, 8]
    config["model"]["rsu_depths"] = [3, 2, 2, 2, 2]
    config["diffusion"]["ddpm_steps"] = 20
    config["diffusion"]["ddim_steps"] = 20
    config["diffusion"]["validation_steps"] = 20

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    train_dataset, val_dataset, test_dataset = build_datasets(
        data_root,
        dataset_config,
        seed=int(config["seed"]),
        validation_subset=4,
    )
    print(
        f"datasets train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)}",
        flush=True,
    )

    
    tumor_indices = []
    for index in range(len(train_dataset)):
        mask = train_dataset[index]["mask"]
        if float(mask.max()) > 0.5:
            tumor_indices.append(index)
        if len(tumor_indices) >= 2:
            break

    if len(tumor_indices) >= 2:
        images = torch.stack([train_dataset[index]["image"] for index in tumor_indices]).to(device)
        masks = torch.stack([train_dataset[index]["mask"] for index in tumor_indices]).to(device)
    else:
        
        images = torch.stack([train_dataset[index]["image"] for index in range(2)]).to(device)
        masks = torch.stack([train_dataset[index]["mask"] for index in range(2)]).to(device)
    assert images.shape == (2, 1, 64, 64)
    assert masks.shape == (2, 1, 64, 64)

    model = build_conditional_unet(config, 128).to(device)
    scheduler = NoiseScheduler(
        num_timesteps=int(config["diffusion"]["timesteps"]),
        schedule=config["diffusion"]["noise_schedule"],
    )
    timesteps = scheduler.sample_timesteps(images.shape[0], device)
    noise = torch.randn_like(masks)
    noisy_masks = scheduler.q_sample(masks, timesteps, noise)
    predicted_noise = model(noisy_masks, images, timesteps)
    loss = ((predicted_noise - noise) ** 2).mean()
    loss.backward()
    print(f"forward_backward_ok loss={float(loss.detach()):.6f}", flush=True)

    ddpm_sampler = DDPMSampler(
        model,
        scheduler,
        num_steps=diffusion_steps(config),
        capture_timesteps=config["diffusion"].get("capture_timesteps", (0.75, 0.5, 0.25)),
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(int(config["seed"]))
    ddpm_prediction, captured = ddpm_sampler.sample(
        images,
        generator=generator,
        capture=True,
    )
    scheduled_steps = capture_steps(config)
    for timestep in scheduled_steps:
        if timestep not in captured:
            raise RuntimeError(f"missing captured timestep {timestep}")
    print(
        f"sampler_ok name={type(ddpm_sampler).__name__} "
        f"steps={ddpm_sampler.num_steps} "
        f"shape={tuple(ddpm_prediction.shape)} captured={sorted(captured)}",
        flush=True,
    )

    ddim_sampler = DDIMSampler(
        model,
        scheduler,
        num_steps=validation_steps(config),
        capture_timesteps=config["diffusion"].get("capture_timesteps", (0.75, 0.5, 0.25)),
    )
    ddim_generator = torch.Generator(device=device)
    ddim_generator.manual_seed(int(config["seed"]) + 1)
    ddim_prediction, ddim_captured = ddim_sampler.sample(
        images,
        generator=ddim_generator,
        capture=True,
    )
    for timestep in scheduled_steps:
        if timestep not in ddim_captured:
            raise RuntimeError(f"missing captured timestep {timestep}")
    print(
        f"sampler_ok name={type(ddim_sampler).__name__} "
        f"steps={ddim_sampler.num_steps} "
        f"shape={tuple(ddim_prediction.shape)} captured={sorted(ddim_captured)}",
        flush=True,
    )

    cam = None
    tumor_indices = [index for index in range(images.shape[0]) if float(masks[index].max()) > 0.5]
    if tumor_indices:
        example_index = tumor_indices[0]

        cam_timestep = (
            scheduled_steps[len(scheduled_steps) // 2]
            if scheduled_steps
            else int(config["diffusion"]["timesteps"]) // 2
        )
        cam = compute_tumor_grad_cam(
            model,
            scheduler,
            images[example_index : example_index + 1],
            cam_timestep,
            int(config["seed"]) + 4242,
            x_t=captured[cam_timestep]["x_t"][example_index : example_index + 1],
        )
        assert cam.shape == (1, 1, 64, 64)
        print(f"grad_cam_ok shape={tuple(cam.shape)}", flush=True)
    else:
        print("grad_cam_skipped no_tumor_images_in_preflight", flush=True)
        example_index = 0

    samples = []
    for index in range(10):
        sample_generator = torch.Generator(device=device)
        sample_generator.manual_seed(1000 + index)
        sample, _ = ddim_sampler.sample(
            images,
            generator=sample_generator,
            capture=False,
        )
        samples.append(sample[example_index].cpu())
    example_samples = [sample[0] for sample in samples]
    mean_probability, entropy, variance = compute_uncertainty(example_samples)
    information = mutual_information(example_samples)
    print_probability_statistics(
        example_samples,
        masks[example_index].cpu(),
        prefix=f"preflight_example_{example_index}",
    )
    metrics = compute_metrics(mean_probability, masks[example_index].cpu(), threshold=0.5)
    print(
        f"uncertainty_ok sampler={type(ddim_sampler).__name__} "
        f"entropy={float(entropy.mean()):.6f} "
        f"variance={float(variance.mean()):.6f} dice={metrics['dice']:.6f}",
        flush=True,
    )

    output_dir = project_root / "results" / "preflight"
    output = output_dir / "preflight_validation.png"
    cam_array = cam[0, 0] if cam is not None else torch.zeros(1, 1, 64, 64)[0, 0]
    save_validation_figure(
        images[example_index].cpu(),
        masks[example_index].cpu(),
        example_samples,
        mean_probability,
        entropy,
        information,
        variance,
        output,
        cam_array,
    )
    save_explainability_figure(
        images[example_index].cpu(),
        cam_array,
        output_dir / "preflight_explainability.png",
    )
    print(f"PREFLIGHT OK figure={output}", flush=True)


if __name__ == "__main__":
    main()
