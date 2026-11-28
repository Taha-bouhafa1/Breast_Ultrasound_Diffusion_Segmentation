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
from diffusion.sampler import DDIMSampler
from metrics.segmentation import compute_metrics
from metrics.uncertainty import (
    compute_uncertainty,
    mutual_information,
    print_probability_statistics,
)
from models.conditional_ddpm.diffusion_cam import compute_tumor_grad_cam
from models.conditional_ddpm.unet import build_conditional_unet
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

    dataset_config["image_size"] = [128, 128]
    config["model"]["attention_resolutions"] = [16, 8]
    config["diffusion"]["ddim_steps"] = 20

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

    images = torch.stack([train_dataset[index]["image"] for index in range(2)]).to(device)
    masks = torch.stack([train_dataset[index]["mask"] for index in range(2)]).to(device)
    assert images.shape == (2, 1, 128, 128)
    assert masks.shape == (2, 1, 128, 128)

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

    sampler = DDIMSampler(
        model,
        scheduler,
        num_steps=int(config["diffusion"]["ddim_steps"]),
        eta=float(config["diffusion"]["ddim_eta"]),
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(int(config["seed"]))
    final_prediction, captured = sampler.sample(images, generator=generator, capture=True)
    for timestep in (750, 500, 250):
        if timestep not in captured:
            raise RuntimeError(f"missing captured timestep {timestep}")
    print(
        f"ddim_ok shape={tuple(final_prediction.shape)} captured={sorted(captured)}",
        flush=True,
    )

    tumor_indices = [index for index in range(images.shape[0]) if float(masks[index].max()) > 0.5]
    if not tumor_indices:
        raise RuntimeError("Preflight needs at least one tumor mask for Grad-CAM.")
    example_index = tumor_indices[0]

    cam = compute_tumor_grad_cam(
        model,
        scheduler,
        images[example_index : example_index + 1],
        250,
        int(config["seed"]) + 4242,
        x_t=captured[250]["x_t"][example_index : example_index + 1],
    )
    assert cam.shape == (1, 1, 128, 128)
    print(f"grad_cam_ok shape={tuple(cam.shape)}", flush=True)

    samples = []
    for index in range(5):
        sample_generator = torch.Generator(device=device)
        sample_generator.manual_seed(1000 + index)
        sample, _ = sampler.sample(images, generator=sample_generator, capture=False)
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
        f"uncertainty_ok entropy={float(entropy.mean()):.6f} "
        f"variance={float(variance.mean()):.6f} dice={metrics['dice']:.6f}",
        flush=True,
    )

    output_dir = project_root / "results" / "preflight"
    output = output_dir / "preflight_validation.png"
    save_validation_figure(
        images[example_index].cpu(),
        masks[example_index].cpu(),
        example_samples,
        mean_probability,
        entropy,
        information,
        variance,
        output,
    )
    save_explainability_figure(
        images[example_index].cpu(),
        cam[0, 0],
        output_dir / "preflight_explainability.png",
    )
    print(f"PREFLIGHT OK figure={output}", flush=True)


if __name__ == "__main__":
    main()
