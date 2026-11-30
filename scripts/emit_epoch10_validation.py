from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT_FOR_IMPORTS = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT_FOR_IMPORTS not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_FOR_IMPORTS)

from datasets.busi_dataset import build_datasets
from diffusion.noise_scheduler import NoiseScheduler
from diffusion.sampler import DDIMSampler
from models.conditional_ddpm.unet import build_conditional_unet
from training.train_conditional_ddpm import (
    load_yaml,
    run_validation,
    save_json,
    set_seed,
    validation_steps,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="configs/conditional_ddpm.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    data_root = Path(args.data_root).resolve() if args.data_root else project_root
    config = load_yaml(project_root / args.config)
    dataset_config = load_yaml(project_root / config["dataset_config"])
    seed = int(config["seed"])
    set_seed(seed)

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else project_root / "results" / "ddpm_epoch10"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        Path(args.checkpoint).resolve()
        if args.checkpoint
        else project_root / config["checkpoint"]["dir"] / "latest.pth"
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    print(f"checkpoint={checkpoint_path}", flush=True)

    training_config = config["training"]
    replay_validation_subset = int(training_config["validation_subset_size"])
    print(f"replay_validation_subset={replay_validation_subset}", flush=True)
    train_dataset, val_dataset, _ = build_datasets(
        data_root,
        dataset_config,
        seed=seed,
        validation_subset=replay_validation_subset,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=int(training_config["eval_batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    example_count = int(training_config["validation_figure_examples"]) * int(
        training_config["validation_figure_groups"]
    )
    example_count = min(example_count, len(train_dataset))
    train_example_dataset = torch.utils.data.Subset(train_dataset, list(range(example_count)))
    train_example_loader = torch.utils.data.DataLoader(
        train_example_dataset,
        batch_size=max(1, example_count),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    model = build_conditional_unet(config, int(dataset_config["image_size"][0])).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"checkpoint_epoch={int(checkpoint.get('epoch', -1)) + 1}", flush=True)

    scheduler = NoiseScheduler(
        num_timesteps=int(config["diffusion"]["timesteps"]),
        schedule=config["diffusion"]["noise_schedule"],
    )
    sampler = DDIMSampler(
        model,
        scheduler,
        num_steps=validation_steps(config),
        capture_timesteps=config["diffusion"].get("capture_timesteps", (0.75, 0.5, 0.25)),
    )
    print(
        f"sampler={type(sampler).__name__} steps={sampler.num_steps}",
        flush=True,
    )

    summary, _ = run_validation(
        model,
        scheduler,
        sampler,
        val_loader,
        train_example_loader,
        config,
        config["uncertainty"],
        device,
        10,
        output_dir,
        seed,
        full_uncertainty=True,
    )
    save_json(output_dir / "validation_summary.json", summary)

    artifact_paths = [
        output_dir / "validation_metrics.csv",
        output_dir / "validation_summary.json",
    ]
    artifact_paths.extend(sorted(figures_dir.glob("validation_epoch_010_*.png")))
    artifact_paths.extend(sorted(figures_dir.glob("training_epoch_010_*.png")))
    artifact_text = ",".join(str(path) for path in artifact_paths if path.exists())
    print(f"validation_artifacts epoch=10 files={artifact_text}", flush=True)
    print(f"FINISHED epoch10_validation={output_dir}", flush=True)


if __name__ == "__main__":
    main()
