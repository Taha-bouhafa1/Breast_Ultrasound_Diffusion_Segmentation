from __future__ import annotations

import argparse
import csv
import inspect
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image

PROJECT_ROOT_FOR_IMPORTS = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT_FOR_IMPORTS not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_FOR_IMPORTS)

from datasets.busi_dataset import BUSIDataset
from diffusion.noise_scheduler import NoiseScheduler
from models.conditional_ddpm.unet import ConditionalUNet

try:
    from diffusion.sampler import DDPMSampler
except ImportError:
    DDPMSampler = None


def log(message):
    print(message, flush=True)


def set_seed(seed):
    value = int(seed)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def resolve_path(root, value):
    if value is None:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def nested_lookup(config, keys, default=None):
    if isinstance(keys, str):
        keys = (keys,)
    current = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def lookup(config, keys, default=None):
    if isinstance(keys, str):
        keys = (keys,)
    for key in keys:
        if isinstance(config, dict) and key in config:
            return config[key]
        for section in ("diffusion", "filter", "generation", "sampler", "paths", "train"):
            value = nested_lookup(config, (section, key), None)
            if value is not None:
                return value
    return default


def extract_at(values, timesteps, reference):
    values = values.to(device=reference.device, dtype=reference.dtype)
    return values[timesteps].reshape(-1, *([1] * (reference.dim() - 1)))


def signature_related_error(error):
    message = str(error).lower()
    return any(
        token in message
        for token in ("condition", "nonetype", "positional argument", "argument")
    )


class JointModel(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, x, condition=None, timesteps=None):
        if timesteps is None:
            timesteps = condition
            condition = None
        condition = None
        if condition is None:
            try:
                return self.network(x, None, timesteps)
            except TypeError as error:
                if not signature_related_error(error):
                    raise
                try:
                    return self.network(x, timesteps)
                except TypeError:
                    condition = x.new_zeros((x.shape[0], 0, x.shape[-2], x.shape[-1]))
        return self.network(x, condition, timesteps)


class FallbackDDPMSampler:
    def __init__(self, model, scheduler, num_steps=None):
        self.model = model
        self.scheduler = scheduler
        total = int(scheduler.num_timesteps)
        requested = int(num_steps or total)
        self.num_steps = max(1, min(requested, total))

    def _sequence(self):
        total = int(self.scheduler.num_timesteps)
        if self.num_steps >= total:
            return list(range(total, -1, -1))
        ratio = max(1, total // self.num_steps)
        sequence = list(range(total, -1, -ratio))
        if sequence[-1] != 0:
            sequence.append(0)
        return sorted(set(sequence), reverse=True)

    def _step(self, x, timesteps, previous, noise, generator):
        scheduler = self.scheduler
        previous_timesteps = torch.full_like(timesteps, int(previous))
        if hasattr(scheduler, "ddpm_step"):
            return scheduler.ddpm_step(
                x,
                timesteps,
                noise,
                generator=generator,
                previous_timesteps=previous_timesteps,
            )
        alpha_bar = extract_at(scheduler.alphas_cumprod, timesteps, x)
        alpha_bar_prev = extract_at(
            scheduler.alphas_cumprod_prev, previous_timesteps, x
        )
        alpha = extract_at(scheduler.alphas, timesteps, x)
        beta = extract_at(scheduler.betas, timesteps, x)
        x0 = (
            x - torch.sqrt((1.0 - alpha_bar).clamp_min(0.0)) * noise
        ) / torch.sqrt(alpha_bar.clamp_min(1.0e-12))
        if int(previous) <= 0:
            return x0.clamp(-1.0, 1.0)
        denominator = (1.0 - alpha_bar).clamp_min(1.0e-12)
        variance = extract_at(scheduler.posterior_variance, timesteps, x).clamp_min(0.0)
        random = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        mean = torch.sqrt(alpha_bar_prev) * beta / denominator * x0
        mean = mean + torch.sqrt(alpha) * (1.0 - alpha_bar_prev) / denominator * x
        return mean + torch.sqrt(variance) * random

    @torch.no_grad()
    def sample(self, condition=None, shape=None, generator=None):
        if shape is None:
            raise ValueError("shape is required")
        device = next(self.model.parameters()).device
        x = torch.randn(tuple(shape), device=device, generator=generator)
        sequence = self._sequence()
        batch_size = int(shape[0])
        for index in range(len(sequence) - 1):
            current = int(sequence[index])
            previous = int(sequence[index + 1])
            timesteps = torch.full(
                (batch_size,), current, device=device, dtype=torch.long
            )
            predicted_noise = self.model(x, None, timesteps)
            x = self._step(x, timesteps, previous, predicted_noise, generator)
        return x


def build_sampler(config, model, scheduler, steps):
    if DDPMSampler is not None:
        try:
            parameters = inspect.signature(DDPMSampler.__init__).parameters
        except (TypeError, ValueError):
            parameters = {}
        has_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        kwargs = {}
        for key in ("num_steps", "steps", "ddpm_steps", "sample_steps"):
            if key in parameters or has_kwargs:
                kwargs[key] = int(steps)
                break
        for key in ("eta", "ddim_eta"):
            if key in parameters:
                kwargs[key] = float(lookup(config, ("eta", "ddim_eta"), 0.0))
                break
        if "capture_timesteps" in parameters or has_kwargs:
            kwargs["capture_timesteps"] = ()
        if "clamp_output" in parameters or has_kwargs:
            kwargs["clamp_output"] = False
        return DDPMSampler(model, scheduler, **kwargs)
    return FallbackDDPMSampler(model, scheduler, num_steps=steps)


def call_sampler(sampler, shape, generator):
    try:
        result = sampler.sample(
            condition=None,
            shape=shape,
            generator=generator,
            clamp=False,
        )
    except TypeError:
        try:
            result = sampler.sample(condition=None, shape=shape, generator=generator)
        except TypeError as error:
            message = str(error).lower()
            if "generator" not in message and "unexpected keyword" not in message:
                raise
            result = sampler.sample(condition=None, shape=shape)
    return result


def unwrap_sample(result):
    if isinstance(result, (tuple, list)):
        return result[0]
    if isinstance(result, dict):
        for key in ("sample", "samples", "images", "x0", "prediction"):
            if key in result:
                return result[key]
    return result


def build_network(config, height, width, timesteps):
    model_config = config.get("model", {})
    channels = int(lookup(config, ("channels", "in_channels", "out_channels"), 2))
    parameters = inspect.signature(ConditionalUNet.__init__).parameters
    kwargs = {
        "in_channels": channels,
        "out_channels": channels,
        "base_channels": int(model_config.get("base_channels", 64)),
        "channel_mults": tuple(
            int(value) for value in model_config.get("channel_mults", [1, 2, 4, 8, 8])
        ),
        "attention_resolutions": tuple(
            int(value) for value in model_config.get("attention_resolutions", [64])
        ),
        "dropout": float(model_config.get("dropout", 0.0)),
        "image_size": height,
    }
    block_count = int(
        model_config.get("num_rsu_blocks_per_level", model_config.get("num_res_blocks", 2))
    )
    if "num_rsu_blocks_per_level" in parameters:
        kwargs["num_rsu_blocks_per_level"] = block_count
    elif "num_res_blocks" in parameters:
        kwargs["num_res_blocks"] = block_count
    optional = {
        "rsu_depths": ((7, 6, 5, 4, 3), lambda value: tuple(int(item) for item in value)),
        "use_batchnorm": (True, bool),
        "num_attention_heads": (1, int),
        "condition_channels": (0, int),
        "num_timesteps": (int(timesteps), int),
    }
    for key, (default, convert) in optional.items():
        if key in parameters:
            kwargs[key] = convert(model_config.get(key, default))
    return ConditionalUNet(**kwargs)


def build_scheduler(config, timesteps):
    return NoiseScheduler(
        num_timesteps=int(timesteps),
        schedule=str(lookup(config, ("beta_schedule", "noise_schedule", "schedule"), "linear")),
        beta_start=float(lookup(config, ("beta_start",), 1.0e-4)),
        beta_end=float(lookup(config, ("beta_end",), 2.0e-2)),
    )


def normalize_targets(images, masks, sample_range):
    if str(sample_range).lower() == "zero_one":
        return images * 0.5 + 0.5, masks
    return images, masks * 2.0 - 1.0


def train_model(
    config,
    model,
    scheduler,
    checkpoint_path,
    project_root,
    device,
    seed,
    height,
    width,
    sample_range,
):
    train_config = config.get("train", {})
    if not bool(train_config.get("enabled", False)):
        return False
    if checkpoint_path is None:
        raise ValueError("train.enabled requires a checkpoint path")
    dataset_config_path = resolve_path(
        project_root, train_config.get("dataset_config", "configs/dataset.yaml")
    )
    dataset_config = load_yaml(dataset_config_path)
    dataset_config["image_size"] = [height, width]
    data_root = resolve_path(project_root, train_config.get("data_root", "."))
    dataset = BUSIDataset(
        data_root,
        dataset_config,
        str(train_config.get("split", "train")),
        augment=True,
        include_normals=bool(train_config.get("include_normals", False)),
        seed=seed,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=max(1, int(train_config.get("batch_size", 4))),
        shuffle=True,
        num_workers=max(0, int(train_config.get("num_workers", 0))),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    optimizer = torch.optim.Adam(
        model.network.parameters(),
        lr=float(train_config.get("learning_rate", 2.5e-5)),
        weight_decay=float(train_config.get("weight_decay", 0.0)),
    )
    accumulation = max(1, int(train_config.get("gradient_accumulation_steps", 1)))
    epochs = max(1, int(train_config.get("epochs", 1)))
    log_every = max(1, int(train_config.get("log_every_steps", 10)))
    amp_enabled = bool(train_config.get("amp", False)) and device.type == "cuda"
    step = 0
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_batches = 0
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            images, masks = normalize_targets(images, masks, sample_range)
            x0 = torch.cat([images, masks], dim=1)
            timesteps = scheduler.sample_timesteps(x0.shape[0], device)
            noise = torch.randn_like(x0)
            x_t = scheduler.q_sample(x0, timesteps, noise)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                predicted_noise = model(x_t, None, timesteps)
                loss = F.mse_loss(predicted_noise.float(), noise)
            (loss / accumulation).backward()
            running_loss += float(loss.detach())
            micro_batches += 1
            if micro_batches % accumulation == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % log_every == 0:
                    log(
                        f"train epoch={epoch + 1}/{epochs} step={step} "
                        f"loss={running_loss / max(1, micro_batches):.6f}"
                    )
        if micro_batches % accumulation != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        log(
            f"train epoch={epoch + 1}/{epochs} "
            f"loss={running_loss / max(1, micro_batches):.6f}"
        )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.network.state_dict(),
            "config": config,
            "epoch": epochs,
            "seed": seed,
        },
        checkpoint_path,
    )
    log(f"checkpoint_saved path={checkpoint_path}")
    return True


def load_checkpoint(checkpoint_path, model):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = None
    if isinstance(payload, dict):
        for key in ("model", "state_dict", "network", "ema", "weights"):
            value = payload.get(key)
            if isinstance(value, dict):
                state = value
                break
        if state is None:
            tensors = {key: value for key, value in payload.items() if torch.is_tensor(value)}
            if tensors and len(tensors) == len(payload):
                state = tensors
    if state is None:
        raise RuntimeError(f"no model state found in {checkpoint_path}")
    cleaned = {}
    for key, value in state.items():
        name = key
        if name.startswith("module."):
            name = name[len("module.") :]
        if name.startswith("network."):
            name = name[len("network.") :]
        cleaned[name] = value
    model.network.load_state_dict(cleaned)


def decode_samples(samples, config):
    sample_range = str(lookup(config, ("sample_range", "output_range"), "minus_one_one")).lower()
    image = samples[:, 0:1].float()
    mask = samples[:, 1:2].float()
    if sample_range == "auto":
        low = float(image.min())
        high = float(image.max())
        sample_range = "minus_one_one" if low < -0.25 or high > 1.25 else "zero_one"
    if sample_range == "minus_one_one":
        image = image * 0.5 + 0.5
        mask = mask * 0.5 + 0.5
    image = image.clamp(0.0, 1.0)
    mask = mask.clamp(0.0, 1.0)
    threshold = float(lookup(config, ("mask_threshold", "threshold"), 0.5))
    binary = (mask >= threshold).float()
    image_array = image[:, 0].mul(255.0).round().to(torch.uint8).cpu().numpy()
    mask_array = binary[:, 0].mul(255.0).to(torch.uint8).cpu().numpy()
    return image_array, mask_array


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(directory):
    if directory is None or not Path(directory).is_dir():
        raise FileNotFoundError(f"reference directory not found: {directory}")
    paths = sorted(
        path for path in Path(directory).rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"no reference images found in {directory}")
    return paths


def select_references(paths, limit):
    limit = max(1, int(limit))
    if len(paths) <= limit:
        return paths
    indices = np.linspace(0, len(paths) - 1, limit).astype(np.int64)
    return [paths[int(index)] for index in indices]


def build_open_clip(config, device):
    import open_clip

    filter_config = config.get("filter", {})
    model_name = str(filter_config.get("clip_model", "ViT-B-32"))
    pretrained = filter_config.get("clip_pretrained", "laion2b_s34b_b79k")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(device)
    model.eval()

    def encode(images):
        tensors = torch.stack([preprocess(image.convert("RGB")) for image in images])
        tensors = tensors.to(device)
        with torch.no_grad():
            features = model.encode_image(tensors)
        return F.normalize(features.float(), dim=-1)

    return encode


def build_transformers_clip(config, device):
    from transformers import CLIPModel, CLIPProcessor

    model_name = str(config.get("filter", {}).get("hf_model", "openai/clip-vit-base-patch32"))
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()

    def encode(images):
        inputs = processor(
            images=[image.convert("RGB") for image in images],
            return_tensors="pt",
            padding=True,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            features = model.get_image_features(**inputs)
        return F.normalize(features.float(), dim=-1)

    return encode


def build_openai_clip(config, device):
    import clip

    model_name = str(config.get("filter", {}).get("openai_clip_model", "ViT-B/32"))
    model, preprocess = clip.load(model_name, device=device)
    model.eval()

    def encode(images):
        tensors = torch.stack([preprocess(image.convert("RGB")) for image in images])
        tensors = tensors.to(device)
        with torch.no_grad():
            features = model.encode_image(tensors)
        return F.normalize(features.float(), dim=-1)

    return encode


def encode_features(encode, images, batch_size):
    parts = []
    for start in range(0, len(images), batch_size):
        features = encode(images[start : start + batch_size])
        parts.append(features.detach().cpu())
    return torch.cat(parts, dim=0)


def clip_similarity(encode, generated, references, batch_size):
    reference_features = encode_features(encode, references, batch_size)
    generated_features = encode_features(encode, generated, batch_size)
    matrix = torch.matmul(generated_features, reference_features.transpose(0, 1))
    return matrix.max(dim=1).values.numpy().astype(np.float32)


def grayscale_vector(image, size):
    thumbnail = image.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(thumbnail, dtype=np.float32) / 255.0
    array = array - array.mean()
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 0.0 else array


def grayscale_similarity(generated, references, size):
    from sklearn.metrics.pairwise import cosine_similarity

    size = max(1, int(size))
    reference_vectors = np.stack([grayscale_vector(image, size) for image in references])
    generated_vectors = np.stack([grayscale_vector(image, size) for image in generated])
    matrix = cosine_similarity(generated_vectors, reference_vectors)
    return matrix.max(axis=1).astype(np.float32)


def compute_similarities(config, device, generated, references):
    filter_config = config.get("filter", {})
    backend = str(filter_config.get("backend", "auto")).lower()
    batch_size = max(1, int(filter_config.get("batch_size", 32)))
    attempts = []
    if backend in ("auto", "open_clip"):
        attempts.append(("open_clip", build_open_clip))
    if backend in ("auto", "transformers", "hf"):
        attempts.append(("transformers", build_transformers_clip))
    if backend in ("auto", "clip", "openai_clip"):
        attempts.append(("clip", build_openai_clip))
    for name, builder in attempts:
        try:
            encode = builder(config, device)
            scores = clip_similarity(encode, generated, references, batch_size)
        except Exception as error:
            log(f"clip_backend_unavailable backend={name} reason={error}")
        else:
            return scores, name
    size = int(filter_config.get("thumbnail_size", 64))
    return grayscale_similarity(generated, references, size), "grayscale_thumbnail"


def save_outputs(output_dir, generated, similarities, backend, top_k):
    output_dir.mkdir(parents=True, exist_ok=True)
    similarity_path = output_dir / "similarity.csv"
    with similarity_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "similarity", "backend"])
        writer.writeheader()
        for index, score in enumerate(similarities):
            writer.writerow(
                {
                    "index": index,
                    "similarity": float(score),
                    "backend": backend,
                }
            )
    order = np.argsort(-similarities, kind="stable")[: min(int(top_k), len(generated))]
    selected_rows = []
    for rank, index in enumerate(order, start=1):
        index = int(index)
        image_name = f"generated_{index:04d}_image.png"
        mask_name = f"generated_{index:04d}_mask.png"
        Image.fromarray(generated[index][0], mode="L").save(output_dir / image_name)
        Image.fromarray(generated[index][1], mode="L").save(output_dir / mask_name)
        selected_rows.append(
            {
                "rank": rank,
                "index": index,
                "similarity": float(similarities[index]),
                "image": image_name,
                "mask": mask_name,
            }
        )
    selected_path = output_dir / "selected_indices.csv"
    with selected_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["rank", "index", "similarity", "image", "mask"]
        )
        writer.writeheader()
        writer.writerows(selected_rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/generation.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--reference-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    config = load_yaml(resolve_path(project_root, args.config))
    seed = int(lookup(config, ("seed",), 42))
    set_seed(seed)

    image_size = lookup(config, ("image_size", "size"), 256)
    if isinstance(image_size, (list, tuple)):
        H = int(image_size[0])
        W = int(image_size[-1])
    else:
        H = W = int(image_size)
    timesteps = int(lookup(config, ("T", "timesteps", "num_timesteps"), 2000))
    steps = int(
        lookup(config, ("ddpm_steps", "ddim_steps", "sample_steps", "steps"), timesteps)
    )
    top_k_explicit = any(
        argument == "--top-k" or argument.startswith("--top-k=")
        for argument in sys.argv[1:]
    )
    top_k = int(args.top_k if top_k_explicit else lookup(config, ("top_k", "top-k"), 20))
    num_samples = int(
        args.num_samples
        if args.num_samples is not None
        else lookup(config, ("num_samples", "n_samples"), 64)
    )
    sample_range = str(lookup(config, ("sample_range", "output_range"), "minus_one_one"))
    batch_size = max(1, int(lookup(config, ("batch_size", "sample_batch_size"), 8)))

    device_value = str(lookup(config, ("device",), "auto")).lower()
    if device_value == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_value)

    checkpoint_path = resolve_path(
        project_root,
        args.checkpoint
        or nested_lookup(config, ("paths", "checkpoint"), None)
        or nested_lookup(config, ("checkpoint", "path"), None),
    )
    reference_dir = resolve_path(
        project_root,
        args.reference_dir or nested_lookup(config, ("paths", "reference_dir"), None),
    )
    output_dir = resolve_path(
        project_root,
        args.output_dir or nested_lookup(config, ("paths", "output_dir"), None),
    )
    if output_dir is None:
        raise ValueError("output_dir must be set by --output-dir or config paths.output_dir")

    scheduler = build_scheduler(config, timesteps)
    network = build_network(config, H, W, timesteps).to(device)
    model = JointModel(network)

    train_model(
        config,
        model,
        scheduler,
        checkpoint_path,
        project_root,
        device,
        seed,
        H,
        W,
        sample_range,
    )
    if checkpoint_path is None or not checkpoint_path.is_file():
        raise FileNotFoundError("checkpoint is required; pass --checkpoint or set paths.checkpoint")
    load_checkpoint(checkpoint_path, model)
    model.eval()
    log(
        f"generation device={device} T={timesteps} steps={steps} "
        f"shape=({num_samples},2,{H},{W})"
    )

    sampler = build_sampler(config, model, scheduler, steps)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 98765)
    generated = []
    for start in range(0, num_samples, batch_size):
        n = min(batch_size, num_samples - start)
        shape = (n, 2, H, W)
        result = call_sampler(sampler, shape, generator)
        samples = unwrap_sample(result)
        if not isinstance(samples, torch.Tensor):
            samples = torch.as_tensor(samples)
        samples = samples.detach().float().cpu()
        if samples.ndim != 4 or samples.shape[1] != 2:
            raise RuntimeError(f"unexpected sample shape: {tuple(samples.shape)}")
        images, masks = decode_samples(samples, config)
        for index in range(n):
            generated.append((images[index], masks[index]))

    reference_paths = select_references(
        list_images(reference_dir),
        nested_lookup(config, ("filter", "max_reference_images"), 256),
    )
    reference_images = [Image.open(path).convert("RGB") for path in reference_paths]
    generated_images = [Image.fromarray(image).convert("RGB") for image, _ in generated]
    similarities, backend = compute_similarities(
        config, device, generated_images, reference_images
    )
    save_outputs(output_dir, generated, similarities, backend, top_k)
    log(
        f"generation_done samples={len(generated)} top_k={top_k} "
        f"similarity_backend={backend} output={output_dir}"
    )


if __name__ == "__main__":
    main()
