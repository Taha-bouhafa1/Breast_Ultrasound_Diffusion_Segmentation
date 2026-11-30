from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from datasets.transforms import build_transform


def read_split_rows(root, split_file, split, include_normals):
    path = Path(root) / split_file
    rows = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != split:
                continue
            if not include_normals and row["class"] == "normal":
                continue
            rows.append(dict(row))
    return rows


def read_ambiguous_map(root, resolution_file):
    if not resolution_file:
        return {}
    path = Path(root) / resolution_file
    payload = json.loads(path.read_text())
    return {item["target_image"]: item for item in payload.get("pairs", [])}


def resolve_mask_path(image_rel, ambiguous_map):
    override = ambiguous_map.get(image_rel)
    if override is not None:
        return override["mask_source"]
    image_path = Path(image_rel)
    return image_path.with_name(image_path.name[:-4] + "_mask.png").as_posix()


def load_binary_mask(root, mask_rel, size):
    base = Path(root) / mask_rel
    parent = base.parent
    stem = base.stem
    
    candidates = []
    if base.exists():
        candidates.append(base)
    candidates.extend(sorted(parent.glob(stem + "_*.png")))
    
    seen = set()
    unique = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    merged = None
    for path in unique:
        current = Image.open(path).convert("L").resize(size, Image.Resampling.NEAREST)
        array = np.asarray(current) > 0
        merged = array if merged is None else merged | array
    if merged is None:
        
        merged = np.zeros((int(size[1]), int(size[0])), dtype=bool)
    return Image.fromarray((merged.astype("uint8") * 255), mode="L")


class BUSIDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root,
        dataset_config,
        split,
        augment=False,
        include_normals=False,
        seed=None,
        indices=None,
    ):
        if dataset_config.get("multi_mask_policy", "union") != "union":
            raise ValueError("multi_mask_policy must be union")
        self.root = Path(root)
        self.split = split
        self.dataset_config = dataset_config
        self.rows = read_split_rows(
            self.root,
            dataset_config["split_file"],
            split,
            include_normals,
        )
        if indices is not None:
            self.rows = [self.rows[index] for index in indices]
        self.ambiguous_map = read_ambiguous_map(
            self.root, dataset_config["ambiguous_resolution"]
        )
        self.transform = build_transform(dataset_config, augment=augment, seed=seed)
        self.image_size = tuple(int(value) for value in dataset_config["image_size"])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_rel = row["path"]
        mask_rel = resolve_mask_path(image_rel, self.ambiguous_map)
        image = Image.open(self.root / image_rel).convert("L")
        mask = load_binary_mask(self.root, mask_rel, self.image_size)
        image_tensor, mask_tensor = self.transform(image, mask)
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "path": image_rel,
            "class": row["class"],
        }


def select_validation_indices(rows, size, seed):
    rng = np.random.default_rng(seed)
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["class"], []).append(index)
    selected = []
    for indices in groups.values():
        quota = min(len(indices), int(round(size * len(indices) / len(rows))))
        if quota > 0:
            selected.extend(rng.choice(indices, size=quota, replace=False).tolist())
    while len(selected) < size:
        remaining = [index for index in range(len(rows)) if index not in selected]
        selected.append(int(rng.choice(remaining)))
    return sorted(selected[:size])


def build_datasets(root, dataset_config, seed=42, validation_subset=None):
    normal_policy = dataset_config.get("normal_policy", "evaluation_only")
    if normal_policy not in {"evaluation_only", "training_negatives"}:
        raise ValueError("normal_policy must be evaluation_only or training_negatives")
    train_dataset = BUSIDataset(
        root,
        dataset_config,
        "train",
        augment=True,
        include_normals=normal_policy == "training_negatives",
        seed=seed,
    )
    val_indices = None
    if validation_subset is not None:
        all_val_rows = read_split_rows(
            root,
            dataset_config["split_file"],
            "val",
            True,
        )
        val_indices = select_validation_indices(
            all_val_rows, int(validation_subset), seed + 1
        )
    val_dataset = BUSIDataset(
        root,
        dataset_config,
        "val",
        augment=False,
        include_normals=True,
        seed=seed + 1,
        indices=val_indices,
    )
    test_dataset = BUSIDataset(
        root,
        dataset_config,
        "test",
        augment=False,
        include_normals=True,
        seed=seed + 2,
    )
    return train_dataset, val_dataset, test_dataset
