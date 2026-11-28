from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "BUSI"
SPLIT_DIR = ROOT / "data" / "splits"
SEED = 42
N_SPLITS = 20
TRAIN_FOLDS = tuple(range(14))
VAL_FOLDS = tuple(range(14, 17))
TEST_FOLDS = tuple(range(17, 20))
DHASH_SIZE = 8
DHASH_DISTANCE = 2
CLASSES = ("benign", "malignant", "normal")
SPLIT_ORDER = ("train", "val", "test")


def list_images() -> list[Path]:
    paths = []
    for class_name in CLASSES:
        for path in sorted((RAW_DIR / class_name).glob("*.png")):
            if "_mask" not in path.name:
                paths.append(path)
    return paths


def dhash(path: Path) -> np.ndarray:
    image = Image.open(path).convert("L").resize(
        (DHASH_SIZE + 1, DHASH_SIZE), Image.Resampling.LANCZOS
    )
    array = np.asarray(image, dtype=np.int16)
    return (array[:, 1:] > array[:, :-1]).flatten()


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_groups(paths: list[Path]) -> tuple[list[int], dict]:
    uf = UnionFind(len(paths))
    hashes = np.stack([dhash(path) for path in paths])
    exact: dict[str, list[int]] = defaultdict(list)
    for index, path in enumerate(paths):
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        exact[digest].append(index)
    for indices in exact.values():
        for index in indices[1:]:
            uf.union(indices[0], index)
    for i in range(len(hashes)):
        distances = np.count_nonzero(hashes[i] != hashes[i + 1 :], axis=1)
        for offset in np.where(distances <= DHASH_DISTANCE)[0]:
            uf.union(i, i + 1 + int(offset))
    roots = [uf.find(i) for i in range(len(paths))]
    members: dict[int, list[int]] = defaultdict(list)
    for index, root in enumerate(roots):
        members[root].append(index)
    lookup = {}
    for root, indices in members.items():
        for index in indices:
            lookup[index] = root
    groups = [lookup[i] for i in range(len(paths))]
    by_group: dict[int, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        by_group[group].append(index)
    multi = [
        sorted(paths[i].relative_to(ROOT).as_posix() for i in indices)
        for indices in by_group.values()
        if len(indices) > 1
    ]
    mixed = [
        sorted(paths[i].relative_to(ROOT).as_posix() for i in indices)
        for indices in by_group.values()
        if len({paths[i].parent.name for i in indices}) > 1
    ]
    report = {
        "dhash_size": DHASH_SIZE,
        "dhash_distance": DHASH_DISTANCE,
        "group_count": len(by_group),
        "multi_image_groups": sorted(multi),
        "mixed_class_groups": sorted(mixed),
    }
    return groups, report


def assign_splits(y: np.ndarray, groups: list[int]) -> list[str]:
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=SEED
    )
    fold_of = np.full(len(y), -1, dtype=int)
    for fold, (_, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
        fold_of[test_idx] = fold
    split_of = []
    for fold in fold_of:
        if fold in TRAIN_FOLDS:
            split_of.append("train")
        elif fold in VAL_FOLDS:
            split_of.append("val")
        else:
            split_of.append("test")
    return split_of


def main() -> None:
    paths = list_images()
    y = np.array([path.parent.name for path in paths])
    groups, duplicate_report = build_groups(paths)
    split_of = assign_splits(y, groups)
    by_group: dict[int, set[str]] = defaultdict(set)
    for index, group in enumerate(groups):
        by_group[group].add(split_of[index])
    assert all(len(values) == 1 for values in by_group.values())

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = SPLIT_DIR / "busi_split_seed42.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "class", "path", "group_id"])
        order = sorted(
            range(len(paths)), key=lambda i: (SPLIT_ORDER.index(split_of[i]), paths[i].as_posix())
        )
        for index in order:
            writer.writerow(
                [
                    split_of[index],
                    paths[index].parent.name,
                    paths[index].relative_to(ROOT).as_posix(),
                    groups[index],
                ]
            )

    counts = {
        split: dict(
            sorted(
                Counter(
                    paths[i].parent.name
                    for i in range(len(paths))
                    if split_of[i] == split
                ).items()
            )
        )
        for split in SPLIT_ORDER
    }
    meta = {
        "seed": SEED,
        "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "n_splits": N_SPLITS,
        "fold_assignment": {
            "train": list(TRAIN_FOLDS),
            "val": list(VAL_FOLDS),
            "test": list(TEST_FOLDS),
        },
        "counts": counts,
        "duplicates": duplicate_report,
    }
    meta_path = SPLIT_DIR / "busi_split_seed42_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    for split in SPLIT_ORDER:
        total = sum(counts[split].values())
        detail = ", ".join(f"{k}={v}" for k, v in counts[split].items())
        print(f"{split}: {total} ({detail})")
    print(f"duplicate groups: {duplicate_report['group_count']}")
    print(f"multi-image groups: {len(duplicate_report['multi_image_groups'])}")
    print(f"mixed-class groups: {len(duplicate_report['mixed_class_groups'])}")
    print(f"wrote {csv_path.relative_to(ROOT)}")
    print(f"wrote {meta_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
