from __future__ import annotations

import numpy as np
import torch
from PIL import Image


class BUSITransform:
    def __init__(
        self,
        image_size,
        image_interpolation="bilinear",
        mask_interpolation="nearest",
        augmentation=None,
        seed=None,
    ):
        self.image_size = tuple(int(value) for value in image_size)
        self.image_resample = (
            Image.Resampling.BILINEAR
            if image_interpolation == "bilinear"
            else Image.Resampling.BICUBIC
        )
        self.mask_resample = (
            Image.Resampling.NEAREST
            if mask_interpolation == "nearest"
            else Image.Resampling.BILINEAR
        )
        self.augmentation = dict(augmentation or {})
        self.rng = np.random.default_rng(seed)

    def _spatial(self, image, mask):
        if self.augmentation.get("horizontal_flip", False) and self.rng.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.augmentation.get("vertical_flip", False) and self.rng.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if self.augmentation.get("rot90", False):
            turns = int(self.rng.integers(0, 4))
            if turns:
                image = image.rotate(turns * 90, expand=False)
                mask = mask.rotate(turns * 90, expand=False)
        return image, mask

    def _intensity(self, image):
        jitter = float(self.augmentation.get("intensity_jitter", 0.0))
        if jitter <= 0.0:
            return image
        array = np.asarray(image, dtype=np.float32) / 255.0
        scale = 1.0 + self.rng.uniform(-jitter, jitter)
        shift = self.rng.uniform(-jitter, jitter)
        array = np.clip(array * scale + shift, 0.0, 1.0)
        return Image.fromarray((array * 255.0).astype(np.uint8))

    def __call__(self, image, mask):
        image = image.convert("L")
        mask = mask.convert("L")
        image, mask = self._spatial(image, mask)
        image = self._intensity(image)
        image = image.resize(self.image_size, self.image_resample)
        mask = mask.resize(self.image_size, self.mask_resample)

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_array = image_array * 2.0 - 1.0
        image_array = image_array[None, ...]

        mask_array = np.asarray(mask, dtype=np.float32) / 255.0
        mask_array = (mask_array > 0.5).astype(np.float32)[None, ...]

        return torch.from_numpy(np.ascontiguousarray(image_array)), torch.from_numpy(
            np.ascontiguousarray(mask_array)
        )


def build_transform(dataset_config, augment=False, seed=None):
    augmentation = dataset_config.get("augmentation", {}) if augment else {}
    return BUSITransform(
        image_size=dataset_config["image_size"],
        image_interpolation=dataset_config["image_interpolation"],
        mask_interpolation=dataset_config["mask_interpolation"],
        augmentation=augmentation,
        seed=seed,
    )
