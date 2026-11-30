from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimestepEmbedding(nn.Module):
    def __init__(self, dim, num_timesteps=2000):
        super().__init__()
        self.dim = int(dim)
        self.num_timesteps = max(1, int(num_timesteps))
        self.embedding = nn.Embedding(self.num_timesteps + 1, self.dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )

    def forward(self, timesteps):
        if isinstance(timesteps, torch.Tensor):
            index = timesteps.detach().to(self.embedding.weight.device).long().reshape(-1)
        else:
            index = torch.as_tensor(
                timesteps,
                device=self.embedding.weight.device,
                dtype=torch.long,
            ).reshape(-1)
        index = index.clamp(0, self.num_timesteps)
        return self.mlp(self.embedding(index))


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, use_batchnorm=True):
        super().__init__()
        layers = [
            nn.Conv2d(
                int(in_channels),
                int(out_channels),
                3,
                padding=1,
                bias=not use_batchnorm,
            )
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(int(out_channels)))
        layers.append(nn.ReLU(inplace=False))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class RSU(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        depth,
        time_dim,
        dropout=0.0,
        use_batchnorm=True,
    ):
        super().__init__()
        self.depth = max(1, int(depth))
        out_channels = int(out_channels)
        self.input_conv = ConvBNReLU(in_channels, out_channels, use_batchnorm)
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(int(time_dim), out_channels * 2),
        )
        nn.init.zeros_(self.time_proj[-1].weight)
        nn.init.zeros_(self.time_proj[-1].bias)
        self.dropout = nn.Dropout2d(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.down_convs = nn.ModuleList(
            [ConvBNReLU(out_channels, out_channels, use_batchnorm) for _ in range(self.depth)]
        )
        self.up_convs = nn.ModuleList(
            [
                ConvBNReLU(out_channels * 2, out_channels, use_batchnorm)
                for _ in range(self.depth)
            ]
        )

    def forward(self, x, time_embedding):
        features = self.input_conv(x)
        scale, shift = self.time_proj(time_embedding).chunk(2, dim=1)
        features = features * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        current = self.dropout(features)
        skips = []
        for conv in self.down_convs:
            current = conv(current)
            skips.append(current)
            if min(current.shape[-2], current.shape[-1]) >= 4:
                current = F.max_pool2d(current, 2)
        for index in range(self.depth, 0, -1):
            skip = skips[index - 1]
            upsampled = F.interpolate(
                current,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            current = self.up_convs[index - 1](torch.cat([upsampled, skip], dim=1))
        return features + current


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=1, use_batchnorm=True):
        super().__init__()
        self.channels = int(channels)
        self.num_heads = max(1, int(num_heads))
        if self.channels % self.num_heads != 0:
            self.num_heads = 1
        self.head_dim = self.channels // self.num_heads
        self.norm = nn.BatchNorm2d(self.channels) if use_batchnorm else nn.Identity()
        self.qkv = nn.Conv2d(self.channels, self.channels * 3, 1, bias=False)
        self.proj = nn.Conv2d(self.channels, self.channels, 1, bias=False)

    def forward(self, x):
        batch, channels, height, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(
            batch,
            3,
            self.num_heads,
            self.head_dim,
            height * width,
        )
        query, key, value = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = self.head_dim ** -0.5
        weights = torch.softmax(
            torch.einsum("bhcn,bhcm->bhnm", query, key) * scale,
            dim=-1,
        )
        output = torch.einsum("bhnm,bhcm->bhcn", weights, value)
        output = output.reshape(batch, channels, height, width)
        return x + self.proj(output)


class Downsample(nn.Module):
    def forward(self, x):
        return F.max_pool2d(x, 2)


def _normalize_resolutions(resolutions):
    values = []
    for resolution in resolutions or ():
        if isinstance(resolution, str):
            resolution = resolution.strip()
            if resolution.startswith("level_"):
                continue
        try:
            values.append(int(resolution))
        except (TypeError, ValueError):
            continue
    return set(values)


def _run_blocks(blocks, hidden, time_embedding):
    for block in blocks:
        if isinstance(block, RSU):
            hidden = block(hidden, time_embedding)
        else:
            hidden = block(hidden)
    return hidden


class ConditionalUNet(nn.Module):
    def __init__(
        self,
        in_channels=2,
        out_channels=1,
        base_channels=64,
        channel_mults=(1, 2, 4, 8, 8),
        rsu_depths=(7, 6, 5, 4, 3),
        num_rsu_blocks_per_level=2,
        attention_resolutions=(24, 12),
        dropout=0.0,
        image_size=256,
        use_batchnorm=True,
        num_attention_heads=1,
        condition_channels=None,
        num_timesteps=2000,
        num_res_blocks=None,
    ):
        super().__init__()
        if num_res_blocks is not None:
            num_rsu_blocks_per_level = num_res_blocks
        self.out_channels = int(out_channels)
        if condition_channels is None:
            condition_channels = int(in_channels) - self.out_channels
        self.condition_channels = max(0, int(condition_channels))
        self.in_channels = self.out_channels + self.condition_channels
        self.image_size = int(image_size)
        self.base_channels = int(base_channels)
        self.channel_mults = tuple(int(value) for value in channel_mults) or (1,)
        depths = [int(value) for value in (rsu_depths or (7, 6, 5, 4, 3))]
        if not depths:
            depths = [3]
        self.rsu_depths = tuple(
            (depths + [depths[-1]] * len(self.channel_mults))[: len(self.channel_mults)]
        )
        self.num_rsu_blocks_per_level = max(1, int(num_rsu_blocks_per_level))
        self.attention_resolutions = _normalize_resolutions(attention_resolutions)
        self.use_batchnorm = bool(use_batchnorm)
        self.num_attention_heads = max(1, int(num_attention_heads))
        time_dim = self.base_channels * 4

        self.time_embedding = TimestepEmbedding(time_dim, num_timesteps)
        self.input_conv = ConvBNReLU(self.in_channels, self.base_channels, self.use_batchnorm)

        level_channels = [self.base_channels * mult for mult in self.channel_mults]
        self.down_levels = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        previous_channels = self.base_channels
        for level, channels in enumerate(level_channels):
            resolution = self.image_size // (2**level)
            blocks = []
            for block_index in range(self.num_rsu_blocks_per_level):
                block_in_channels = previous_channels if block_index == 0 else channels
                blocks.append(
                    RSU(
                        block_in_channels,
                        channels,
                        self.rsu_depths[level],
                        time_dim,
                        dropout,
                        self.use_batchnorm,
                    )
                )
            if resolution in self.attention_resolutions:
                blocks.append(
                    AttentionBlock(channels, self.num_attention_heads, self.use_batchnorm)
                )
            self.down_levels.append(nn.ModuleList(blocks))
            self.down_samples.append(Downsample())
            previous_channels = channels

        mid_resolution = self.image_size // (2 ** len(level_channels))
        mid_blocks = []
        for _ in range(self.num_rsu_blocks_per_level):
            mid_blocks.append(
                RSU(
                    previous_channels,
                    previous_channels,
                    self.rsu_depths[-1],
                    time_dim,
                    dropout,
                    self.use_batchnorm,
                )
            )
        if mid_resolution in self.attention_resolutions:
            mid_blocks.append(
                AttentionBlock(
                    previous_channels,
                    self.num_attention_heads,
                    self.use_batchnorm,
                )
            )
        self.mid_blocks = nn.ModuleList(mid_blocks)

        self.up_levels = nn.ModuleList()
        for level in reversed(range(len(level_channels))):
            channels = level_channels[level]
            resolution = self.image_size // (2**level)
            blocks = []
            for block_index in range(self.num_rsu_blocks_per_level):
                block_in_channels = previous_channels + channels if block_index == 0 else channels
                blocks.append(
                    RSU(
                        block_in_channels,
                        channels,
                        self.rsu_depths[level],
                        time_dim,
                        dropout,
                        self.use_batchnorm,
                    )
                )
            if resolution in self.attention_resolutions:
                blocks.append(
                    AttentionBlock(channels, self.num_attention_heads, self.use_batchnorm)
                )
            self.up_levels.append(nn.ModuleList(blocks))
            previous_channels = channels

        self.output_norm = (
            nn.BatchNorm2d(previous_channels) if self.use_batchnorm else nn.Identity()
        )
        self.output_relu = nn.ReLU(inplace=False)
        self.output_conv = nn.Conv2d(previous_channels, self.out_channels, 3, padding=1)

    def forward(self, x_t, condition, timesteps):
        if condition is None:
            condition = x_t.new_zeros(
                (x_t.shape[0], self.condition_channels, x_t.shape[2], x_t.shape[3])
            )
        elif condition.shape[1] != self.condition_channels:
            if condition.shape[1] == 0:
                condition = x_t.new_zeros(
                    (x_t.shape[0], self.condition_channels, x_t.shape[2], x_t.shape[3])
                )
            elif self.condition_channels == 0:
                condition = condition[:, :0]
            else:
                raise ValueError(
                    f"expected {self.condition_channels} condition channels, got {condition.shape[1]}"
                )
        if condition.shape[-2:] != x_t.shape[-2:]:
            condition = F.interpolate(
                condition,
                size=x_t.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        hidden = self.input_conv(torch.cat([x_t, condition], dim=1))
        time_embedding = self.time_embedding(timesteps)

        skips = []
        for blocks, down_sample in zip(self.down_levels, self.down_samples):
            hidden = _run_blocks(blocks, hidden, time_embedding)
            skips.append(hidden)
            hidden = down_sample(hidden)

        hidden = _run_blocks(self.mid_blocks, hidden, time_embedding)

        for level, blocks in zip(reversed(range(len(skips))), self.up_levels):
            skip = skips[level]
            hidden = F.interpolate(
                hidden,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            hidden = torch.cat([hidden, skip], dim=1)
            hidden = _run_blocks(blocks, hidden, time_embedding)

        hidden = self.output_relu(self.output_norm(hidden))
        return self.output_conv(hidden)


def build_conditional_unet(config, image_size):
    model_config = config["model"]
    mask_config = config["mask"]
    condition_config = config.get("condition", {})
    condition_channels = int(condition_config.get("channels", 0))
    return ConditionalUNet(
        in_channels=int(mask_config["channels"]) + condition_channels,
        out_channels=int(mask_config["channels"]),
        base_channels=int(model_config.get("base_channels", 64)),
        channel_mults=tuple(model_config.get("channel_mults", (1, 2, 4, 8, 8))),
        rsu_depths=tuple(model_config.get("rsu_depths", (7, 6, 5, 4, 3))),
        num_rsu_blocks_per_level=int(
            model_config.get("num_rsu_blocks_per_level", model_config.get("num_res_blocks", 2))
        ),
        attention_resolutions=tuple(model_config.get("attention_resolutions", (64,))),
        dropout=float(model_config.get("dropout", 0.0)),
        image_size=int(image_size),
        use_batchnorm=bool(model_config.get("use_batchnorm", True)),
        num_attention_heads=int(model_config.get("num_attention_heads", 1)),
        condition_channels=condition_channels,
        num_timesteps=int(config.get("diffusion", {}).get("timesteps", 1000)),
    )
