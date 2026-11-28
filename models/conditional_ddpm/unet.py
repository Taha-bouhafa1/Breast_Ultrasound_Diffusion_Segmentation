from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimestepEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )

    def forward(self, timesteps):
        half = self.dim // 2
        inv_freq = torch.arange(half, device=timesteps.device, dtype=torch.float32)
        inv_freq = torch.exp(-math.log(10000.0) * inv_freq / max(half, 1))
        angles = timesteps.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if embedding.shape[-1] < self.dim:
            embedding = F.pad(embedding, (0, self.dim - embedding.shape[-1]))
        return self.mlp(embedding)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels * 2),
        )
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout2d(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x, time_embedding):
        hidden = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_mlp(time_embedding).chunk(2, dim=1)
        hidden = hidden * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        hidden = self.conv2(self.dropout(F.silu(self.norm2(hidden))))
        return hidden + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        if self.channels % self.num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.head_dim = self.channels // self.num_heads
        self.norm = nn.GroupNorm(8, self.channels)
        self.qkv = nn.Conv2d(self.channels, self.channels * 3, 1)
        self.proj = nn.Conv2d(self.channels, self.channels, 1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(
            batch, 3, self.num_heads, self.head_dim, height * width
        )
        query, key, value = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = self.head_dim ** -0.5
        attention = torch.softmax(
            torch.einsum("bhcn,bhcm->bhnm", query, key) * scale,
            dim=-1,
        )
        output = torch.einsum("bhnm,bhcm->bhcn", attention, value)
        output = output.reshape(batch, channels, height, width)
        return x + self.proj(output)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class ConditionalUNet(nn.Module):
    def __init__(
        self,
        in_channels=2,
        out_channels=1,
        base_channels=64,
        channel_mults=(1, 2, 4, 8, 8),
        attention_resolutions=(24, 12),
        num_res_blocks=2,
        dropout=0.1,
        image_size=384,
    ):
        super().__init__()
        self.image_size = int(image_size)
        time_dim = base_channels * 4
        self.time_embedding = TimestepEmbedding(time_dim)
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        channels = base_channels
        resolution = int(image_size)

        for multiplier in channel_mults:
            next_channels = base_channels * int(multiplier)
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(channels, next_channels, time_dim, dropout))
                channels = next_channels
                if resolution in attention_resolutions:
                    blocks.append(AttentionBlock(channels))
            self.down_blocks.append(blocks)
            self.down_samples.append(Downsample(channels))
            resolution //= 2

        self.mid_blocks = nn.ModuleList()
        self.mid_blocks.append(ResBlock(channels, channels, time_dim, dropout))
        if resolution in attention_resolutions:
            self.mid_blocks.append(AttentionBlock(channels))
        self.mid_blocks.append(ResBlock(channels, channels, time_dim, dropout))

        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        reversed_mults = list(reversed(channel_mults))
        for multiplier in reversed_mults:
            next_channels = base_channels * int(multiplier)
            resolution *= 2
            self.up_samples.append(Upsample(channels))
            blocks = nn.ModuleList()
            for index in range(num_res_blocks):
                in_channels = channels + next_channels if index == 0 else next_channels
                blocks.append(ResBlock(in_channels, next_channels, time_dim, dropout))
            if resolution in attention_resolutions:
                blocks.append(AttentionBlock(next_channels))
            self.up_blocks.append(blocks)
            channels = next_channels

        self.output_norm = nn.GroupNorm(8, channels)
        self.output_conv = nn.Conv2d(channels, out_channels, 3, padding=1)

    def forward(self, x_t, condition, timesteps):
        hidden = self.input_conv(torch.cat([x_t, condition], dim=1))
        time_embedding = self.time_embedding(timesteps)

        skips = []
        for blocks, down_sample in zip(self.down_blocks, self.down_samples):
            for block in blocks:
                if isinstance(block, AttentionBlock):
                    hidden = block(hidden)
                else:
                    hidden = block(hidden, time_embedding)
            skips.append(hidden)
            hidden = down_sample(hidden)

        for block in self.mid_blocks:
            if isinstance(block, AttentionBlock):
                hidden = block(hidden)
            else:
                hidden = block(hidden, time_embedding)

        for blocks, up_sample in zip(self.up_blocks, self.up_samples):
            hidden = up_sample(hidden)
            hidden = torch.cat([hidden, skips.pop()], dim=1)
            for block in blocks:
                if isinstance(block, AttentionBlock):
                    hidden = block(hidden)
                else:
                    hidden = block(hidden, time_embedding)

        return self.output_conv(F.silu(self.output_norm(hidden)))


def build_conditional_unet(config, image_size):
    model_config = config["model"]
    mask_config = config["mask"]
    condition_config = config["condition"]
    return ConditionalUNet(
        in_channels=mask_config["channels"] + condition_config["channels"],
        out_channels=mask_config["channels"],
        base_channels=model_config["base_channels"],
        channel_mults=tuple(model_config["channel_mults"]),
        attention_resolutions=tuple(model_config["attention_resolutions"]),
        num_res_blocks=model_config["num_res_blocks"],
        dropout=model_config["dropout"],
        image_size=image_size,
    )
