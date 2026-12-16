"""Self-contained PyTorch implementation of RawNet2 for ASVspoof anti-spoofing.

Matches the state_dict layout of `caa-speech-detection-asvspoof2019/rawnet2-plateau`
(`best.pt`, trained on ASVspoof 2019 LA):
- Fixed 128-channel SincConv front-end (`kernel_size=129`, linear scale)
- 2 residual blocks at 128 channels + 4 residual blocks at 512 channels with FMS
- 1-layer GRU (hidden=1024) + 1024-dim embedding FC + 2-class classifier
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class SincConv1d(nn.Module):
    """Band-pass Sinc convolution front-end (128 filters, length 129)."""

    def __init__(
        self,
        out_channels: int = 128,
        kernel_size: int = 129,
        sample_rate: int = 16000,
        min_low_hz: float = 50.0,
        min_band_hz: float = 50.0,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        hz = np.linspace(min_low_hz, sample_rate / 2.0 - (min_low_hz + min_band_hz), out_channels + 1)
        self.register_buffer("low_hz_", torch.tensor(hz[:-1], dtype=torch.float32).view(-1, 1))
        self.register_buffer("band_hz_", torch.tensor(np.diff(hz), dtype=torch.float32).view(-1, 1))

        half = (kernel_size - 1) // 2
        n_lin = torch.linspace(0, half - 1, steps=half, dtype=torch.float32)
        window = 0.54 - 0.46 * torch.cos(2.0 * math.pi * n_lin / kernel_size)
        n_axis = (2.0 * math.pi * torch.arange(-half, 0, dtype=torch.float32) / sample_rate).view(1, -1)
        self.register_buffer("window", window)
        self.register_buffer("n_axis", n_axis)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T)
        low = self.min_low_hz + torch.abs(self.low_hz_)
        high = torch.clamp(low + self.min_band_hz + torch.abs(self.band_hz_), self.min_low_hz, self.sample_rate / 2.0)
        band = (high - low)[:, 0]

        f_times_t_low = torch.matmul(low, self.n_axis)
        f_times_t_high = torch.matmul(high, self.n_axis)

        band_pass_left = (
            (torch.sin(f_times_t_high) - torch.sin(f_times_t_low)) / (self.n_axis / 2.0)
        ) * self.window
        band_pass_center = 2.0 * band.view(-1, 1)
        band_pass_right = torch.flip(band_pass_left, dims=[1])

        band_pass = torch.cat([band_pass_left, band_pass_center, band_pass_right], dim=1)
        band_pass = band_pass / (2.0 * band[:, None])
        filters = band_pass.view(self.out_channels, 1, self.kernel_size)
        return F.conv1d(x, filters, stride=1, padding=0)


class FMS(nn.Module):
    """Feature Map Scaling (channel attention)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fc = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc(F.adaptive_avg_pool1d(x, 1).squeeze(-1))).unsqueeze(-1)
        return x * w + w


class ResidualBlock(nn.Module):
    """Pre-activation 1D residual block with MaxPool(3) and FMS."""

    def __init__(self, in_ch: int, out_ch: int, first: bool = False) -> None:
        super().__init__()
        self.first = first
        self.bn1 = nn.BatchNorm1d(in_ch)
        self.lrelu = nn.LeakyReLU(0.3)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.shortcut = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None
        self.pool = nn.MaxPool1d(3)
        self.fms = FMS(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = x if self.first else self.lrelu(self.bn1(x))
        out = self.conv1(out)
        out = self.lrelu(self.bn2(out))
        out = self.conv2(out)
        if self.shortcut is not None:
            identity = self.shortcut(identity)
        out = out + identity
        out = self.pool(out)
        return self.fms(out)


class RawNet2Model(nn.Module):
    """RawNet2 anti-spoofing classifier returning `(embedding, logits)`."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("class_weights", torch.ones(2, dtype=torch.float32))
        self.sinc = SincConv1d(out_channels=128, kernel_size=129, sample_rate=16000)
        self.front_pool = nn.MaxPool1d(3)
        self.front_bn = nn.BatchNorm1d(128)
        self.lrelu = nn.LeakyReLU(0.3)

        self.blocks = nn.ModuleList(
            [
                ResidualBlock(128, 128, first=True),
                ResidualBlock(128, 128, first=False),
                ResidualBlock(128, 512, first=False),
                ResidualBlock(512, 512, first=False),
                ResidualBlock(512, 512, first=False),
                ResidualBlock(512, 512, first=False),
            ]
        )
        self.pre_gru_bn = nn.BatchNorm1d(512)
        self.gru = nn.GRU(input_size=512, hidden_size=1024, num_layers=1, batch_first=True)
        self.fc = nn.Linear(1024, 1024)
        self.classifier = nn.Linear(1024, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T)
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = torch.abs(self.sinc(x))
        h = self.front_pool(h)
        h = self.lrelu(self.front_bn(h))
        for blk in self.blocks:
            h = blk(h)
        h = self.lrelu(self.pre_gru_bn(h))
        h = h.transpose(1, 2)  # (B, T', 512)
        h, _ = self.gru(h)
        emb = self.fc(h[:, -1, :])
        logits = self.classifier(emb)
        return emb, logits
