"""Compact AlphaZero-style Residual Policy + Value Network."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import NUM_INPUT_PLANES, NUM_MOVE_PLANES


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class ChessResNet(nn.Module):
    """Dual-head residual network outputting policy logits (B, 4672) and value (B, 1)."""

    def __init__(
        self,
        input_planes: int = NUM_INPUT_PLANES,
        channels: int = 64,
        num_res_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.input_planes = input_planes
        self.channels = channels
        self.num_res_blocks = num_res_blocks

        self.stem = nn.Sequential(
            nn.Conv2d(input_planes, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_res_blocks)])

        # Convolutional policy head preserves (rank, file) -> 73 action planes alignment
        self.policy_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(channels)
        self.policy_out = nn.Conv2d(channels, NUM_MOVE_PLANES, kernel_size=1, bias=True)

        # Value head
        self.value_conv = nn.Conv2d(channels, 4, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(4)
        self.value_fc1 = nn.Linear(4 * 8 * 8, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.tower(h)

        # Policy: (B, 73, 8, 8) -> (B, 8, 8, 73) -> (B, 4672)
        p = F.relu(self.policy_bn(self.policy_conv(h)))
        p = self.policy_out(p)
        p = p.permute(0, 2, 3, 1).contiguous().view(x.size(0), -1)

        # Value: (B, 1) in [-1, 1]
        v = F.relu(self.value_bn(self.value_conv(h)))
        v = v.view(x.size(0), -1)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v))
        return p, v
