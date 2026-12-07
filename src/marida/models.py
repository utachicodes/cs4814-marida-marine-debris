"""Compact U-Net for semantic segmentation of Sentinel-2 debris patches."""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.insert(3, nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Classic 4-level U-Net.

    Args:
        in_channels: number of input feature channels (bands + indices + ...).
        num_classes: number of predicted classes, excluding the ignore label 0.
        base_channels: width of the first level (doubles at each level).
        dropout: dropout probability inside each double convolution.
    """

    def __init__(self, in_channels: int = 19, num_classes: int = 15,
                 base_channels: int = 32, dropout: float = 0.0):
        super().__init__()
        c = [base_channels * (2**i) for i in range(5)]  # 32,64,128,256,512
        self.enc1 = DoubleConv(in_channels, c[0], dropout)
        self.enc2 = DoubleConv(c[0], c[1], dropout)
        self.enc3 = DoubleConv(c[1], c[2], dropout)
        self.enc4 = DoubleConv(c[2], c[3], dropout)
        self.bottleneck = DoubleConv(c[3], c[4], dropout)
        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2)
        self.dec4 = DoubleConv(c[4], c[3], dropout)
        self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.dec3 = DoubleConv(c[3], c[2], dropout)
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
        self.dec2 = DoubleConv(c[2], c[1], dropout)
        self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
        self.dec1 = DoubleConv(c[1], c[0], dropout)
        self.head = nn.Conv2d(c[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return class indices (1..K) for a batch, using 0 for background."""
        was_training = self.training
        self.eval()
        logits = self(x)
        pred = logits.argmax(dim=1) + 1
        if was_training:
            self.train()
        return pred


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
