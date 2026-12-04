#!/usr/bin/env python3
"""U-Net leve para segmentação binária de gordura intramuscular (IMF).

Arquitetura compartilhada entre treino (train.py) e inferência (marbling.py).
Mantida DELIBERADAMENTE pequena (base=32, depth=4) para treinar com dataset
modesto (~80-150 cortes) em MPS/CPU/CUDA e caber num .pth de poucos MB.

IMPORTANTE: se você mudar a arquitetura aqui, copie a MESMA definição embarcada
em sidecar/marbling.py (o sidecar roda isolado e não importa este módulo).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SIZE = 512  # entrada/saída do U-Net (corte já recortado por rembg/SAM2)


class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """U-Net 4 níveis. Entrada (B,3,H,W) em [0,1]; saída (B,1,H,W) logits."""

    def __init__(self, in_ch: int = 3, base: int = 32):
        super().__init__()
        self.d1 = DoubleConv(in_ch, base)
        self.d2 = DoubleConv(base, base * 2)
        self.d3 = DoubleConv(base * 2, base * 4)
        self.d4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.u4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.u3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.u2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.u1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        c1 = self.d1(x)
        c2 = self.d2(self.pool(c1))
        c3 = self.d3(self.pool(c2))
        c4 = self.d4(self.pool(c3))
        bn = self.bottleneck(self.pool(c4))

        x = self.u4(torch.cat([self.up4(bn), c4], dim=1))
        x = self.u3(torch.cat([self.up3(x), c3], dim=1))
        x = self.u2(torch.cat([self.up2(x), c2], dim=1))
        x = self.u1(torch.cat([self.up1(x), c1], dim=1))
        return self.head(x)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    num = 2.0 * (prob * target).sum(dim=(1, 2, 3)) + eps
    den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return (1.0 - num / den).mean()


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE + Dice: BCE dá gradiente estável, Dice cuida do desbalanceamento
    (gordura é minoria dos pixels)."""
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


@torch.no_grad()
def dice_score(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5, eps: float = 1e-6) -> float:
    pred = (torch.sigmoid(logits) >= thr).float()
    num = 2.0 * (pred * target).sum() + eps
    den = pred.sum() + target.sum() + eps
    return float(num / den)


@torch.no_grad()
def iou_score(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5, eps: float = 1e-6) -> float:
    pred = (torch.sigmoid(logits) >= thr).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter + eps
    return float(inter / union)


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
