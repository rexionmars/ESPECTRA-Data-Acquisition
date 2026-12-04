#!/usr/bin/env python3
"""Dataset de pares (corte recortado, máscara de IMF) para treinar o U-Net.

Layout esperado (gerado por prelabel.py e corrigido por você):

  dataset/marbling/
    images/   <name>.png   -> corte já recortado sobre PRETO (RGB)
    masks/    <name>.png    -> máscara binária de gordura (0/255), MESMO nome

Só entram pares em que existe imagem E máscara. Augmentation leve (flips,
brilho/contraste) porque o dataset é pequeno.
"""
from __future__ import annotations

import os
import random
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from unet import IMG_SIZE

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def list_pairs(root: str) -> List[Tuple[str, str]]:
    img_dir = os.path.join(root, "images")
    msk_dir = os.path.join(root, "masks")
    pairs: List[Tuple[str, str]] = []
    if not os.path.isdir(img_dir):
        return pairs
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith(IMG_EXTS):
            continue
        stem = os.path.splitext(fn)[0]
        # aceita máscara com qualquer extensão suportada
        mpath = ""
        for ext in IMG_EXTS:
            cand = os.path.join(msk_dir, stem + ext)
            if os.path.isfile(cand):
                mpath = cand
                break
        if mpath:
            pairs.append((os.path.join(img_dir, fn), mpath))
    return pairs


class IMFDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], augment: bool = False, size: int = IMG_SIZE):
        self.pairs = pairs
        self.augment = augment
        self.size = size

    def __len__(self) -> int:
        return len(self.pairs)

    def _augment(self, img: np.ndarray, mask: np.ndarray):
        if random.random() < 0.5:
            img = img[:, ::-1].copy()
            mask = mask[:, ::-1].copy()
        if random.random() < 0.5:
            img = img[::-1].copy()
            mask = mask[::-1].copy()
        if random.random() < 0.3:
            k = random.choice([1, 2, 3])
            img = np.rot90(img, k).copy()
            mask = np.rot90(mask, k).copy()
        if random.random() < 0.5:
            alpha = 1.0 + random.uniform(-0.15, 0.15)  # contraste
            beta = random.uniform(-12, 12)             # brilho
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return img, mask

    def __getitem__(self, i: int):
        ip, mp = self.pairs[i]
        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise RuntimeError(f"falha ao ler par: {ip} / {mp}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.augment:
            img, mask = self._augment(img, mask)
        x = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
        y = torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0)
        return x, y
