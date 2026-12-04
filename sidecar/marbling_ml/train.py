#!/usr/bin/env python3
"""Treina o U-Net de segmentação de IMF a partir do dataset corrigido.

Entrada:  dataset/marbling/{images,masks}  (ver dataset.py)
Saída:    model/weights/marbling_unet.pth  (state_dict + meta)

Assim que esse .pth existir, sidecar/marbling.py passa a usar o MODELO treinado
automaticamente (modo aprendido), com fallback pra heurística se ele sumir.

Uso:
  python train.py                       # defaults sensatos
  python train.py --epochs 120 --batch 4 --lr 1e-3 --val-frac 0.2
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import IMFDataset, list_pairs
from unet import (
    IMG_SIZE,
    UNet,
    bce_dice_loss,
    dice_score,
    iou_score,
    pick_device,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.abspath(os.path.join(_HERE, "..", "..", "dataset", "marbling"))
DEFAULT_OUT = os.path.abspath(os.path.join(_HERE, "..", "..", "model", "weights", "marbling_unet.pth"))


def set_seed(s: int = 42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device()
    print(f"[dev] {device}")

    pairs = list_pairs(args.data)
    if len(pairs) < 8:
        print(f"[erro] só {len(pairs)} par(es) em {args.data}. "
              f"Rode prelabel.py e corrija ao menos ~8-10 máscaras antes de treinar.")
        raise SystemExit(1)

    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_frac))
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]
    print(f"[data] treino={len(train_pairs)}  val={len(val_pairs)}")

    tr = DataLoader(IMFDataset(train_pairs, augment=True), batch_size=args.batch,
                    shuffle=True, num_workers=0, drop_last=len(train_pairs) >= args.batch)
    va = DataLoader(IMFDataset(val_pairs, augment=False), batch_size=1, shuffle=False)

    model = UNet(in_ch=3, base=args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_dice = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = bce_dice_loss(model(x), y)
            loss.backward()
            opt.step()
            run += float(loss) * x.size(0)
        sched.step()
        train_loss = run / max(len(train_pairs), 1)

        model.eval()
        dices, ious = [], []
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                dices.append(dice_score(logits, y))
                ious.append(iou_score(logits, y))
        vd, vi = float(np.mean(dices)), float(np.mean(ious))
        flag = ""
        if vd > best_dice:
            best_dice = vd
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "arch": "unet",
                "base": args.base,
                "in_ch": 3,
                "img_size": IMG_SIZE,
                "val_dice": vd,
                "val_iou": vi,
                "n_train": len(train_pairs),
                "n_val": len(val_pairs),
            }, args.out)
            flag = "  <- salvo (melhor)"
        print(f"ep {ep:3d}/{args.epochs}  loss {train_loss:.4f}  "
              f"val Dice {vd:.3f}  IoU {vi:.3f}{flag}")

    print(f"\nMelhor val Dice: {best_dice:.3f}")
    print(f"Modelo salvo em: {args.out}")
    print("O sidecar de marbling passará a usar este modelo automaticamente.")


if __name__ == "__main__":
    main()
