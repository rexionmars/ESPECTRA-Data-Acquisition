#!/usr/bin/env python3
"""Avalia o U-Net treinado num holdout e gera overlays de inspeção.

Uso:
  python evaluate.py [--data dataset/marbling] [--weights model/weights/marbling_unet.pth]
                     [--out eval_out] [--val-frac 0.2]

Reporta Dice/IoU médios e o erro absoluto de IMF% (métrica que de fato usamos),
e grava overlays lado-a-lado (GT vs predição) em --out.
"""
from __future__ import annotations

import argparse
import os
import random

import cv2
import numpy as np
import torch

from dataset import list_pairs
from unet import IMG_SIZE, UNet, dice_score, iou_score, pick_device

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.abspath(os.path.join(_HERE, "..", "..", "dataset", "marbling"))
DEFAULT_W = os.path.abspath(os.path.join(_HERE, "..", "..", "model", "weights", "marbling_unet.pth"))


def load_model(weights: str, device: str):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    model = UNet(in_ch=ck.get("in_ch", 3), base=ck.get("base", 32))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval().to(device), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--weights", default=DEFAULT_W)
    ap.add_argument("--out", default=os.path.join(_HERE, "eval_out"))
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not os.path.isfile(args.weights):
        raise SystemExit(f"[erro] pesos não encontrados: {args.weights} (treine primeiro)")
    os.makedirs(args.out, exist_ok=True)
    device = pick_device()
    model, ck = load_model(args.weights, device)
    print(f"[dev] {device}  arch=unet base={ck.get('base',32)}  "
          f"treino: Dice {ck.get('val_dice','?')} IoU {ck.get('val_iou','?')}")

    pairs = list_pairs(args.data)
    random.seed(args.seed)
    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_frac))
    val = pairs[:n_val]
    print(f"[data] avaliando {len(val)} amostra(s) de holdout")

    dices, ious, imf_abs = [], [], []
    for ip, mp in val:
        bgr = cv2.imread(ip, cv2.IMREAD_COLOR)
        gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        rgb = cv2.cvtColor(cv2.resize(bgr, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
        gt = (cv2.resize(gt, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 127)
        roi = rgb.sum(axis=2) > 12  # não-preto = corte

        x = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
        with torch.no_grad():
            prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
        pred = (prob >= 0.5) & roi

        yt = torch.from_numpy(gt.astype(np.float32)).view(1, 1, IMG_SIZE, IMG_SIZE)
        yp = torch.from_numpy((prob >= 0.5).astype(np.float32)).view(1, 1, IMG_SIZE, IMG_SIZE)
        # dice_score espera logits; passamos "logit alto" onde pred=1
        logit = (yp * 12.0) - 6.0
        dices.append(dice_score(logit, yt))
        ious.append(iou_score(logit, yt))

        denom = max(int(roi.sum()), 1)
        imf_gt = 100.0 * float((gt & roi).sum()) / denom
        imf_pr = 100.0 * float(pred.sum()) / denom
        imf_abs.append(abs(imf_gt - imf_pr))

        canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        left = canvas.copy()
        left[gt] = (0, 255, 0)
        right = canvas.copy()
        right[pred] = (0, 165, 255)
        pair = np.hstack([left, right])
        cv2.putText(pair, f"GT {imf_gt:.1f}%   PRED {imf_pr:.1f}%", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(args.out, os.path.basename(ip)), pair)

    print(f"\nDice   médio: {np.mean(dices):.3f}")
    print(f"IoU    médio: {np.mean(ious):.3f}")
    print(f"IMF%%  erro abs médio: {np.mean(imf_abs):.2f} pontos percentuais")
    print(f"Overlays (GT verde | pred laranja) em: {args.out}")


if __name__ == "__main__":
    main()
