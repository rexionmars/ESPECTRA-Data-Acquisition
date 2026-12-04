#!/usr/bin/env python3
"""Pré-rotulagem assistida por SAM2 para o dataset de marmoreio.

Fluxo (SAM2-assisted labeling):
  1. Para cada imagem de corte bruta:
     a. Recorta o corte do fundo — SAM2 (se instalado) para o ROI/músculo robusto,
        senão rembg (U²-Net). Corte fica sobre PRETO.
     b. Gera uma máscara de gordura CANDIDATA com a heurística Campos/Jackman
        (mesma de marbling.py). Serve de ponto de partida — você corrige depois.
  2. Grava:
       dataset/marbling/images/<name>.png   (corte recortado, entrada do U-Net)
       dataset/marbling/masks/<name>.png    (máscara candidata — CORRIJA)
       dataset/marbling/preview/<name>.png  (overlay p/ inspeção rápida)

Depois: abra as máscaras num editor (GIMP/Photoshop/Label Studio) e ajuste —
branco = gordura, preto = resto. Só então rode train.py.

SAM2 é OPCIONAL. Sem ele, o ROI vem do rembg (já funciona). Para ligar o SAM2:
  pip install "git+https://github.com/facebookresearch/sam2.git"
  e baixe um checkpoint (ex.: sam2.1_hiera_small.pt), passando --sam2-ckpt/--sam2-cfg.

Uso:
  python prelabel.py --in <pasta_de_cortes> [--out dataset/marbling]
                     [--sam2-ckpt <ckpt.pt> --sam2-cfg <cfg.yaml>]
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

# importa a engine heurística de marbling.py (um nível acima)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
from marbling import MarblingEngine  # noqa: E402

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


class SAM2ROI:
    """ROI via SAM2 automatic mask generator: escolhe a maior máscara central
    (o corte de carne). Retorna bool mask ou None se SAM2 indisponível."""

    def __init__(self, ckpt: str, cfg: str):
        self.gen = None
        if not ckpt or not cfg:
            return
        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
            model = build_sam2(cfg, ckpt, device=device, apply_postprocessing=False)
            self.gen = SAM2AutomaticMaskGenerator(model, points_per_side=32)
            print(f"[sam2] carregado ({device})")
        except Exception as e:  # noqa: BLE001
            print(f"[sam2] indisponível ({e}); usando rembg para o ROI")
            self.gen = None

    def roi(self, rgb: np.ndarray):
        if self.gen is None:
            return None
        try:
            masks = self.gen.generate(rgb)
        except Exception as e:  # noqa: BLE001
            print(f"[sam2] geração falhou ({e})")
            return None
        if not masks:
            return None
        h, w = rgb.shape[:2]
        cy, cx = h / 2.0, w / 2.0
        best, best_score = None, -1.0
        for m in masks:
            seg = m["segmentation"]
            area = float(seg.sum())
            if area < 0.03 * h * w:
                continue
            ys, xs = np.where(seg)
            dist = abs(ys.mean() - cy) / h + abs(xs.mean() - cx) / w
            score = area * (1.0 - 0.5 * dist)  # grande e central
            if score > best_score:
                best, best_score = seg, score
        return best


def largest_cc(binary: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    if n <= 1:
        return binary.astype(bool)
    idx = 1 + int(np.argmax([stats[i, cv2.CC_STAT_AREA] for i in range(1, n)]))
    return lab == idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="pasta com cortes brutos")
    ap.add_argument("--out", default=os.path.join(_HERE, "..", "..", "dataset", "marbling"))
    ap.add_argument("--sam2-ckpt", default=os.environ.get("SAM2_CKPT", ""))
    ap.add_argument("--sam2-cfg", default=os.environ.get("SAM2_CFG", ""))
    ap.add_argument("--overwrite", action="store_true", help="regravar máscaras já existentes")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    img_dir = os.path.join(out, "images")
    msk_dir = os.path.join(out, "masks")
    prev_dir = os.path.join(out, "preview")
    for d in (img_dir, msk_dir, prev_dir):
        os.makedirs(d, exist_ok=True)

    eng = MarblingEngine()
    eng.load()
    if not eng.ok:
        print(f"[erro] engine de marbling não pronta: {eng.detail}")
        sys.exit(1)

    sam = SAM2ROI(args.sam2_ckpt, args.sam2_cfg)

    files = [f for f in sorted(os.listdir(args.inp)) if f.lower().endswith(IMG_EXTS)]
    if not files:
        print(f"[erro] nenhuma imagem em {args.inp}")
        sys.exit(1)

    done = 0
    for fn in files:
        stem = os.path.splitext(fn)[0]
        mask_out = os.path.join(msk_dir, stem + ".png")
        if os.path.exists(mask_out) and not args.overwrite:
            print(f"[skip] {stem} (máscara já existe)")
            continue
        src = os.path.join(args.inp, fn)

        cut, roi, fg = eng.remove_background(src)
        if cut is None or roi is None or fg < 0.02:
            print(f"[skip] {stem}: remoção de fundo falhou")
            continue

        # refina o ROI com SAM2 (se disponível) — interseção com o recorte rembg
        rgb = cv2.cvtColor(cut, cv2.COLOR_BGR2RGB)
        sam_roi = sam.roi(rgb)
        if sam_roi is not None:
            merged = roi & sam_roi
            if merged.sum() > 0.4 * roi.sum():   # SAM2 concordou o suficiente
                roi = largest_cc(merged)
                cut = cut.copy()
                cut[~roi] = 0

        fat = eng.segment_imf_campos(cut, roi)

        cv2.imwrite(os.path.join(img_dir, stem + ".png"), cut)
        cv2.imwrite(mask_out, (fat.astype(np.uint8) * 255))

        prev = cut.copy()
        ov = prev.copy()
        ov[fat] = (40, 200, 255)
        prev = cv2.addWeighted(prev, 0.55, ov, 0.45, 0)
        cv2.imwrite(os.path.join(prev_dir, stem + ".png"), prev)
        done += 1
        print(f"[ok] {stem}  IMF~{100.0*fat.sum()/max(roi.sum(),1):.1f}%")

    print(f"\n{done} pré-rótulo(s) gerado(s) em {out}")
    print("Agora CORRIJA as máscaras em masks/ (branco=gordura) e rode train.py.")


if __name__ == "__main__":
    main()
