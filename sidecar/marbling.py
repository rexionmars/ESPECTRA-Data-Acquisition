#!/usr/bin/env python3
"""Sidecar de marmoreio — IMF em corte com remoção de fundo primeiro.

Pipeline:
  0. rembg (U²-Net) — remove mesa/fundo; corte sobre preto (igual inference.py)
  1. ROI = maior componente do foreground (alpha / não-preto)
  2. Segmentação de IMF dentro do ROI:
       - MODO APRENDIDO: U-Net treinado (marbling_unet.pth), quando presente.
       - FALLBACK: heurística Campos et al. ELCVIA 2020 / Jackman
         (K-means + DoubleGreen + Otsu + regras R>G+B / B²>R·G).
  3. Partículas → métricas (estilo ImageJ)

O U-Net é treinado pelo toolkit em sidecar/marbling_ml/ (SAM2-assisted labeling
+ train.py). Basta o .pth existir em CARCASS_MODEL_DIR que o sidecar o usa.

Sem rembg o pipeline falha com erro claro (fundo de madeira gera FP de IMF).

NÃO é grau BMS. NÃO usa fat_binary de carcaça.

Protocolo: probe / marbling / shutdown
  {"cmd":"marbling","image":"/cut.jpg","outDir":"...","prefix":"img1","view":"ribeye"}
"""
import json
import os
import sys
import traceback

CUT_VIEWS = {"ribeye", "loin", "lombo", "olho", "cut", "beef"}
MIN_PARTICLE_PX = 8
MIN_ROI_PX = 800
MUSCLE_MIN_FRAC = 0.025
METHOD_HEURISTIC = "rembg_campos2020"
METHOD_UNET = "rembg_unet"

# Modelo treinado de IMF (opcional). Se presente, é preferido à heurística.
# O diretório vem do Go via CARCASS_MODEL_DIR (mesmo dos pesos de carcaça).
_DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "weights")
MODEL_DIR = os.path.abspath(os.environ.get("CARCASS_MODEL_DIR", _DEFAULT_MODEL_DIR))
UNET_W = os.path.join(MODEL_DIR, "marbling_unet.pth")
UNET_SIZE = 512  # DEVE casar com marbling_ml/unet.py IMG_SIZE


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def _build_unet(torch, nn):
    """U-Net idêntico a marbling_ml/unet.py (base=32, depth=4). Embarcado aqui
    porque o sidecar roda isolado e não importa o módulo de treino."""

    class DoubleConv(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class UNet(nn.Module):
        def __init__(self, in_ch=3, base=32):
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

    return UNet


class MarblingEngine:
    def __init__(self):
        self.ok = False
        self.detail = ""
        self.np = None
        self.cv2 = None
        self._rembg = "unset"
        self.torch = None
        self.unet = None
        self.unet_device = "cpu"
        self.method = METHOD_HEURISTIC

    def load(self):
        try:
            import numpy as np
            import cv2
        except Exception as e:
            self.detail = f"dependência ausente: {e}"
            return
        self.np = np
        self.cv2 = cv2
        sess = self._rembg_session()
        if sess is None:
            self.ok = False
            self.detail = "rembg indisponível — instale: uv pip install rembg onnxruntime"
            return
        self._load_unet()  # não-fatal: se falhar, cai na heurística
        self.ok = True
        if self.unet is not None:
            self.detail = f"pronto — {METHOD_UNET} (rembg + U-Net treinado)"
        else:
            self.detail = f"pronto — {METHOD_HEURISTIC} (rembg + heurística; sem U-Net treinado)"

    def _load_unet(self):
        """Carrega marbling_unet.pth se existir. Silencioso: ausência = heurística."""
        if not os.path.isfile(UNET_W):
            return
        try:
            import torch
            import torch.nn as nn
        except Exception as e:  # noqa: BLE001
            log(f"torch indisponível ({e}); marbling seguirá na heurística")
            return
        try:
            ck = torch.load(UNET_W, map_location="cpu", weights_only=False)
            UNet = _build_unet(torch, nn)
            model = UNet(in_ch=ck.get("in_ch", 3), base=ck.get("base", 32))
            model.load_state_dict(ck["model_state_dict"], strict=True)
            if torch.backends.mps.is_available():
                self.unet_device = "mps"
            elif torch.cuda.is_available():
                self.unet_device = "cuda"
            else:
                self.unet_device = "cpu"
            model.eval().to(self.unet_device)
            self.torch = torch
            self.unet = model
            self.method = METHOD_UNET
            log(f"marbling U-Net carregado ({self.unet_device}) de {UNET_W} "
                f"[val Dice {ck.get('val_dice','?')}]")
        except Exception as e:  # noqa: BLE001
            log(f"falha ao carregar U-Net ({e}); marbling seguirá na heurística")
            self.unet = None
            self.method = METHOD_HEURISTIC

    def _rembg_session(self):
        if self._rembg != "unset":
            return self._rembg
        try:
            from rembg import new_session
            self._rembg = new_session("u2net")
        except Exception as e:
            log(f"rembg indisponível ({e})")
            self._rembg = None
        return self._rembg

    def remove_background(self, image_path, bgr_fallback=None):
        """rembg U²-Net → (bgr sobre preto, roi bool, fg_frac).

        Mesmo padrão de sidecar/inference.py (_cutout_rgb).
        """
        np = self.np
        cv2 = self.cv2
        sess = self._rembg_session()
        if sess is None:
            return None, None, 0.0
        try:
            from rembg import remove
            with open(image_path, "rb") as f:
                data = f.read()
            rgba = cv2.imdecode(
                np.frombuffer(remove(data, session=sess), np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
            if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
                return None, None, 0.0

            alpha = rgba[:, :, 3]
            bgr = rgba[:, :, :3]
            if bgr_fallback is not None and bgr.shape[:2] != bgr_fallback.shape[:2]:
                bgr = cv2.resize(
                    bgr,
                    (bgr_fallback.shape[1], bgr_fallback.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
                alpha = cv2.resize(
                    alpha,
                    (bgr_fallback.shape[1], bgr_fallback.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )

            a = (alpha.astype(np.float32) / 255.0)[:, :, None]
            cut = (bgr.astype(np.float32) * a).astype(np.uint8)
            roi = alpha > 10
            img_area = cut.shape[0] * cut.shape[1]
            min_mus = max(MIN_ROI_PX, int(MUSCLE_MIN_FRAC * img_area))
            roi = self._largest_cc(roi, min_area=min_mus)
            cut = cut.copy()
            cut[~roi] = 0
            fg = float(np.count_nonzero(roi)) / float(img_area)
            return cut, roi, fg
        except Exception as e:
            log(f"rembg falhou ({e})")
            return None, None, 0.0

    def _kmeans_labels(self, pixels, k, attempts=3):
        np = self.np
        cv2 = self.cv2
        samples = np.ascontiguousarray(pixels.astype(np.float32))
        if samples.ndim == 1:
            samples = samples.reshape(-1, 1)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
        _compact, labels, centers = cv2.kmeans(
            samples, k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
        )
        return labels.ravel(), centers

    def _largest_cc(self, binary, min_area=1):
        np = self.np
        cv2 = self.cv2
        u8 = binary.astype(np.uint8)
        nlab, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
        if nlab <= 1:
            return binary
        best_i, best_a = 0, 0
        for i in range(1, nlab):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if a >= min_area and a > best_a:
                best_a, best_i = a, i
        if best_i == 0:
            return np.zeros_like(binary, dtype=bool)
        return labels == best_i

    def _remove_small(self, binary, min_area):
        np = self.np
        cv2 = self.cv2
        u8 = binary.astype(np.uint8)
        nlab, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
        out = np.zeros_like(binary, dtype=bool)
        for i in range(1, nlab):
            if int(stats[i, cv2.CC_STAT_AREA]) >= min_area:
                out |= labels == i
        return out

    def double_green(self, bgr):
        """Contraste DoubleGreen (Jackman et al.)."""
        np = self.np
        b = bgr[:, :, 0].astype(np.float32)
        g = bgr[:, :, 1].astype(np.float32)
        r = bgr[:, :, 2].astype(np.float32)
        return np.clip((r + 2.0 * g + b) / 4.0, 0, 255).astype(np.uint8)

    def segment_imf_campos(self, bgr, roi):
        """IMF via K-means + Otsu + regras Campos — só dentro do ROI rembg."""
        np = self.np
        cv2 = self.cv2
        h, w = bgr.shape[:2]
        if int(np.count_nonzero(roi)) < MIN_ROI_PX:
            return np.zeros((h, w), dtype=bool)

        ys, xs = np.where(roi)
        pix = bgr[ys, xs].astype(np.float32)
        labels, centers = self._kmeans_labels(pix, 2)
        bright = [float(np.mean(centers[i])) for i in range(2)]
        fat_id = int(np.argmax(bright))
        kmeans_fat = np.zeros((h, w), dtype=bool)
        kmeans_fat[ys, xs] = labels == fat_id

        muscle = roi & ~kmeans_fat
        if int(np.count_nonzero(muscle)) < 50:
            muscle = roi

        dg = self.double_green(bgr)
        mus_vals = dg[muscle]
        pop_mean = float(np.mean(mus_vals))
        mus_mean = float(np.mean(mus_vals)) if mus_vals.size else pop_mean
        scale = pop_mean / (mus_mean + 1e-6)
        dg_norm = np.clip(dg.astype(np.float32) * scale, 0, 255).astype(np.uint8)

        thr, _ = cv2.threshold(dg_norm[roi], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_fat = roi & (dg_norm >= float(thr))
        fat = roi & (otsu_fat | kmeans_fat)

        bch = bgr[:, :, 0].astype(np.float32)
        gch = bgr[:, :, 1].astype(np.float32)
        rch = bgr[:, :, 2].astype(np.float32)
        dark_muscle = rch > (gch + bch)
        specular = (bch * bch) > (rch * gch)
        fat = fat & (~dark_muscle) & (~specular)

        img_area = h * w
        min_fleck = max(MIN_PARTICLE_PX, int(1.5e-5 * img_area))
        fat = self._remove_small(fat, min_fleck)

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fat_u8 = fat.astype(np.uint8) * 255
        fat_u8 = cv2.morphologyEx(fat_u8, cv2.MORPH_OPEN, k, iterations=1)
        fat_u8 = cv2.morphologyEx(fat_u8, cv2.MORPH_CLOSE, k, iterations=1)
        return (fat_u8 > 0) & roi

    def segment_imf_unet(self, bgr, roi):
        """Segmentação de IMF pelo U-Net treinado, restrita ao ROI do rembg."""
        np = self.np
        cv2 = self.cv2
        torch = self.torch
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, (UNET_SIZE, UNET_SIZE),
                                      interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0).to(self.unet_device) / 255.0
        with torch.no_grad():
            prob = torch.sigmoid(self.unet(x))[0, 0].cpu().numpy()
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        fat = (prob >= 0.5) & roi

        img_area = h * w
        min_fleck = max(MIN_PARTICLE_PX, int(1.5e-5 * img_area))
        fat = self._remove_small(fat, min_fleck)
        return fat & roi

    def analyze(self, image_path, out_dir, prefix, view=""):
        np = self.np
        cv2 = self.cv2
        os.makedirs(out_dir, exist_ok=True)

        view_l = (view or "").strip().lower()
        if view_l not in CUT_VIEWS:
            return {
                "ok": False,
                "error": f"marbling requires cut view (ribeye/loin/cut), got view={view!r}",
            }
        if not image_path or not os.path.isfile(image_path):
            return {"ok": False, "error": f"cut image required: {image_path}"}

        original = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if original is None:
            return {"ok": False, "error": f"cannot read cut image: {image_path}"}

        work = original
        h0, w0 = work.shape[:2]
        max_side = 1600
        if max(h0, w0) > max_side:
            scale = max_side / float(max(h0, w0))
            work = cv2.resize(work, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)

        # --- passo 0: rembg (obrigatório) ---
        cut, roi, fg = self.remove_background(image_path, bgr_fallback=work)
        if cut is None or roi is None or fg < 0.02:
            return {
                "ok": False,
                "error": "background removal failed (rembg). Need clear cut photo; install rembg/onnxruntime if missing.",
            }

        if cut.shape[:2] != work.shape[:2]:
            cut = cv2.resize(cut, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_LINEAR)
            roi = (
                cv2.resize(
                    roi.astype(np.uint8),
                    (work.shape[1], work.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )

        cutout_path = os.path.join(out_dir, f"{prefix}_cut.png")
        cv2.imwrite(cutout_path, cut)

        if self.unet is not None:
            fat = self.segment_imf_unet(cut, roi)
            method = METHOD_UNET
        else:
            fat = self.segment_imf_campos(cut, roi)
            method = METHOD_HEURISTIC

        roi_area = int(np.count_nonzero(roi))
        fat_area = int(np.count_nonzero(fat))
        if roi_area < MIN_ROI_PX:
            return {"ok": False, "error": "cut ROI too small after background removal"}

        imf_pct = 100.0 * fat_area / roi_area
        fg_frac = float(roi_area) / float(cut.shape[0] * cut.shape[1])

        fat_u8 = fat.astype(np.uint8)
        npart, plabels, pstats, _ = cv2.connectedComponentsWithStats(fat_u8, connectivity=8)
        areas = []
        for i in range(1, npart):
            a = int(pstats[i, cv2.CC_STAT_AREA])
            if a >= MIN_PARTICLE_PX:
                areas.append(float(a))

        particle_n = len(areas)
        mean_area = float(np.mean(areas)) if areas else 0.0
        size_std = float(np.std(areas)) if areas else 0.0

        ys, xs = np.where(roi)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        cell_h = max(1, (y1 - y0) // 3)
        cell_w = max(1, (x1 - x0) // 3)
        cell_pcts = []
        for gy in range(3):
            for gx in range(3):
                cy0 = y0 + gy * cell_h
                cy1 = y0 + (gy + 1) * cell_h if gy < 2 else y1
                cx0 = x0 + gx * cell_w
                cx1 = x0 + (gx + 1) * cell_w if gx < 2 else x1
                cell_roi = roi[cy0:cy1, cx0:cx1]
                cell_fat = fat[cy0:cy1, cx0:cx1]
                ra = int(np.count_nonzero(cell_roi))
                if ra < 20:
                    continue
                cell_pcts.append(100.0 * int(np.count_nonzero(cell_fat)) / ra)
        uniformity = float(np.std(cell_pcts)) if len(cell_pcts) >= 2 else 0.0

        vis = cut.copy()
        overlay = vis.copy()
        overlay[fat] = (40, 200, 255)
        vis = cv2.addWeighted(vis, 0.55, overlay, 0.45, 0)
        contours_roi, _ = cv2.findContours(
            roi.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(vis, contours_roi, -1, (200, 220, 80), 2)
        for i in range(1, npart):
            if int(pstats[i, cv2.CC_STAT_AREA]) < MIN_PARTICLE_PX:
                continue
            comp = (plabels == i).astype(np.uint8) * 255
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (0, 180, 255), 1)

        map_path = os.path.join(out_dir, f"{prefix}_marbling.png")
        mask_path = os.path.join(out_dir, f"{prefix}_imf_mask.png")
        cv2.imwrite(map_path, vis)
        cv2.imwrite(mask_path, (fat.astype(np.uint8) * 255))

        # heurística é sempre experimental; U-Net treinado deixa de ser quando o
        # recorte é bom e há partículas suficientes.
        if method == METHOD_UNET:
            experimental = fg_frac < 0.05 or particle_n < 1
            citation = "rembg U2-Net; U-Net treinado (dataset próprio)"
        else:
            experimental = True
            citation = "rembg U2-Net; Campos et al. ELCVIA 2020; Jackman DoubleGreen/K-means"

        return {
            "ok": True,
            "imfAreaPercent": round(imf_pct, 3),
            "particleCount": particle_n,
            "meanParticleArea": round(mean_area, 2),
            "particleSizeStd": round(size_std, 2),
            "spatialUniformity": round(uniformity, 3),
            "mapPath": map_path,
            "maskPath": mask_path,
            "cutoutPath": cutout_path,
            "foregroundFrac": round(fg_frac, 4),
            "backgroundRemoved": True,
            "experimental": experimental,
            "method": method,
            "citation": citation,
        }


def main():
    eng = MarblingEngine()
    eng.load()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            send({"ok": False, "error": f"bad json: {e}"})
            continue
        cmd = req.get("cmd")
        try:
            if cmd == "probe":
                send({"ok": True, "available": eng.ok, "detail": eng.detail})
            elif cmd == "shutdown":
                send({"ok": True})
                break
            elif cmd == "marbling":
                if not eng.ok:
                    send({"ok": False, "error": eng.detail or "engine not ready"})
                    continue
                send(
                    eng.analyze(
                        req.get("image", ""),
                        req.get("outDir", "."),
                        req.get("prefix", "m"),
                        view=req.get("view", ""),
                    )
                )
            else:
                send({"ok": False, "error": f"unknown cmd: {cmd}"})
        except Exception as e:
            log(traceback.format_exc())
            send({"ok": False, "error": str(e)})


if __name__ == "__main__":
    main()
