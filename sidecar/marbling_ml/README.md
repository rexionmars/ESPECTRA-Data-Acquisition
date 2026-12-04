# Marbling — treino de modelo de IMF (SAM2-assisted → U-Net)

Toolkit para treinar um modelo **próprio** de segmentação de gordura
intramuscular (IMF) em imagens de corte (ribeye/loin/beef), substituindo a
heurística por um modelo aprendido — o caminho defensável para a tese.

O app usa o modelo **automaticamente** assim que o arquivo
`model/weights/marbling_unet.pth` existir. Sem ele, cai na heurística. Nada no
Go/React precisa mudar.

## Visão geral do fluxo

```
cortes brutos ─▶ prelabel.py ─▶ dataset/marbling/{images,masks,preview}
                (rembg/SAM2 p/ ROI + heurística p/ semente da gordura)
                              │
                    você CORRIGE as máscaras (branco = gordura)
                              │
                              ▼
                          train.py ─▶ model/weights/marbling_unet.pth
                              │
                          evaluate.py (Dice/IoU + erro de IMF% + overlays)
                              │
                              ▼
              o sidecar marbling.py passa a usar o U-Net
```

## Pré-requisitos

Use o mesmo `.venv` do projeto (já tem torch, opencv, numpy, rembg):

```bash
uv pip install --python .venv/bin/python -r sidecar/requirements.txt
```

SAM2 é **opcional** (melhora o ROI/músculo na rotulagem). Para ligar:

```bash
pip install "git+https://github.com/facebookresearch/sam2.git"
# baixe um checkpoint, ex.: sam2.1_hiera_small.pt (+ o .yaml de config)
export SAM2_CKPT=/caminho/sam2.1_hiera_small.pt
export SAM2_CFG=/caminho/sam2.1_hiera_s.yaml
```

## Passo 1 — Pré-rotular

```bash
cd sidecar/marbling_ml
python prelabel.py --in /caminho/para/cortes_brutos
# com SAM2: acrescente --sam2-ckpt $SAM2_CKPT --sam2-cfg $SAM2_CFG
```

Gera em `dataset/marbling/`:
- `images/<name>.png` — corte recortado sobre preto (entrada do U-Net)
- `masks/<name>.png` — máscara **candidata** de gordura (ponto de partida)
- `preview/<name>.png` — overlay para inspeção rápida

## Passo 2 — Corrigir as máscaras (o passo que importa)

Abra cada `masks/<name>.png` num editor (GIMP, Photoshop, Krita ou Label Studio)
e ajuste: **branco (255) = gordura intramuscular, preto (0) = resto**. A
qualidade do modelo é limitada pela qualidade dessas máscaras. Comece com
~30–80 cortes bem anotados; dá pra crescer depois.

## Passo 3 — Treinar

```bash
cd sidecar/marbling_ml
python train.py --epochs 120 --batch 4
```

Salva o melhor checkpoint (por Dice de validação) em
`model/weights/marbling_unet.pth`.

## Passo 4 — Avaliar

```bash
python evaluate.py
```

Reporta Dice, IoU e **erro absoluto de IMF%** (a métrica que o app usa) num
holdout, e grava overlays lado-a-lado (GT verde | predição laranja) em
`eval_out/`.

## Passo 5 — Usar no app

Nada a fazer: reinicie o `wails dev`. O sidecar detecta o `.pth` (via
`CARCASS_MODEL_DIR`) e o `probe` passa a reportar `rembg_unet`. Cada análise
retorna `"method": "rembg_unet"`.

## Notas

- Arquitetura: U-Net leve (base=32, 4 níveis), entrada 512×512, saída binária.
  A definição vive em `unet.py` **e** embarcada em `../marbling.py`. Se mudar
  uma, mude a outra (mesma arquitetura, senão o `load_state_dict` falha).
- Perda: BCE + Dice (gordura é minoria dos pixels).
- Não é grau comercial (BMS/USDA) — é % de área de IMF + estatística de partículas.
