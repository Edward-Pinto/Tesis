"""Paso 2: aplica las tecnicas de realce a base/ -> tecnicas/{tecnica}/{vista}/.

Script INDEPENDIENTE: define aqui mismo sus rutas, tecnicas y parametros
(bloque CONFIG) e incluye todas las utilidades que necesita. No importa
common.py ni config.py.

Entrada : base/{AP,PA}/**/*.png
Salida  : tecnicas/{clahe,denoise_clahe,masked_clahe}/{AP,PA}/**/*.png

Uso:
    python techniques.py                 # las 3 tecnicas
    python techniques.py --only clahe    # solo una
    python techniques.py --overwrite     # reprocesa aunque la salida exista
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# =========================================================== CONFIG (editar aqui)
ROOT = Path(__file__).resolve().parents[2]                  # raiz Tesis/
BASE_DIR = ROOT / "data" / "processed" / "base"             # entrada (paso 1)
TECH_DIR = ROOT / "data" / "processed" / "tecnicas"         # salida
VIEWS = ("AP", "PA")
TECHNIQUES = ("clahe", "denoise_clahe", "masked_clahe")

CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
BILATERAL = dict(d=5, sigmaColor=50, sigmaSpace=50)   # denoise suave, antes de CLAHE
CROP_THR = 15                 # umbral (0-255) de "cuerpo" vs fondo
BRIGHT_PCT = 97               # percentil sobre el cuerpo que define la zona brillante (diafragma)
MORPH_KERNEL = (15, 15)       # cierre morfologico de la zona brillante
INPAINT_RADIUS = 7            # relleno sin ceros duros
# =========================================================== utilidades

def iter_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() == ".png")


def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"No se pudo leer {path}")
    return img


def write_png(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise IOError(f"No se pudo escribir {path}")


def clahe(img: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE).apply(img)


def denoise(img: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(img, **BILATERAL)


def fill_bright_region(img: np.ndarray) -> np.ndarray:
    """Sustituye la zona muy brillante (diafragma) por inpainting, sin dejar ceros duros."""
    body = img > CROP_THR
    if body.sum() < 100:
        return img
    thr = np.percentile(img[body], BRIGHT_PCT)
    bright = (img >= thr).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, k)
    return cv2.inpaint(img, bright, INPAINT_RADIUS, cv2.INPAINT_TELEA)


def t_clahe(img):
    return clahe(img)


def t_denoise_clahe(img):
    return clahe(denoise(img))          # primero denoise, luego CLAHE


def t_masked_clahe(img):
    return clahe(fill_bright_region(img))


TECHNIQUE_FUNCS = {
    "clahe": t_clahe,
    "denoise_clahe": t_denoise_clahe,
    "masked_clahe": t_masked_clahe,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", choices=list(TECHNIQUE_FUNCS), default=list(TECHNIQUES))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    for tech in args.only:
        fn = TECHNIQUE_FUNCS[tech]
        ok = skipped = failed = 0
        for view in VIEWS:
            src = BASE_DIR / view
            for f in tqdm(iter_images(src), desc=f"{tech} {view}"):
                out = TECH_DIR / tech / view / f.relative_to(src)
                if out.exists() and not args.overwrite:
                    skipped += 1
                    continue
                try:
                    write_png(out, fn(read_gray(f)))
                    ok += 1
                except Exception as e:
                    failed += 1
                    print(f"  [ERROR] {f.name}: {e}")
        print(f"[{tech}] ok={ok} omitidas={skipped} errores={failed}")


if __name__ == "__main__":
    main()