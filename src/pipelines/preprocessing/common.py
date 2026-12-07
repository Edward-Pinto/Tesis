"""Utilidades comunes para el preprocesamiento de radiografías (.dcm).

Estructura esperada (relativa a la raíz del proyecto, la carpeta Tesis):
    Tesis/data/processed/split_recorted/{AP,PA}/**/*.dcm      (entrada)
    Tesis/data/processed/tecnicas/{tecnica}/{AP,PA}/**/*.png   (salida)
    Tesis/src/preprocessing/*.py                                (estos scripts)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pydicom

# Tesis/src/preprocessing/common.py -> parents[2] = Tesis
ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "processed" / "split_recorted"
OUTPUT_DIR = ROOT / "data" / "processed" / "tecnicas"
VIEWS = ("AP", "PA")

# Parámetros de las técnicas
GAUSS_KERNEL = (5, 5)
BILATERAL = dict(d=5, sigmaColor=75, sigmaSpace=75)
MASK_FACTOR = 0.9                 # umbral = min + 0.9 * (max - min)
MORPH_KERNEL = (15, 15)           # tamaño del cierre morfológico (elección propia)


# ---------------------------------------------------------------- lectura DICOM
def load_dicom_as_uint8(path: Path) -> np.ndarray:
    """Lee un .dcm y lo devuelve como imagen 2D uint8 (0-255), estilo MONOCHROME2."""
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)

    if arr.ndim == 3:                       # RGB o multiframe
        arr = arr.mean(axis=-1) if arr.shape[-1] in (3, 4) else arr[0]

    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + intercept

    # MONOCHROME1: 0 = blanco -> se invierte para unificar el contraste
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() + arr.min() - arr

    mn, mx = float(arr.min()), float(arr.max())
    if mx == mn:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.round((arr - mn) / (mx - mn) * 255).astype(np.uint8)


# ------------------------------------------------------------------- técnicas
def hist_eq(img: np.ndarray) -> np.ndarray:
    return cv2.equalizeHist(img)


def gaussian(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, GAUSS_KERNEL, 0)


def bilateral(img: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(img, **BILATERAL)


def adaptive_mask(img: np.ndarray):
    """Elimina la región brillante (diafragma).

    Devuelve (imagen con la región a 0, máscara de píxeles conservados 255/0).
    """
    mn, mx = int(img.min()), int(img.max())
    thr = mn + MASK_FACTOR * (mx - mn)
    _, bright = cv2.threshold(img, thr, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    keep = cv2.bitwise_not(bright)
    return cv2.bitwise_and(img, img, mask=keep), keep


def hist_eq_masked(img: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Ecualiza usando solo los píxeles conservados, para que la zona
    enmascarada (negra) no distorsione el histograma."""
    valid = img[keep > 0]
    if valid.size == 0:
        return img
    hist = np.bincount(valid, minlength=256).astype(np.float64)
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0][0]
    if cdf[-1] == cdf_min:
        return img
    lut = np.round((cdf - cdf_min) / (cdf[-1] - cdf_min) * 255).clip(0, 255).astype(np.uint8)
    out = lut[img]
    out[keep == 0] = 0
    return out


def masking_eq_gaussian(img: np.ndarray) -> np.ndarray:
    masked, keep = adaptive_mask(img)
    return gaussian(hist_eq_masked(masked, keep))


# ------------------------------------------------------------------- ejecución
def run(technique: str, fn) -> None:
    """Aplica fn a todos los .dcm de AP y PA y guarda PNG en tecnicas/{technique}/{vista}/."""
    parser = argparse.ArgumentParser(description=f"Técnica: {technique}")
    parser.add_argument("--overwrite", action="store_true",
                        help="Reprocesa aunque la imagen de salida ya exista")
    args = parser.parse_args()

    ok = skipped = failed = 0
    for view in VIEWS:
        src_dir = INPUT_DIR / view
        if not src_dir.exists():
            print(f"[AVISO] No existe {src_dir}")
            continue
        files = sorted(p for p in src_dir.rglob("*") if p.suffix.lower() == ".dcm")
        print(f"[{technique}] {view}: {len(files)} archivos")

        for f in files:
            out_path = (OUTPUT_DIR / technique / view / f.relative_to(src_dir)).with_suffix(".png")
            if out_path.exists() and not args.overwrite:
                skipped += 1
                continue
            try:
                result = fn(load_dicom_as_uint8(f))
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(out_path), result):
                    raise IOError("cv2.imwrite devolvió False")
                ok += 1
            except Exception as e:
                failed += 1
                print(f"  [ERROR] {f.name}: {e}")

    print(f"[{technique}] listo -> {OUTPUT_DIR / technique} | ok={ok} omitidas={skipped} errores={failed}")


def hist_eq_gaussian(img: np.ndarray) -> np.ndarray:
    return gaussian(hist_eq(img))


def hist_eq_bilateral(img: np.ndarray) -> np.ndarray:
    return bilateral(hist_eq(img))
