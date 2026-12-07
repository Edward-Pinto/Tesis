"""Paso 4: baricentro de Wasserstein (Sinkhorn debiased, convolucional) de cada pareja.

Script INDEPENDIENTE: define aqui mismo sus rutas y parametros (bloque CONFIG)
e incluye todas las utilidades que necesita. No importa common.py ni config.py.

Mejoras frente al flujo anterior:
  - piso de masa (el fondo oscuro no desaparece del transporte)
  - alineacion afin ECC del par
  - restauracion de intensidad por histogram matching (no se reescala por el maximo)
  - reinyeccion opcional de alta frecuencia
  - QC automatico + metricas (SSIM/PSNR) por imagen sintetica

Entrada : tecnicas/{tecnica}/{AP,PA}/**/*.png  +  pairs/{AP,PA}.csv
Salida  : sinteticas/{tecnica}/{AP,PA}/**/*.png  +  reports/barycenter_{tecnica}.csv

Uso:
    python barycenter.py                     # todas las tecnicas y vistas
    python barycenter.py --reg 5e-4          # regularizacion (difuminado)
    python barycenter.py --detail 0.3 --no-align
    python barycenter.py --limit 5           # solo N parejas por vista (pruebas)
    python barycenter.py --overwrite         # reprocesa aunque la salida exista
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.exposure import match_histograms
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

# =========================================================== CONFIG (editar aqui)
ROOT = Path(__file__).resolve().parents[2]                      # raiz Tesis/
TECH_DIR = ROOT / "data" / "processed" / "tecnicas"             # entrada (paso 2)
PAIRS_DIR = ROOT / "data" / "processed" / "pairs"               # entrada (paso 3)
SYNTH_DIR = ROOT / "data" / "processed" / "sinteticas"          # salida de imagenes
REPORT_DIR = ROOT / "data" / "processed" / "reports"            # salida de reportes

TECHNIQUES = ("clahe", "denoise_clahe", "masked_clahe")
VIEWS = ("AP", "PA")

MASS_FLOOR = 1e-3           # piso de masa: el fondo oscuro no desaparece del transporte
BARY_REG = 5e-4             # regularizacion (coordenadas normalizadas 0-1; ~sigma 4px a 256px)
BARY_ITERS = 300
BARY_TOL = 1e-7
BARY_WEIGHT = 0.5           # peso de la 2a imagen
ALIGN = True                # alineacion afin ECC del par antes del baricentro
DETAIL = 0.0                # 0-1: reinyecta alta frecuencia de la imagen A (0 = desactivado)

# Control de calidad (imagenes 0-255)
QC_MIN_MEAN, QC_MAX_MEAN = 60, 200
QC_MIN_STD = 25
QC_MAX_BLACK = 0.35         # fraccion maxima de pixeles < 10
# =========================================================== utilidades

def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"No se pudo leer {path}")
    return img


def write_png(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise IOError(f"No se pudo escribir {path}")


def quality(img) -> dict:
    return dict(mean=float(img.mean()), std=float(img.std()),
                black_frac=float((img < 10).mean()))


def passes_qc(q: dict) -> bool:
    return (QC_MIN_MEAN <= q["mean"] <= QC_MAX_MEAN
            and q["std"] >= QC_MIN_STD
            and q["black_frac"] <= QC_MAX_BLACK)


def to_mass(img):
    m = img.astype(np.float64) / 255.0 + MASS_FLOOR
    return m / m.sum()


def align_ecc(ref, mov):
    """Alinea mov sobre ref (afin). Si falla o es degenerado, devuelve mov sin cambios."""
    h, w = ref.shape
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5)
    try:
        _, warp = cv2.findTransformECC(ref.astype(np.float32) / 255, mov.astype(np.float32) / 255,
                                       warp, cv2.MOTION_AFFINE, crit, None, 5)
    except cv2.error:
        return mov
    if not 0.7 < abs(np.linalg.det(warp[:, :2])) < 1.4:
        return mov
    return cv2.warpAffine(mov, warp, (w, h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def wasserstein_barycenter(a, b, weight, reg):
    """Baricentro de Wasserstein debiased (Janati et al. 2020) con nucleo gaussiano separable.

    Equivale al Sinkhorn convolucional de POT, pero la convolucion se hace con cv2.GaussianBlur
    (mucho mas rapido). El nucleo exp(-d^2/reg) en coordenadas normalizadas [0,1]
    corresponde a una gaussiana de sigma = (N-1)*sqrt(reg/2) pixeles.
    """
    A = [to_mass(a), to_mass(b)]
    lam = [1.0 - weight, weight]
    sigma = (max(a.shape) - 1) * np.sqrt(reg / 2.0)
    tiny = 1e-300

    def K(x):
        return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)

    v = [np.ones_like(A[0]) for _ in A]
    d = np.ones_like(A[0])
    bar = np.full_like(A[0], 1.0 / A[0].size)
    for _ in range(BARY_ITERS):
        old = bar / bar.sum()
        Ku = []
        for k in range(2):
            u = A[k] / np.maximum(K(v[k]), tiny)
            Ku.append(np.maximum(K(u), tiny))
        bar = d * np.exp(sum(l * np.log(x) for l, x in zip(lam, Ku)))   # media geometrica + debiasing
        d = np.sqrt(d * bar / np.maximum(K(d), tiny))
        v = [bar / x for x in Ku]
        if np.abs(bar / bar.sum() - old).sum() < BARY_TOL:
            break
    return bar / bar.sum()


def restore_intensity(bar, a, b, detail):
    """Lleva el baricentro (masa) al rango/distribucion de las originales."""
    bar = (bar - bar.min()) / (bar.max() - bar.min() + 1e-12)
    ref = (a.astype(np.float32) + b.astype(np.float32)) / 2
    out = match_histograms(bar.astype(np.float32), ref)
    if detail > 0:
        hf = a.astype(np.float32) - cv2.GaussianBlur(a.astype(np.float32), (0, 0), 3)
        out = out + detail * hf
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--techniques", nargs="+", default=list(TECHNIQUES))
    ap.add_argument("--views", nargs="+", default=list(VIEWS))
    ap.add_argument("--reg", type=float, default=BARY_REG)
    ap.add_argument("--weight", type=float, default=BARY_WEIGHT)
    ap.add_argument("--detail", type=float, default=DETAIL)
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="procesa solo N parejas por vista (pruebas)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for tech in args.techniques:
        rows = []
        for view in args.views:
            csv = PAIRS_DIR / f"{view}.csv"
            if not csv.exists():
                print(f"[AVISO] falta {csv}; ejecuta pairs.py")
                continue
            pairs = pd.read_csv(csv)
            if args.limit:
                pairs = pairs.head(args.limit)
            for r in tqdm(pairs.itertuples(), total=len(pairs), desc=f"bary {tech} {view}"):
                pa, pb = Path(r.a), Path(r.b)
                out = SYNTH_DIR / tech / view / pa.parent / f"{pa.stem}__{pb.stem}.png"
                row = dict(tecnica=tech, vista=view, a=r.a, b=r.b)
                if out.exists() and not args.overwrite:
                    continue
                try:
                    a = read_gray(TECH_DIR / tech / view / pa)
                    b = read_gray(TECH_DIR / tech / view / pb)
                    if not (args.no_align or not ALIGN):
                        b = align_ecc(a, b)
                    bar = wasserstein_barycenter(a, b, args.weight, args.reg)
                    syn = restore_intensity(bar, a, b, args.detail)
                    q = quality(syn)
                    row.update(q)
                    row.update(ssim_a=ssim(syn, a, data_range=255), ssim_b=ssim(syn, b, data_range=255),
                               psnr_a=psnr(a, syn, data_range=255), psnr_b=psnr(b, syn, data_range=255))
                    if passes_qc(q):
                        write_png(out, syn)
                        row["estado"] = "ok"
                    else:
                        row["estado"] = "descartada_qc"
                except Exception as e:
                    row["estado"] = f"error: {e}"
                rows.append(row)
        if rows:
            path = REPORT_DIR / f"barycenter_{tech}.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"[{tech}] reporte -> {path}")


if __name__ == "__main__":
    main()