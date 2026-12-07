"""Paso 1 (adaptado): DICOM -> PNG normalizado -> recorte -> tamaño común.
Entrada:  results/preprocessing_pipeline/stage_1/{AP,PA}/**/*.dcm
Salida:   results/preprocessing_pipeline/stage_2/{AP,PA}/**/*.png
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(r"E:\Tesis")
INPUT_DIR = ROOT / "results" / "preprocessing_pipeline" / "stage_1"
BASE_DIR  = ROOT / "results" / "preprocessing_pipeline" / "stage_2"
VIEWS = ("AP", "PA")

IMG_SIZE = 256
P_LOW, P_HIGH = 0.5, 99.5
CROP_THR = 15
CROP_MARGIN = 0.02

def iter_dicoms(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() == ".dcm")

def write_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise IOError(f"No se pudo escribir {path}")

def load_dicom_as_uint8(path: Path) -> np.ndarray:
    import pydicom
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1) if arr.shape[-1] in (3,4) else arr[0]
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + intercept
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() + arr.min() - arr
    lo, hi = np.percentile(arr, (P_LOW, P_HIGH))
    if hi <= lo:
        return np.zeros(arr.shape, np.uint8)
    arr = np.clip(arr, lo, hi)
    return np.round((arr - lo) / (hi - lo) * 255).astype(np.uint8)

def crop_to_content(img: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (5,5), 0)
    mask = (blur > CROP_THR).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return img
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x,y,w,h = (int(v) for v in stats[i,:4])
    m = int(CROP_MARGIN * max(w,h))
    H,W = img.shape
    return img[max(y-m,0):min(y+h+m,H), max(x-m,0):min(x+w+m,W)]

def resize_pad(img: np.ndarray, size: int) -> np.ndarray:
    h,w = img.shape
    s = size/max(h,w)
    nh,nw = max(1,round(h*s)), max(1,round(w*s))
    out = cv2.resize(img, (nw,nh), interpolation=cv2.INTER_AREA)
    pad_val = int(np.percentile(out,1))
    top,left = (size-nh)//2, (size-nw)//2
    return cv2.copyMakeBorder(out, top, size-nh-top, left, size-nw-left,
                             cv2.BORDER_CONSTANT, value=pad_val)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--size", type=int, default=IMG_SIZE)
    ap.add_argument("--views", nargs="+", default=list(VIEWS))
    args = ap.parse_args()
    ok=skipped=failed=0
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    for view in args.views:
        src = INPUT_DIR / view
        if not src.exists():
            print(f"[AVISO] No existe {src}")
            continue
        for f in tqdm(iter_dicoms(src), desc=f"prepare_adapted {view}"):
            out = (BASE_DIR / view / f.relative_to(src)).with_suffix(".png")
            if out.exists() and not args.overwrite:
                skipped+=1; continue
            try:
                img = resize_pad(crop_to_content(load_dicom_as_uint8(f)), args.size)
                write_png(out, img); ok+=1
            except Exception as e:
                failed+=1; print(f"  [ERROR] {f.name}: {e}")
    print(f"[prepare_adapted] ok={ok} omitidas={skipped} errores={failed} -> {BASE_DIR}")

if __name__ == "__main__":
    main()
