"""Paso 2 (adaptado): aplica técnicas de realce desde stage_2 -> stage_3.
Entrada:  results/preprocessing_pipeline/stage_2/{AP,PA}/**/*.png
Salida:   results/preprocessing_pipeline/stage_3/{tecnica}/{AP,PA}/**/*.png
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(r"E:\Tesis")
BASE_DIR = ROOT / "results" / "preprocessing_pipeline" / "stage_2"
TECH_DIR = ROOT / "results" / "preprocessing_pipeline" / "stage_3"
VIEWS = ("AP","PA")
TECHNIQUES = ("clahe","denoise_clahe","masked_clahe")

CLAHE_CLIP=2.0; CLAHE_TILE=(8,8)
BILATERAL=dict(d=5,sigmaColor=50,sigmaSpace=50)
CROP_THR=15; BRIGHT_PCT=97; MORPH_KERNEL=(15,15); INPAINT_RADIUS=7

def iter_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower()==".png")
def read_gray(p):
    img=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
    if img is None: raise IOError(f"No se pudo leer {p}")
    return img
def write_png(p,img):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(p),img): raise IOError(f"No se pudo escribir {p}")

clahe=lambda img: cv2.createCLAHE(clipLimit=CLAHE_CLIP,tileGridSize=CLAHE_TILE).apply(img)
denoise=lambda img: cv2.bilateralFilter(img,**BILATERAL)
def fill_bright(img):
    body=img>CROP_THR
    if body.sum()<100: return img
    thr=np.percentile(img[body],BRIGHT_PCT)
    bright=(img>=thr).astype(np.uint8)*255
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,MORPH_KERNEL)
    bright=cv2.morphologyEx(bright,cv2.MORPH_CLOSE,k)
    return cv2.inpaint(img,bright,INPAINT_RADIUS,cv2.INPAINT_TELEA)
TECHNIQUE_FUNCS={"clahe":lambda i:clahe(i),"denoise_clahe":lambda i:clahe(denoise(i)),"masked_clahe":lambda i:clahe(fill_bright(i))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--only",nargs="+",choices=list(TECHNIQUE_FUNCS),default=list(TECHNIQUES))
    ap.add_argument("--overwrite",action="store_true")
    args=ap.parse_args()
    TECH_DIR.mkdir(parents=True,exist_ok=True)
    for tech in args.only:
        fn=TECHNIQUE_FUNCS[tech]; ok=skipped=failed=0
        for view in VIEWS:
            src=BASE_DIR/view
            if not src.exists(): continue
            for f in tqdm(iter_images(src),desc=f"{tech} {view}"):
                out=TECH_DIR/tech/view/f.relative_to(src)
                if out.exists() and not args.overwrite: skipped+=1; continue
                try: write_png(out,fn(read_gray(f))); ok+=1
                except Exception as e: failed+=1; print(f"  [ERR] {f.name}: {e}")
        print(f"[{tech}] ok={ok} skip={skipped} err={failed}")
if __name__=="__main__": main()
