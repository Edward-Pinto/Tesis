"""Paso 4 (adaptado): baricentro desde técnicas (stage_3) + pares (stage_4) -> sinteticas en stage_5, reportes en stage_6.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from skimage.exposure import match_histograms
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from tqdm import tqdm

ROOT = Path(r"E:\Tesis")
TECH_DIR   = ROOT / "results" / "preprocessing_pipeline" / "stage_3"
PAIRS_DIR  = ROOT / "results" / "preprocessing_pipeline" / "stage_4"
SYNTH_DIR  = ROOT / "results" / "preprocessing_pipeline" / "stage_5"
REPORT_DIR = ROOT / "results" / "preprocessing_pipeline" / "stage_6"

TECHNIQUES=("clahe","denoise_clahe","masked_clahe"); VIEWS=("AP","PA")
MASS_FLOOR=1e-3; BARY_REG=5e-4; BARY_ITERS=300; BARY_TOL=1e-7; BARY_WEIGHT=0.5
ALIGN=True; DETAIL=0.0
QC_MIN_MEAN,QC_MAX_MEAN=60,200; QC_MIN_STD=25; QC_MAX_BLACK=0.35

def read_gray(p):
    img=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
    if img is None: raise IOError(f"No se pudo leer {p}")
    return img
def write_png(p,img):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(p),img): raise IOError(f"No se pudo escribir {p}")
def quality(img): return dict(mean=float(img.mean()),std=float(img.std()),black_frac=float((img<10).mean()))
def passes_qc(q): return (QC_MIN_MEAN<=q["mean"]<=QC_MAX_MEAN and q["std"]>=QC_MIN_STD and q["black_frac"]<=QC_MAX_BLACK)
def to_mass(img):
    m=img.astype(np.float64)/255.0+MASS_FLOOR; return m/m.sum()
def align_ecc(ref,mov):
    h,w=ref.shape; warp=np.eye(2,3,dtype=np.float32); crit=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,200,1e-5)
    try:
        _,warp=cv2.findTransformECC(ref.astype(np.float32)/255,mov.astype(np.float32)/255,warp,cv2.MOTION_AFFINE,crit,None,5)
    except cv2.error: return mov
    if not 0.7<abs(np.linalg.det(warp[:,:2]))<1.4: return mov
    return cv2.warpAffine(mov,warp,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
def wasserstein_barycenter(a,b,weight,reg):
    A=[to_mass(a),to_mass(b)]; lam=[1-weight,weight]
    sigma=(max(a.shape)-1)*np.sqrt(reg/2.0); tiny=1e-300
    def K(x): return cv2.GaussianBlur(x,(0,0),sigma,borderType=cv2.BORDER_CONSTANT)
    v=[np.ones_like(A[0]) for _ in A]; d=np.ones_like(A[0]); bar=np.full_like(A[0],1.0/A[0].size)
    for _ in range(BARY_ITERS):
        old=bar/bar.sum()
        Ku=[]
        for k in range(2):
            u=A[k]/np.maximum(K(v[k]),tiny); Ku.append(np.maximum(K(u),tiny))
        bar=d*np.exp(sum(l*np.log(x) for l,x in zip(lam,Ku)))
        d=np.sqrt(d*bar/np.maximum(K(d),tiny))
        v=[bar/x for x in Ku]
        if np.abs(bar/bar.sum()-old).sum()<BARY_TOL: break
    return bar/bar.sum()
def restore_intensity(bar,a,b,detail):
    bar=(bar-bar.min())/(bar.max()-bar.min()+1e-12)
    ref=(a.astype(np.float32)+b.astype(np.float32))/2
    out=match_histograms(bar.astype(np.float32),ref)
    if detail>0:
        hf=a.astype(np.float32)-cv2.GaussianBlur(a.astype(np.float32),(0,0),3); out=out+detail*hf
    return np.clip(np.round(out),0,255).astype(np.uint8)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--techniques",nargs="+",default=list(TECHNIQUES))
    ap.add_argument("--views",nargs="+",default=list(VIEWS))
    ap.add_argument("--reg",type=float,default=BARY_REG)
    ap.add_argument("--weight",type=float,default=BARY_WEIGHT)
    ap.add_argument("--detail",type=float,default=DETAIL)
    ap.add_argument("--no-align",action="store_true")
    ap.add_argument("--limit",type=int,default=0)
    ap.add_argument("--overwrite",action="store_true")
    args=ap.parse_args()
    REPORT_DIR.mkdir(parents=True,exist_ok=True); SYNTH_DIR.mkdir(parents=True,exist_ok=True)
    for tech in args.techniques:
        rows=[]
        for view in args.views:
            csv=PAIRS_DIR/f"{view}.csv"
            if not csv.exists(): print(f"[AVISO] falta {csv} (ejecuta pairs_adapted)"); continue
            pairs=pd.read_csv(csv)
            if args.limit: pairs=pairs.head(args.limit)
            for r in tqdm(pairs.itertuples(),total=len(pairs),desc=f"bary {tech} {view}"):
                pa,pb=Path(r.a),Path(r.b)
                out=SYNTH_DIR/tech/view/pa.parent/f"{pa.stem}__{pb.stem}.png"
                row=dict(tecnica=tech,vista=view,a=r.a,b=r.b)
                if out.exists() and not args.overwrite: continue
                try:
                    a=read_gray(TECH_DIR/tech/view/pa); b=read_gray(TECH_DIR/tech/view/pb)
                    if ALIGN and not args.no_align: b=align_ecc(a,b)
                    bar=wasserstein_barycenter(a,b,args.weight,args.reg)
                    syn=restore_intensity(bar,a,b,args.detail)
                    q=quality(syn); row.update(q)
                    row.update(ssim_a=ssim(syn,a,data_range=255),ssim_b=ssim(syn,b,data_range=255),
                               psnr_a=psnr(a,syn,data_range=255),psnr_b=psnr(b,syn,data_range=255))
                    if passes_qc(q): write_png(out,syn); row["estado"]="ok"
                    else: row["estado"]="descartada_qc"
                except Exception as e: row["estado"]=f"error: {e}"
                rows.append(row)
        if rows:
            pd.DataFrame(rows).to_csv(REPORT_DIR/f"barycenter_{tech}.csv",index=False)
            print(f"[{tech}] reporte -> {REPORT_DIR/f'barycenter_{tech}.csv'}")
if __name__=="__main__": main()
