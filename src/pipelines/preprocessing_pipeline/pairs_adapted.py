"""Paso 3 (adaptado): empareja imágenes desde stage_2 (base) -> genera CSVs en stage_4.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(r"E:\Tesis")
BASE_DIR = ROOT / "results" / "preprocessing_pipeline" / "stage_2"
STAGE4   = ROOT / "results" / "preprocessing_pipeline" / "stage_4"
VIEWS=("AP","PA")
GROUP="parent"; MIN_SCORE=0.6; THUMB_SIZE=64
QC_MIN_MEAN,QC_MAX_MEAN=60,200; QC_MIN_STD=25; QC_MAX_BLACK=0.35

def iter_images(folder): return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower()==".png")
def read_gray(p):
    img=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
    if img is None: raise IOError(f"No se pudo leer {p}")
    return img
def quality(img): return dict(mean=float(img.mean()),std=float(img.std()),black_frac=float((img<10).mean()))
def passes_qc(q): return (QC_MIN_MEAN<=q["mean"]<=QC_MAX_MEAN and q["std"]>=QC_MIN_STD and q["black_frac"]<=QC_MAX_BLACK)
def thumb(img):
    t=cv2.resize(img,(THUMB_SIZE,THUMB_SIZE),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t-=t.mean(); return t/(np.linalg.norm(t)+1e-8)
def greedy_match(T,min_score):
    n=len(T); S=T@T.T; iu,ju=np.triu_indices(n,1); vals=S[iu,ju]; used=np.zeros(n,bool); out=[]
    for k in np.argsort(-vals):
        if vals[k]<min_score: break
        i,j=int(iu[k]),int(ju[k])
        if used[i] or used[j]: continue
        used[i]=used[j]=True; out.append((i,j,float(vals[k])))
        if used.all(): break
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--group",choices=["parent","none"],default=GROUP)
    ap.add_argument("--min-score",type=float,default=MIN_SCORE)
    args=ap.parse_args()
    STAGE4.mkdir(parents=True,exist_ok=True)
    for view in VIEWS:
        src=BASE_DIR/view
        if not src.exists(): print(f"[AVISO] falta {src}"); continue
        groups={}; dropped=0
        for f in tqdm(iter_images(src),desc=f"pairs {view}"):
            try: img=read_gray(f)
            except: continue
            if not passes_qc(quality(img)): dropped+=1; continue
            rel=f.relative_to(src); key=str(rel.parent) if args.group=="parent" else ""
            groups.setdefault(key,[]).append((rel,thumb(img)))
        rows=[]
        for key,items in groups.items():
            if len(items)<2: continue
            T=np.stack([t for _,t in items])
            for i,j,s in greedy_match(T,args.min_score):
                rows.append(dict(a=items[i][0].as_posix(),b=items[j][0].as_posix(),group=key,score=round(s,4)))
        df=pd.DataFrame(rows,columns=["a","b","group","score"])
        df.to_csv(STAGE4/f"{view}.csv",index=False)
        print(f"[pairs] {view}: {len(df)} parejas | QC drop {dropped}")
if __name__=="__main__": main()
