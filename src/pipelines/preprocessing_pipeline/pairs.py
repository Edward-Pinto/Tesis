"""Paso 3: empareja imagenes de la misma vista (y misma carpeta/clase) por similitud.

Script INDEPENDIENTE: define aqui mismo sus rutas y parametros (bloque CONFIG)
e incluye todas las utilidades que necesita. No importa common.py ni config.py.

Se calcula UNA sola vez sobre base/, asi las 3 tecnicas usan las mismas parejas
y la comparacion entre ellas es justa.

Entrada : base/{AP,PA}/**/*.png
Salida  : pairs/{AP,PA}.csv

Uso:
    python pairs.py                  # empareja dentro de la misma subcarpeta
    python pairs.py --group none     # ignora las subcarpetas
    python pairs.py --min-score 0.5  # umbral de correlacion minima
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# =========================================================== CONFIG (editar aqui)
ROOT = Path(__file__).resolve().parents[2]                  # raiz Tesis/
BASE_DIR = ROOT / "data" / "processed" / "base"             # entrada (paso 1)
PAIRS_DIR = ROOT / "data" / "processed" / "pairs"           # salida
VIEWS = ("AP", "PA")

GROUP = "parent"        # "parent": solo empareja dentro de la misma subcarpeta
MIN_SCORE = 0.6         # correlacion minima del par
THUMB_SIZE = 64         # tamano del thumbnail para estimar la similitud

# Control de calidad (imagenes 0-255)
QC_MIN_MEAN, QC_MAX_MEAN = 60, 200
QC_MIN_STD = 25
QC_MAX_BLACK = 0.35     # fraccion maxima de pixeles < 10
# =========================================================== utilidades

def iter_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() == ".png")


def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"No se pudo leer {path}")
    return img


def quality(img) -> dict:
    return dict(mean=float(img.mean()), std=float(img.std()),
                black_frac=float((img < 10).mean()))


def passes_qc(q: dict) -> bool:
    return (QC_MIN_MEAN <= q["mean"] <= QC_MAX_MEAN
            and q["std"] >= QC_MIN_STD
            and q["black_frac"] <= QC_MAX_BLACK)


def thumb(img):
    t = cv2.resize(img, (THUMB_SIZE, THUMB_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-8)


def greedy_match(T, min_score):
    n = len(T)
    S = T @ T.T
    iu, ju = np.triu_indices(n, 1)
    vals = S[iu, ju]
    used = np.zeros(n, bool)
    out = []
    for k in np.argsort(-vals):
        if vals[k] < min_score:
            break
        i, j = int(iu[k]), int(ju[k])
        if used[i] or used[j]:
            continue
        used[i] = used[j] = True
        out.append((i, j, float(vals[k])))
        if used.all():
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", choices=["parent", "none"], default=GROUP,
                    help="parent: solo empareja dentro de la misma subcarpeta (p. ej. clase/diagnostico)")
    ap.add_argument("--min-score", type=float, default=MIN_SCORE, help="correlacion minima del par")
    args = ap.parse_args()

    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    for view in VIEWS:
        src = BASE_DIR / view
        groups, dropped = {}, 0
        for f in iter_images(src):
            img = read_gray(f)
            if not passes_qc(quality(img)):
                dropped += 1
                continue
            rel = f.relative_to(src)
            key = str(rel.parent) if args.group == "parent" else ""
            groups.setdefault(key, []).append((rel, thumb(img)))

        rows = []
        for key, items in groups.items():
            if len(items) < 2:
                continue
            T = np.stack([t for _, t in items])
            for i, j, s in greedy_match(T, args.min_score):
                rows.append(dict(a=items[i][0].as_posix(), b=items[j][0].as_posix(),
                                 group=key, score=round(s, 4)))
        df = pd.DataFrame(rows, columns=["a", "b", "group", "score"])
        df.to_csv(PAIRS_DIR / f"{view}.csv", index=False)
        print(f"[pairs] {view}: {len(df)} parejas | descartadas por QC: {dropped}")


if __name__ == "__main__":
    main()