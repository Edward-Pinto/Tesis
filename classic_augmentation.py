#!/usr/bin/env python3
"""

Toma radiografias DICOM de la clase objetivo (por defecto neumonia, Target=1),
genera N imagenes aumentadas y las guarda en PNG aparte, listas para el modelo.
Tambien guarda un manifiesto CSV con el origen y los parametros de cada imagen,
y un config.json con la configuracion usada.

Uso:
    python classic_augmentation.py --dicom-dir rsna-pneumonia-detection-challenge/stage_2_train_images --labels rsna-pneumonia-detection-challenge/stage_2_train_labels.csv --salida aumentadas_ros --n 1000

Dependencias: pip install pydicom opencv-python numpy pandas
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom


N_GENERAR = 100         # Numero fijo de imagenes a generar
CLASE_OBJETIVO = 1        # 1 = neumonia (minoritaria)
TAMANO = 224              # 224, 196 o 128 segun lo que aguante el hardware
ECUALIZAR = True          # Ecualizacion de histograma (igual que la rama de baricentros)
SEMILLA = 42
PERMITIR_FLIP_H = False   # Apagado por defecto: invierte la anatomía (corazon)

ROT_MAX = 10              # grados, 
TRASL_MAX = 0.05          # fraccion del ancho/alto, 
ZOOM_RANGO = (0.90, 1.10)
CONTRASTE_RANGO = (0.90, 1.10)
BRILLO_MAX = 0.10         # fraccion de 255, 


def leer_dicom(ruta: Path) -> np.ndarray:
    """Lee un DICOM y lo devuelve en escala de grises uint8 [0, 255]."""
    ds = pydicom.dcmread(str(ruta))
    img = ds.pixel_array.astype(np.float32)
    img = img * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
    img -= img.min()
    if img.max() > 0:
        img /= img.max()
    img = (img * 255).astype(np.uint8)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        img = 255 - img
    return img


def preprocesar(img: np.ndarray, tamano: int, ecualizar: bool) -> np.ndarray:
    img = cv2.resize(img, (tamano, tamano), interpolation=cv2.INTER_AREA)
    if ecualizar:
        img = cv2.equalizeHist(img)
    return img


def aumentar(img: np.ndarray, rng: random.Random, flip_h: bool):
    """Aplica una transformacion aleatoria conservadora y devuelve (imagen, parámetros)."""
    h, w = img.shape
    angulo = rng.uniform(-ROT_MAX, ROT_MAX)
    escala = rng.uniform(*ZOOM_RANGO)
    tx = rng.uniform(-TRASL_MAX, TRASL_MAX) * w
    ty = rng.uniform(-TRASL_MAX, TRASL_MAX) * h

    M = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, escala)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    flip = flip_h and rng.random() < 0.5
    if flip:
        out = cv2.flip(out, 1)

    contraste = rng.uniform(*CONTRASTE_RANGO)
    brillo = rng.uniform(-BRILLO_MAX, BRILLO_MAX) * 255
    f = out.astype(np.float32)
    media = f.mean()
    out = np.clip((f - media) * contraste + media + brillo, 0, 255).astype(np.uint8)

    params = {"angulo": round(angulo, 3), "escala": round(escala, 4),
              "tx": round(tx, 2), "ty": round(ty, 2), "flip_h": flip,
              "contraste": round(contraste, 4), "brillo": round(brillo, 2)}
    return out, params


def cargar_ids(labels_csv: Path, clase: int, ids_train: Path | None) -> list[str]:
    df = pd.read_csv(labels_csv)
    # RSNA repite patientId por cada caja; se colapsa a una etiqueta por imagen
    etiquetas = df.groupby("patientId")["Target"].max()
    ids = etiquetas[etiquetas == clase].index

    if ids_train is not None:
        permitidos = set(pd.read_csv(ids_train)["patientId"].astype(str))
        ids = [i for i in ids if i in permitidos]
    else:
        print("AVISO: sin --ids-train se usan TODAS las imágenes de la clase. "
              "Si alguna está en test, habrá fuga de datos.")
    return sorted(ids)


def main():
    p = argparse.ArgumentParser(description="Aumentación clásica offline (rama ROS)")
    p.add_argument("--dicom-dir", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True, help="stage_2_train_labels.csv")
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--ids-train", type=Path, default=None,
                   help="CSV con columna patientId del split de entrenamiento")
    p.add_argument("--n", type=int, default=N_GENERAR)
    p.add_argument("--clase", type=int, default=CLASE_OBJETIVO)
    p.add_argument("--tamano", type=int, default=TAMANO)
    p.add_argument("--semilla", type=int, default=SEMILLA)
    p.add_argument("--sin-ecualizar", action="store_true")
    p.add_argument("--flip", action="store_true", help="Permite flip horizontal")
    a = p.parse_args()

    ecualizar = ECUALIZAR and not a.sin_ecualizar
    flip_h = PERMITIR_FLIP_H or a.flip
    rng = random.Random(a.semilla)

    ids = cargar_ids(a.labels, a.clase, a.ids_train)
    if not ids:
        raise SystemExit("No hay imágenes de la clase objetivo con esos filtros.")
    print(f"Imágenes fuente: {len(ids)} | a generar: {a.n}")

    dir_img = a.salida / "imagenes"
    dir_img.mkdir(parents=True, exist_ok=True)

    cache: dict[str, np.ndarray] = {}
    orden: list[str] = []
    filas = []

    for k in range(a.n):
        # Recorre las fuentes en ciclos barajados: cada una se usa un número parejo de veces
        if not orden:
            orden = ids.copy()
            rng.shuffle(orden)
        pid = orden.pop()

        if pid not in cache:
            img = leer_dicom(a.dicom_dir / f"{pid}.dcm")
            cache[pid] = preprocesar(img, a.tamano, ecualizar)

        aug, params = aumentar(cache[pid], rng, flip_h)
        nombre = f"aug_{k:05d}_{pid}.png"
        cv2.imwrite(str(dir_img / nombre), aug)
        filas.append({"archivo": nombre, "origen": pid, "clase": a.clase, **params})

        if (k + 1) % 100 == 0 or k + 1 == a.n:
            print(f"  {k + 1}/{a.n}")

    with open(a.salida / "manifiesto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    config = {"n": a.n, "clase": a.clase, "tamano": a.tamano, "semilla": a.semilla,
              "ecualizar": ecualizar, "flip_h": flip_h, "rot_max": ROT_MAX,
              "trasl_max": TRASL_MAX, "zoom_rango": ZOOM_RANGO,
              "contraste_rango": CONTRASTE_RANGO, "brillo_max": BRILLO_MAX,
              "n_fuentes": len(ids)}
    (a.salida / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Listo: {a.n} imágenes en {dir_img}")


if __name__ == "__main__":
    main()
