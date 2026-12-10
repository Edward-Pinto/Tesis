#!/usr/bin/env python3
"""
Aumentación clásica OFFLINE para la tesis (rama tradicional y rama combinada).

Genera imágenes aumentadas con transformaciones geométricas y fotométricas y las
guarda en disco, listas para el modelo, junto con un manifiesto CSV (origen y
parámetros de cada imagen) y un config.json.

Dos modos:

  ros        Fuente = radiografías REALES (PNG ya preprocesados, --png-dir) de las
             clases indicadas en --clases (por defecto TODAS: Normal, No Lung Opacity
             / Not Normal y Lung Opacity). Cada copia aumentada conserva la clase de
             su radiografía de origen, así la "huella" del aumento clásico aparece en
             las tres clases y no sirve de atajo para predecir neumonía.
             Solo se usan imágenes del split de ENTRENAMIENTO (particion == 'train' y
             val_reservada == False) leídas de data/processed/particion.csv: no hay
             forma de que entre el test.

  combinado  Fuente = PNG de baricentros ya generados (lotes/lotes_v4/...). Se les
             aplican las mismas transformaciones clásicas. Es la configuración
             "baricentro + transformaciones tradicionales" del anteproyecto.

Transformaciones (alineadas con el anteproyecto):
  - rotación aleatoria (±15° por defecto)
  - traslación y zoom leves
  - recorte aleatorio + redimensionado al tamaño original
  - ajuste de brillo y contraste
  - volteo horizontal: DESACTIVADO por defecto (invierte la anatomía: el corazón
    pasa al lado derecho). Se activa con --flip si el director lo prefiere.

Ejemplos:
  python src/augmentation/classic_augmentation.py --modo ros \
      --png-dir data/modelo/reales_224 \
      --particion data/processed/particion.csv \
      --salida data/modelo/aumentadas_ros          # 1 copia por radiografía real de train
  # menos copias:  --n 5000   (se reparten al azar, en proporción a las clases)
  # solo una clase: --clases "Lung Opacity"

  python src/augmentation/classic_augmentation.py --modo combinado \
      --entrada-png lotes/lotes_v4 \
      --salida data/modelo/aumentadas_combinado

Dependencias: numpy pandas opencv-python (y pydicom solo en modo ros).
"""
import argparse
import csv
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TAMANO = 224
SEMILLA = 42
CLASE_OBJETIVO = "Lung Opacity"


@dataclass
class Parametros:
    rot_max: float = 15.0                 # grados
    trasl_max: float = 0.05               # fracción del ancho/alto
    zoom_min: float = 0.90
    zoom_max: float = 1.10
    contraste_min: float = 0.90
    contraste_max: float = 1.10
    brillo_max: float = 0.10              # fracción de 255
    recorte_prob: float = 0.5             # prob. de aplicar recorte + redimensionado
    recorte_min: float = 0.85             # lado del recorte como fracción del lado original
    recorte_max: float = 1.00
    flip_h: bool = False


# --------------------------------------------------------------------------- #
# Lectura / preprocesado
# --------------------------------------------------------------------------- #
def leer_dicom(ruta: Path) -> np.ndarray:
    """Lee un DICOM y lo devuelve en escala de grises uint8 [0, 255]."""
    import pydicom  # import perezoso: el modo 'combinado' no lo necesita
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
    """Reescala y (opcional) ecualiza el histograma. Es EL preprocesado común de
    las imágenes reales y de la rama tradicional, para que solo cambie el aumento."""
    img = cv2.resize(img, (tamano, tamano), interpolation=cv2.INTER_AREA)
    if ecualizar:
        img = cv2.equalizeHist(img)
    return img


# --------------------------------------------------------------------------- #
# Transformaciones
# --------------------------------------------------------------------------- #
def recorte_aleatorio(img: np.ndarray, rng: random.Random, p: Parametros):
    h, w = img.shape
    frac = rng.uniform(p.recorte_min, p.recorte_max)
    ch, cw = max(1, int(round(h * frac))), max(1, int(round(w * frac)))
    y0 = rng.randint(0, h - ch)
    x0 = rng.randint(0, w - cw)
    out = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    return out, round(frac, 4)


def aumentar(img: np.ndarray, rng: random.Random, p: Parametros):
    """Aplica una transformación aleatoria y devuelve (imagen, parámetros usados)."""
    h, w = img.shape
    angulo = rng.uniform(-p.rot_max, p.rot_max)
    escala = rng.uniform(p.zoom_min, p.zoom_max)
    tx = rng.uniform(-p.trasl_max, p.trasl_max) * w
    ty = rng.uniform(-p.trasl_max, p.trasl_max) * h

    M = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, escala)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    recorte = 0.0
    if rng.random() < p.recorte_prob:
        out, recorte = recorte_aleatorio(out, rng, p)

    flip = p.flip_h and rng.random() < 0.5
    if flip:
        out = cv2.flip(out, 1)

    contraste = rng.uniform(p.contraste_min, p.contraste_max)
    brillo = rng.uniform(-p.brillo_max, p.brillo_max) * 255
    f = out.astype(np.float32)
    media = f.mean()
    out = np.clip((f - media) * contraste + media + brillo, 0, 255).astype(np.uint8)

    params = {"angulo": round(angulo, 3), "escala": round(escala, 4),
              "tx": round(tx, 2), "ty": round(ty, 2), "recorte_frac": recorte,
              "flip_h": flip, "contraste": round(contraste, 4), "brillo": round(brillo, 2)}
    return out, params


# --------------------------------------------------------------------------- #
# Fuentes
# --------------------------------------------------------------------------- #
def ids_train_clase(particion_csv: Path, clase: str) -> list:
    """patientId de la clase dada que están en ENTRENAMIENTO real (sin la reserva de validación)."""
    df = pd.read_csv(particion_csv)
    val = df["val_reservada"].astype(str).str.lower().eq("true")
    sel = df[(df["particion"] == "train") & (~val) & (df["class"] == clase)]
    return sorted(sel["patientId"].astype(str))


def train_clases(particion_csv: Path, clases) -> dict:
    """{patientId: clase} de TRAIN real (sin la reserva de validación) para las clases pedidas.
    clases = ['todas'] -> las tres clases."""
    df = pd.read_csv(particion_csv, dtype={"patientId": str})
    val = df["val_reservada"].astype(str).str.lower().eq("true")
    sel = df[(df["particion"] == "train") & (~val)]
    if not any(str(c).lower() == "todas" for c in clases):
        desconocidas = set(clases) - set(df["class"].unique())
        if desconocidas:
            raise SystemExit(f"Clases que no existen en {particion_csv}: {sorted(desconocidas)}. "
                             f"Disponibles: {sorted(df['class'].unique())}")
        sel = sel[sel["class"].isin(clases)]
    return dict(zip(sel["patientId"].astype(str), sel["class"]))


def indexar_pngs(directorio: Path) -> dict:
    """{patientId: ruta} de todos los PNG bajo `directorio` (busca en subcarpetas,
    p. ej. AP/ y PA/ si ya los organizaste por viewposition)."""
    idx = {}
    for f in Path(directorio).rglob("*.png"):
        idx.setdefault(f.stem, f)
    return idx


def leer_png_gris(ruta) -> np.ndarray:
    """PNG (8/16 bits, gris o color) -> uint8 gris."""
    img = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"No se pudo leer {ruta}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint16:
        img = (img / 257.0).round().astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def listar_pngs(directorios) -> list:
    """PNG de uno o varios directorios (p. ej. lotes/lotes_v4). Si existe la
    estructura .../imagenes/*.png se usa solo esa; si no, todos los PNG."""
    if isinstance(directorios, (str, Path)):
        directorios = [directorios]
    out = []
    for d in directorios:
        d = Path(d)
        encontrados = sorted(d.rglob("imagenes/*.png")) or sorted(d.rglob("*.png"))
        out += encontrados
    return sorted(set(out))


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Aumentación clásica offline (tradicional y combinada)")
    ap.add_argument("--modo", choices=["ros", "combinado"], default="ros")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--n", type=int, default=None, help="Imágenes a generar")
    ap.add_argument("--igualar-con", type=Path, nargs="+", default=None,
                    help="Directorio con PNG (p. ej. lotes/lotes_v4): n = cantidad de PNG que haya ahí")
    ap.add_argument("--semilla", type=int, default=SEMILLA)
    # modo ros
    ap.add_argument("--png-dir", type=Path,
                    help="(ros) carpeta con las radiografías reales YA preprocesadas en PNG, nombradas "
                         "<patientId>.png (p. ej. data/modelo/reales_224, salida de exportar_reales.py); "
                         "se busca también en subcarpetas")
    ap.add_argument("--dicom-dir", type=Path, help="(ros) alternativa: DICOM originales (si no hay PNG)")
    ap.add_argument("--particion", type=Path, default=Path("data/processed/particion.csv"))
    ap.add_argument("--clases", nargs="+", default=["todas"],
                    help="(ros) clases a aumentar: 'todas' (por defecto) o nombres exactos, "
                         "p. ej. --clases \"Lung Opacity\"")
    ap.add_argument("--tamano", type=int, default=TAMANO,
                    help="Tamaño final (224 por defecto). En 'combinado' reescala los baricentros si "
                         "vienen a otra resolución (p. ej. lotes_v4_64px)")
    ap.add_argument("--ecualizar", action="store_true",
                    help="(ros) ecualizar el histograma. Por defecto NO: los PNG existentes se usan tal cual, "
                         "igual que las imágenes reales de la versión base")
    # modo combinado
    ap.add_argument("--entrada-png", type=Path, nargs="+",
                    help="(combinado) uno o más directorios con los PNG de Wasserstein, p. ej. lotes/lotes_v4")
    ap.add_argument("--por-imagen", type=int, default=1,
                    help="Copias aumentadas por imagen de origen cuando --n no se da (def. 1)")
    # transformaciones
    d = Parametros()
    ap.add_argument("--rot-max", type=float, default=d.rot_max)
    ap.add_argument("--recorte-prob", type=float, default=d.recorte_prob)
    ap.add_argument("--flip", action="store_true", help="Permite volteo horizontal")
    ap.add_argument("--sobrescribir", action="store_true")
    a = ap.parse_args()

    p = Parametros(rot_max=a.rot_max, recorte_prob=a.recorte_prob, flip_h=a.flip)
    rng = random.Random(a.semilla)

    if (a.salida / "manifiesto.csv").exists() and not a.sobrescribir:
        raise SystemExit(f"Ya existe {a.salida}/manifiesto.csv. Usa --sobrescribir para regenerar.")

    # ---- fuentes -------------------------------------------------------------
    if a.modo == "ros":
        if not a.png_dir and not a.dicom_dir:
            raise SystemExit("En modo ros indica --png-dir (PNG ya convertidos) o --dicom-dir")
        clase_de = train_clases(a.particion, a.clases)
        ids = sorted(clase_de)
        if not ids:
            raise SystemExit("No hay imágenes de esas clases en train (revisa --particion y --clases)")
        if a.png_dir:
            idx = indexar_pngs(a.png_dir)
            faltan = [i for i in ids if i not in idx]
            if faltan:
                print(f"AVISO: {len(faltan)} de {len(ids)} ids de train no tienen PNG en {a.png_dir} "
                      f"(se omiten). Ej.: {faltan[:3]}")
                ids = [i for i in ids if i in idx]
            if not ids:
                raise SystemExit(f"Ningún PNG de {a.png_dir} coincide con los patientId de train")
        fuentes = ids
        print("Fuentes por clase:", dict(pd.Series([clase_de[i] for i in ids]).value_counts()))

        def cargar(pid):
            if a.png_dir:
                img = leer_png_gris(idx[pid])
            else:
                img = leer_dicom(a.dicom_dir / f"{pid}.dcm")
            return preprocesar(img, a.tamano, a.ecualizar)
        ecualizar = a.ecualizar
    else:
        if not a.entrada_png:
            raise SystemExit("--entrada-png es obligatorio en modo combinado")
        pngs = listar_pngs(a.entrada_png)
        if not pngs:
            raise SystemExit(f"No hay PNG en {a.entrada_png}")
        fuentes = [str(x) for x in pngs]
        ids = [Path(x).stem for x in fuentes]
        if len(set(ids)) != len(ids):
            raise SystemExit("Hay PNG con el mismo nombre en las carpetas de entrada (pair_id duplicado)")

        def cargar(ruta):
            img = cv2.imread(ruta, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise IOError(f"No se pudo leer {ruta}")
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if img.dtype == np.uint16:          # PNG de 16 bits -> 8 bits
                img = (img / 257.0).round().astype(np.uint8)
            elif img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            if img.shape != (a.tamano, a.tamano):
                img = cv2.resize(img, (a.tamano, a.tamano), interpolation=cv2.INTER_AREA)
            return img            # ya vienen ecualizadas/CLAHE (no se vuelve a ecualizar)
        ecualizar = False

    # ---- cuántas generar ------------------------------------------------------
    if a.n is not None:
        n = a.n
    elif a.igualar_con is not None:
        n = len(listar_pngs(a.igualar_con))
    else:
        n = len(fuentes) * a.por_imagen
    if n <= 0:
        raise SystemExit("n debe ser > 0")
    print(f"Modo {a.modo} | fuentes: {len(fuentes)} | a generar: {n}")

    # ---- generar --------------------------------------------------------------
    dir_img = a.salida / "imagenes"
    dir_img.mkdir(parents=True, exist_ok=True)
    cache, orden, filas = {}, [], []
    usar_cache = n > len(fuentes)           # si cada fuente se usa una sola vez no hace falta guardarla
    for k in range(n):
        if not orden:                       # ciclos barajados: uso parejo de cada fuente
            orden = list(range(len(fuentes)))
            rng.shuffle(orden)
        j = orden.pop()
        clave = fuentes[j]
        if usar_cache and clave in cache:
            img0 = cache[clave]
        else:
            img0 = cargar(clave)
            if usar_cache:
                cache[clave] = img0
        aug, params = aumentar(img0, rng, p)
        nombre = f"aug_{k:05d}_{ids[j]}.png"
        cv2.imwrite(str(dir_img / nombre), aug)
        filas.append({"archivo": nombre, "origen": ids[j],
                      "clase": clase_de[ids[j]] if a.modo == "ros" else CLASE_OBJETIVO, **params})
        if (k + 1) % 250 == 0 or k + 1 == n:
            print(f"  {k + 1}/{n}")

    with open(a.salida / "manifiesto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    config = {"modo": a.modo, "n": n, "n_fuentes": len(fuentes), "semilla": a.semilla,
              "tamano": a.tamano,
              "entrada_png": [str(x) for x in a.entrada_png] if a.entrada_png else None,
              "ecualizar": ecualizar,
              "clases": a.clases if a.modo == "ros" else [CLASE_OBJETIVO],
              "png_dir": str(a.png_dir) if a.png_dir else None,
              "particion": str(a.particion) if a.modo == "ros" else None,
              "parametros": asdict(p)}
    (a.salida / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Listo: {n} imágenes en {dir_img}")


if __name__ == "__main__":
    main()
