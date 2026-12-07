"""
inpainting_marcadores.py
========================

Pasos 1-3 del preprocesamiento previo al baricentro de Wasserstein
(tesis: baricentros de Wasserstein para aumento de datos en radiografías de tórax).

    1. Leer DICOM (MONOCHROME1 -> invertir) en float32.
    2. Recortar borde negro y re-encuadrar a cuadrado.
    3. Inpainting de marcadores/texto saturados.      <-- núcleo de este módulo

Los pasos 4-8 (reescalado, clip por percentiles, suavizado, masa, baricentro)
se hacen DESPUÉS, a partir de la salida de este script.

Formato de salida configurable
------------------------------
    --formato png   PNG de 16 bits (default 16, o 8 con --bits 8). Cómodo para
                    visualizar y para cargar con cv2/PIL.
    --formato dcm   DICOM de 16 bits sin comprimir, MONOCHROME2, conservando los
                    metadatos del original (PatientID, etc.) con UID nuevo.

Uso desde terminal (Anaconda Prompt, entorno `tesis`)
-----------------------------------------------------
    # 1) Revisión visual sobre 30 imágenes al azar (no guarda imágenes, solo galería)
    python src/preprocessing/inpainting_marcadores.py \
        --entrada data/processed/
        --salida  data/interim/inpainted ^
        --n-muestra 30 --solo-galeria

    # 2) Procesar todo y guardar en PNG
    python src/preprocessing/inpainting_marcadores.py --entrada data/raw/stage_2_train_images ^
        --salida data/interim/inpainted --formato png

    # 3) Procesar todo y guardar en DICOM
    python src/preprocessing/inpainting_marcadores.py \
        --entrada data/processed/Final_preprocessed/step_2/AP \
        --salida data/processed/Final_preprocessed/step_3/inpainting/AP --formato dcm

        
        E:\Tesis\data\processed\Final_preprocessed\step_2\AP
Uso desde Python / Jupyter
--------------------------
    from inpainting_marcadores import procesar_archivo
    res = procesar_archivo("data/raw/.../xxxx.dcm", "data/interim/inpainted",
                           formato="png")
    print(res)          # dict con fracción enmascarada, bandera de revisión, etc.

Salidas
-------
    <salida>/<patientId>.png|.dcm      imagen limpia (recortada, cuadrada, sin marcadores)
    <salida>/masks/<patientId>_mask.png  (solo con --guardar-mascara)
    <salida>/reporte_inpainting.csv    una fila por imagen (ver `procesar_archivo`)
    <salida>/galeria_inpainting.png    original | máscara | resultado

Nota sobre la escala de salida
------------------------------
Al guardar, la imagen float32 se mapea LINEALMENTE de [min, max] de esa imagen a
[0, 2^bits - 1]. Esto es una conversión de almacenamiento: los pasos 5+ vuelven a
normalizar (percentiles 1-99 -> [0,1]), por lo que el valor absoluto no importa.
Con 16 bits la pérdida de precisión es despreciable; con 8 bits sí hay cuantización.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

# ----------------------------------------------------------------------------
# Parámetros por defecto (se registran en el CSV y, opcionalmente, en MLflow)
# ----------------------------------------------------------------------------
PARAMS_DEFECTO = dict(
    umbral_sat=0.98,        # [0,1] sobre la imagen normalizada robustamente
    area_max_frac=0.005,    # componente conexa máx. = 0.5% de la imagen
    area_min_px=3,          # descarta ruido de 1-2 px
    dilatacion=3,           # radio (px) de dilatación de la máscara
    radio_inpaint=5,        # radio de vecindad de cv2.inpaint
    metodo="telea",         # "telea" | "ns"
    usar_tophat=False,      # además del umbral, detectar con top-hat morfológico
    tophat_kernel=15,
    tophat_umbral=0.25,
    max_frac_mascara=0.02,  # si la máscara cubre más, se omite y se marca "revisar"
)

METODOS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}


# ----------------------------------------------------------------------------
# Paso 1: lectura DICOM
# ----------------------------------------------------------------------------
def leer_dicom(ruta: str | Path) -> tuple[np.ndarray, pydicom.Dataset]:
    """Lee un DICOM y devuelve (imagen float32 2D, dataset original).

    Si PhotometricInterpretation es MONOCHROME1 (0 = blanco) se invierte para que
    siempre quede en convención MONOCHROME2 (0 = negro, hueso/pulmón con el mismo
    sentido en todo el dataset).
    """
    ds = pydicom.dcmread(str(ruta))
    img = ds.pixel_array.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        img = img.max() - img
    return img, ds


# ----------------------------------------------------------------------------
# Paso 2: recorte del borde negro y encuadre cuadrado
# ----------------------------------------------------------------------------
FRAC_UMBRAL_RECORTE = 0.02   # umbral del re-recorte interno (paso 2 simplificado)


def recortar_cuadrado(img: np.ndarray, frac_umbral: float = FRAC_UMBRAL_RECORTE) -> np.ndarray:
    """Recorta el borde negro y devuelve un recorte cuadrado centrado.

    Implementación simple (reemplázala por la tuya si ya tienes una): caja
    delimitadora de los píxeles > min + frac_umbral*(max-min); luego se toma el
    cuadrado de lado max(alto, ancho) centrado en esa caja, rellenando con el
    valor del borde ("edge") si el cuadrado sale de la imagen.
    """
    lo, hi = float(img.min()), float(img.max())
    activo = img > lo + frac_umbral * (hi - lo)
    ys, xs = np.where(activo)
    if ys.size == 0:
        return img
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    lado = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    ya, xa = cy - lado // 2, cx - lado // 2
    yb, xb = ya + lado, xa + lado

    pad_y = (max(0, -ya), max(0, yb - img.shape[0]))
    pad_x = (max(0, -xa), max(0, xb - img.shape[1]))
    if any(pad_y) or any(pad_x):
        img = np.pad(img, (pad_y, pad_x), mode="edge")
        ya, yb = ya + pad_y[0], yb + pad_y[0]
        xa, xb = xa + pad_x[0], xb + pad_x[0]
    return img[ya:yb, xa:xb]


# ----------------------------------------------------------------------------
# Paso 3: inpainting de marcadores
# ----------------------------------------------------------------------------
def detectar_marcadores(img: np.ndarray, p: dict) -> tuple[np.ndarray, tuple[float, float]]:
    """Devuelve (máscara uint8 {0,1}, (lo, hi)) con los marcadores detectados.

    Estrategia:
      a) Normalización robusta temporal a [0,1] (percentiles 0.5-99.9).
      b) Candidatos: píxeles >= umbral_sat  (y, opcional, top-hat alto).
      c) Se conservan solo componentes conexas pequeñas (texto, flechas),
         descartando regiones grandes brillantes (hueso, prótesis, mediastino).
      d) Dilatación para cubrir el halo del borde de las letras.
    """
    lo, hi = np.percentile(img, [0.5, 99.9])
    norm = np.clip((img - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)

    cand = norm >= p["umbral_sat"]
    if p["usar_tophat"]:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (p["tophat_kernel"], p["tophat_kernel"])
        )
        tophat = cv2.morphologyEx(norm, cv2.MORPH_TOPHAT, k)
        cand |= tophat > p["tophat_umbral"]
    cand = cand.astype(np.uint8)

    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    area_max = p["area_max_frac"] * img.size
    areas = stats[:, cv2.CC_STAT_AREA]
    validas = np.zeros(n, dtype=bool)
    validas[1:] = (areas[1:] >= p["area_min_px"]) & (areas[1:] <= area_max)
    mascara = validas[etiquetas].astype(np.uint8)

    if p["dilatacion"] > 0 and mascara.any():
        d = p["dilatacion"]
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
        mascara = cv2.dilate(mascara, k)
    return mascara, (float(lo), float(hi))


def inpaint_marcadores(img: np.ndarray, **kwargs) -> tuple[np.ndarray, np.ndarray, dict]:
    """Aplica el paso 3.

    Parameters
    ----------
    img : float32 2D, ya recortada y cuadrada (salida del paso 2).
    **kwargs : cualquier clave de PARAMS_DEFECTO para sobreescribirla.

    Returns
    -------
    salida : float32 2D, igual escala que `img`; solo cambia la zona enmascarada.
    mascara : uint8 {0,1}.
    info : dict con `frac_mascara`, `inpainting_aplicado`, `revisar`.

    Si la máscara cubre más de `max_frac_mascara` de la imagen se considera un
    probable falso positivo: NO se aplica inpainting y se marca `revisar=True`.
    """
    p = {**PARAMS_DEFECTO, **kwargs}
    mascara, (lo, hi) = detectar_marcadores(img, p)
    frac = float(mascara.mean())
    info = dict(frac_mascara=frac, inpainting_aplicado=False, revisar=False)

    if frac > p["max_frac_mascara"]:
        info["revisar"] = True
        return img.astype(np.float32), mascara, info
    if not mascara.any():
        return img.astype(np.float32), mascara, info

    # cv2.inpaint exige uint8 1 canal: se convierte SOLO para esta operación.
    norm = np.clip((img - lo) / (hi - lo + 1e-8), 0, 1)
    u8 = (norm * 255).astype(np.uint8)
    rec = cv2.inpaint(u8, mascara, p["radio_inpaint"], METODOS[p["metodo"]])
    rec = rec.astype(np.float32) / 255.0 * (hi - lo) + lo

    salida = img.astype(np.float32).copy()
    salida[mascara > 0] = rec[mascara > 0]
    info["inpainting_aplicado"] = True
    return salida, mascara, info


# ----------------------------------------------------------------------------
# Guardado: PNG o DICOM
# ----------------------------------------------------------------------------
def a_entero(img: np.ndarray, bits: int = 16) -> np.ndarray:
    """Mapea linealmente [min,max] de la imagen a [0, 2^bits-1] (uint8/uint16)."""
    lo, hi = float(img.min()), float(img.max())
    esc = (img - lo) / (hi - lo + 1e-8)
    if bits == 8:
        return np.round(esc * 255).astype(np.uint8)
    return np.round(esc * 65535).astype(np.uint16)


def guardar_png(img: np.ndarray, ruta: Path, bits: int = 16) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(ruta), a_entero(img, bits)):
        raise IOError(f"No se pudo escribir {ruta}")


def guardar_dcm(img: np.ndarray, ds_origen: pydicom.Dataset, ruta: Path,
                comentario: str = "") -> None:
    """Guarda `img` como DICOM 16 bits sin comprimir, MONOCHROME2.

    Se conservan los metadatos del original, pero se actualizan los que dejan de
    ser válidos tras recortar/inpaint: dimensiones, codificación de píxeles,
    UID de instancia (nuevo) y se eliminan espaciado de píxel, ventana y
    rescale (ya no corresponden a la geometría/intensidad original).
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    u16 = a_entero(img, 16)
    ds = copy.deepcopy(ds_origen)

    for tag in ("PixelSpacing", "ImagerPixelSpacing", "WindowCenter", "WindowWidth",
                "RescaleSlope", "RescaleIntercept", "LossyImageCompression",
                "LossyImageCompressionMethod", "LossyImageCompressionRatio"):
        if tag in ds:
            delattr(ds, tag)

    ds.Rows, ds.Columns = u16.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelRepresentation = 0
    ds.PixelData = u16.tobytes()

    nuevo_uid = generate_uid()
    ds.SOPInstanceUID = nuevo_uid
    ds.file_meta.MediaStorageSOPInstanceUID = nuevo_uid
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds.is_little_endian, ds.is_implicit_VR = True, False
    if comentario:
        ds.ImageComments = comentario[:1024]
    ds.save_as(str(ruta))


# ----------------------------------------------------------------------------
# Procesamiento de un archivo
# ----------------------------------------------------------------------------
def procesar_archivo(ruta_dcm: str | Path, dir_salida: str | Path,
                     formato: str = "png", bits: int = 16,
                     guardar_mascara: bool = False, guardar: bool = True,
                     **params) -> dict:
    """Pasos 1-3 sobre un DICOM. Devuelve un dict de resultados.

    formato : "png" | "dcm"   (formato de la imagen de salida)
    bits    : 8 | 16          (solo PNG; el DICOM siempre es 16)
    guardar : False = no escribe imágenes (útil para la galería de revisión)

    El dict incluye `_img`, `_limpia`, `_mascara` (arrays) para galería/depuración;
    quítalos antes de pasar a DataFrame (lo hace `main`).
    """
    formato = formato.lower()
    if formato not in ("png", "dcm"):
        raise ValueError("formato debe ser 'png' o 'dcm'")
    ruta_dcm, dir_salida = Path(ruta_dcm), Path(dir_salida)

    img, ds = leer_dicom(ruta_dcm)                  # paso 1
    img = recortar_cuadrado(img)                    # paso 2
    limpia, mascara, info = inpaint_marcadores(img, **params)   # paso 3

    res = dict(id=ruta_dcm.stem, lado_px=img.shape[0], **info)
    if guardar:
        destino = dir_salida / f"{ruta_dcm.stem}.{formato}"
        if formato == "png":
            guardar_png(limpia, destino, bits)
        else:
            p = {**PARAMS_DEFECTO, **params}
            guardar_dcm(limpia, ds, destino,
                        comentario=f"Preprocesado pasos 1-3; inpainting {p['metodo']} "
                                   f"umbral={p['umbral_sat']} aplicado={info['inpainting_aplicado']}")
        res["archivo_salida"] = str(destino)
        if guardar_mascara:
            guardar_png(mascara.astype(np.float32), dir_salida / "masks" / f"{ruta_dcm.stem}_mask.png", 8)

    res.update(_img=img, _limpia=limpia, _mascara=mascara)
    return res


# ----------------------------------------------------------------------------
# Galería de revisión visual
# ----------------------------------------------------------------------------
def guardar_galeria(resultados: list[dict], ruta: Path, max_filas: int = 12) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    filas = resultados[:max_filas]
    fig, ax = plt.subplots(len(filas), 3, figsize=(9, 3 * len(filas)), squeeze=False)
    for i, r in enumerate(filas):
        for a, im, t in zip(ax[i], [r["_img"], r["_mascara"], r["_limpia"]],
                            ["Original", "Máscara", "Inpainted"]):
            a.imshow(im, cmap="gray"); a.axis("off")
            a.set_title(f"{t}\n{r['id'][:8]}  {r['frac_mascara']*100:.2f}%"
                        + ("  REVISAR" if r["revisar"] and t == "Máscara" else ""), fontsize=8)
    plt.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=100)
    plt.close(fig)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def construir_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pasos 1-3 del preprocesamiento (inpainting de marcadores).")
    ap.add_argument("--entrada", required=True, help="Carpeta con .dcm")
    ap.add_argument("--salida", required=True, help="Carpeta de salida")
    ap.add_argument("--formato", choices=["png", "dcm"], default="png", help="Formato de las imágenes de salida")
    ap.add_argument("--bits", type=int, choices=[8, 16], default=16, help="Profundidad del PNG")
    ap.add_argument("--n-muestra", type=int, default=0, help="Procesar solo N imágenes al azar (0 = todas)")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--solo-galeria", action="store_true", help="No guarda imágenes, solo reporte y galería")
    ap.add_argument("--guardar-mascara", action="store_true")
    ap.add_argument("--mlflow", action="store_true", help="Registra parámetros y métricas en MLflow")
    for k, v in PARAMS_DEFECTO.items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", action="store_true" if not v else "store_false")
        else:
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    return ap


def main(argv=None) -> None:
    args = construir_parser().parse_args(argv)
    params = {k: getattr(args, k) for k in PARAMS_DEFECTO}

    archivos = sorted(Path(args.entrada).glob("*.dcm"))
    if not archivos:
        raise SystemExit(f"No hay .dcm en {args.entrada}")
    if args.n_muestra:
        rng = np.random.default_rng(args.semilla)
        archivos = [archivos[i] for i in rng.choice(len(archivos), min(args.n_muestra, len(archivos)), replace=False)]

    dir_salida = Path(args.salida)
    filas, galeria, errores = [], [], []
    t0 = time.time()
    try:
        from tqdm import tqdm
        it = tqdm(archivos, desc="Inpainting")
    except ImportError:
        it = archivos
    for f in it:
        try:
            r = procesar_archivo(f, dir_salida, formato=args.formato, bits=args.bits,
                                 guardar_mascara=args.guardar_mascara,
                                 guardar=not args.solo_galeria, **params)
        except Exception as e:  # una imagen corrupta no debe detener el lote
            errores.append((f.name, repr(e)))
            continue
        if len(galeria) < 12:
            galeria.append(r)
        filas.append({k: v for k, v in r.items() if not k.startswith("_")})

    df = pd.DataFrame(filas)
    dir_salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(dir_salida / "reporte_inpainting.csv", index=False)
    (dir_salida / "parametros_inpainting.json").write_text(json.dumps(
        {**params, "formato": args.formato, "bits": args.bits, "semilla": args.semilla,
         "n_muestra": args.n_muestra, "frac_umbral_recorte": FRAC_UMBRAL_RECORTE,
         "relleno_recorte": "edge", "n_imagenes": len(df), "n_errores": len(errores)},
        indent=2, ensure_ascii=False), encoding="utf-8")
    guardar_galeria(galeria, dir_salida / "galeria_inpainting.png")

    resumen = dict(
        n_imagenes=len(df),
        n_errores=len(errores),
        pct_con_inpainting=100 * df["inpainting_aplicado"].mean() if len(df) else 0,
        pct_a_revisar=100 * df["revisar"].mean() if len(df) else 0,
        frac_mascara_media=df["frac_mascara"].mean() if len(df) else 0,
        segundos=time.time() - t0,
    )
    print("\nResumen:", {k: round(v, 4) if isinstance(v, float) else v for k, v in resumen.items()})
    for nombre, err in errores[:10]:
        print("ERROR", nombre, err)

    if args.mlflow:
        import mlflow
        mlflow.set_experiment("preprocesamiento_inpainting")
        with mlflow.start_run():
            mlflow.log_params({**params, "formato": args.formato, "bits": args.bits, "semilla": args.semilla})
            mlflow.log_metrics(resumen)
            mlflow.log_artifact(str(dir_salida / "reporte_inpainting.csv"))
            mlflow.log_artifact(str(dir_salida / "galeria_inpainting.png"))


if __name__ == "__main__":
    main()