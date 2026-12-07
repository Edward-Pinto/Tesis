"""
reescalado_224.py
=================

Paso 4 del preprocesamiento previo al baricentro de Wasserstein:

    4. Reescalar a 224 (cv2.INTER_AREA).

Entrada : imágenes resultantes del inpainting (paso 3), cuadradas.
          Por defecto .dcm (salida de `inpainting_marcadores.py --formato dcm`);
          también acepta .png con --extension png.
Salida  : DICOM 224x224, 16 bits, sin comprimir, MONOCHROME2, con los metadatos
          del original (PatientID, etc.) y UID de instancia nuevo.

El tamaño es un parámetro (--tamano), por lo que el mismo script sirve para la
segunda resolución de la metodología (64x64).

Estructura de salida
--------------------
    <salida>/
    ├── dcm/<id>.dcm                         imágenes reescaladas (resultado del paso 4)
    └── registro/
        ├── registro_reescalado.csv          una fila por imagen (datos y estadísticas)
        ├── registro_reescalado.json         parámetros, versiones de librerías y resumen
        ├── registro_reescalado.md           informe legible (se puede anexar a la tesis)
        ├── montaje_muestra.png              cuadrícula con las imágenes de muestra
        └── muestras_png/<id>.png            30 imágenes de muestra (PNG 8 bits, 224x224)

Las 30 muestras se eligen al azar (semilla fija) y se leen DESDE los .dcm ya
guardados, de modo que demuestran lo que realmente quedó en disco.
Los PNG de muestra son solo para visualización: usan una ventana de
percentiles 0.5-99.5 -> [0,255]. Los datos reales están en los .dcm (16 bits).

Uso (Anaconda Prompt, entorno `tesis`)
--------------------------------------
    python src/preprocessing/reescalado_224.py \
        --entrada data/processed/Final_preprocessed/step_3/inpainting/AP \
        --salida  data/processed/Final_preprocessed/step_4/AP

    # 64x64 para la segunda resolución
    python src/reescalado_224.py --entrada data/interim/inpainted_dcm ^
        --salida data/interim/img64 --tamano 64

    # prueba rápida con 50 imágenes y verificación de lectura de todos los .dcm
    python src/reescalado_224.py --entrada ... --salida ... --limite 50 --verificar

Escala de intensidades
----------------------
El reescalado NO re-estira la intensidad: se conserva la escala de entrada
(salida del paso 3, 0-65535 en 16 bits; si la entrada es PNG de 8 bits se
multiplica por 257 para llevarla a 16 bits). Solo se redondea y se acota a
[0, 65535]. La normalización por percentiles es el paso 5.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import platform
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

INTERPOLACION = cv2.INTER_AREA
NOMBRE_INTERPOLACION = "INTER_AREA"


# ----------------------------------------------------------------------------
# Lectura
# ----------------------------------------------------------------------------
def leer_entrada(ruta: Path) -> tuple[np.ndarray, pydicom.Dataset | None]:
    """Lee un .dcm o .png y devuelve (float32 2D en escala 16 bits, dataset|None)."""
    if ruta.suffix.lower() == ".dcm":
        ds = pydicom.dcmread(str(ruta))
        img = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            img = img.max() - img
        return img, ds
    raw = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise IOError(f"No se pudo leer {ruta}")
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    img = raw.astype(np.float32)
    if raw.dtype == np.uint8:
        img *= 257.0   # 8 -> 16 bits
    return img, None


# ----------------------------------------------------------------------------
# Paso 4
# ----------------------------------------------------------------------------
def reescalar(img: np.ndarray, tamano: int = 224) -> np.ndarray:
    """Reescala a (tamano x tamano) con INTER_AREA, en float32."""
    return cv2.resize(img, (tamano, tamano), interpolation=INTERPOLACION).astype(np.float32)


# ----------------------------------------------------------------------------
# Escritura DICOM
# ----------------------------------------------------------------------------
def guardar_dcm(img: np.ndarray, ds_origen: pydicom.Dataset | None, ruta: Path,
                comentario: str = "") -> np.ndarray:
    """Guarda `img` (escala 16 bits) como DICOM 224x224 sin comprimir.

    Si no hay dataset de origen (entrada PNG) se crea uno mínimo.
    Devuelve el array uint16 escrito.
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    u16 = np.clip(np.round(img), 0, 65535).astype(np.uint16)

    if ds_origen is not None:
        ds = copy.deepcopy(ds_origen)
    else:
        ds = pydicom.Dataset()
        ds.file_meta = pydicom.dataset.FileMetaDataset()
        ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"  # Secondary Capture
        ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID
        ds.PatientID = ruta.stem
        ds.Modality = "CR"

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

    uid = generate_uid()
    ds.SOPInstanceUID = uid
    ds.file_meta.MediaStorageSOPInstanceUID = uid
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds.is_little_endian, ds.is_implicit_VR = True, False
    if comentario:
        ds.ImageComments = comentario[:1024]
    ds.save_as(str(ruta))
    return u16


# ----------------------------------------------------------------------------
# Procesamiento de un archivo
# ----------------------------------------------------------------------------
def _stats(a: np.ndarray, pref: str) -> dict:
    return {f"{pref}_min": float(a.min()), f"{pref}_max": float(a.max()),
            f"{pref}_media": float(a.mean()), f"{pref}_std": float(a.std())}


def procesar_archivo(ruta: Path, dir_dcm: Path, tamano: int, verificar: bool = False) -> dict:
    """Lee, reescala y guarda una imagen. Devuelve la fila del registro."""
    t0 = time.perf_counter()
    img, ds = leer_entrada(ruta)
    h, w = img.shape
    fila = dict(
        id=ruta.stem, archivo_entrada=str(ruta),
        alto_entrada=h, ancho_entrada=w, es_cuadrada=(h == w),
        escalado_hacia_arriba=(max(h, w) < tamano),
    )
    fila.update(_stats(img, "in"))

    out = reescalar(img, tamano)
    destino = dir_dcm / f"{ruta.stem}.dcm"
    u16 = guardar_dcm(out, ds, destino,
                      comentario=f"Paso 4: reescalado a {tamano}x{tamano} con {NOMBRE_INTERPOLACION}")

    fila.update(alto_salida=u16.shape[0], ancho_salida=u16.shape[1],
                dtype_salida=str(u16.dtype), archivo_salida=str(destino))
    fila.update(_stats(u16.astype(np.float32), "out"))

    estado = "ok" if h == w else "advertencia: entrada no cuadrada (se deformó el aspecto)"
    if verificar:
        chk = pydicom.dcmread(str(destino)).pixel_array
        if chk.shape != (tamano, tamano) or not np.array_equal(chk, u16):
            estado = "ERROR: la verificación de lectura falló"
    fila["estado"] = estado
    fila["tiempo_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return fila


# ----------------------------------------------------------------------------
# Muestras PNG (leídas desde los DCM guardados)
# ----------------------------------------------------------------------------
def _a_visualizacion(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, [0.5, 99.5])
    return np.round(np.clip((a - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


def generar_muestras(ids: list[str], dir_dcm: Path, dir_png: Path, ruta_montaje: Path) -> list[dict]:
    """Guarda un PNG por id (leyendo el .dcm de salida) y un montaje en cuadrícula."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dir_png.mkdir(parents=True, exist_ok=True)
    info, imgs = [], []
    for i in ids:
        a = pydicom.dcmread(str(dir_dcm / f"{i}.dcm")).pixel_array.astype(np.float32)
        v = _a_visualizacion(a)
        cv2.imwrite(str(dir_png / f"{i}.png"), v)
        imgs.append((i, v, a.shape))
        info.append(dict(id=i, forma_leida_del_dcm=f"{a.shape[0]}x{a.shape[1]}",
                         archivo_png=f"muestras_png/{i}.png"))

    ncols = 6
    nrows = int(np.ceil(len(imgs) / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.7 * nrows), squeeze=False)
    for a_ in ax.ravel():
        a_.axis("off")
    for a_, (i, v, sh) in zip(ax.ravel(), imgs):
        a_.imshow(v, cmap="gray", vmin=0, vmax=255)
        a_.set_title(f"{i[:8]}\n{sh[0]}x{sh[1]}", fontsize=7)
    fig.suptitle(f"Muestra de {len(imgs)} imágenes reescaladas (leídas desde los .dcm)", fontsize=10)
    plt.tight_layout()
    fig.savefig(ruta_montaje, dpi=110)
    plt.close(fig)
    return info


# ----------------------------------------------------------------------------
# Informe Markdown
# ----------------------------------------------------------------------------
def escribir_md(ruta: Path, meta: dict, df: pd.DataFrame, muestras: list[dict]) -> None:
    r = meta["resumen"]
    L = [
        "# Registro del paso 4: reescalado de imágenes",
        "",
        f"- **Fecha de ejecución:** {meta['fecha']}",
        f"- **Interpolación:** `{meta['parametros']['interpolacion']}`",
        f"- **Tamaño de salida:** {meta['parametros']['tamano']}x{meta['parametros']['tamano']} px",
        f"- **Formato de salida:** DICOM, 16 bits, sin comprimir, MONOCHROME2",
        f"- **Carpeta de entrada:** `{meta['parametros']['entrada']}`",
        f"- **Carpeta de salida:** `{meta['parametros']['salida']}`",
        f"- **Semilla (selección de muestras):** {meta['parametros']['semilla']}",
        "",
        "## Resumen",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Imágenes encontradas | {r['n_encontradas']} |",
        f"| Procesadas correctamente | {r['n_ok']} |",
        f"| Con advertencia | {r['n_advertencia']} |",
        f"| Con error | {r['n_errores']} |",
        f"| Entradas no cuadradas | {r['n_no_cuadradas']} |",
        f"| Tamaños de entrada distintos | {r['tamanos_entrada']} |",
        f"| Tiempo medio por imagen (ms) | {r['tiempo_ms_medio']:.2f} |",
        f"| Tiempo total (s) | {r['tiempo_total_s']:.1f} |",
        "",
        "## Entorno",
        "",
        "| Componente | Versión |",
        "|---|---|",
    ]
    L += [f"| {k} | {v} |" for k, v in meta["versiones"].items()]
    L += ["", "## Muestra de salida", "",
          "![Montaje de la muestra](montaje_muestra.png)", "",
          "| ID | Forma leída del .dcm | PNG |", "|---|---|---|"]
    L += [f"| {m['id']} | {m['forma_leida_del_dcm']} | [{m['archivo_png']}]({m['archivo_png']}) |"
          for m in muestras]
    est = df[["in_min", "in_max", "in_media", "out_min", "out_max", "out_media"]] \
        .describe().loc[["mean", "min", "max"]].round(1)
    try:
        tabla = est.to_markdown()          # requiere `tabulate`
    except ImportError:
        tabla = "```\n" + est.to_string() + "\n```"
    L += ["", "## Estadísticas de intensidad (todas las imágenes)", "", tabla, "",
          "> Los PNG de muestra usan ventana de percentiles 0.5-99.5 solo para visualización; "
          "los datos reales están en los .dcm de 16 bits.", ""]
    ruta.write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Paso 4: reescalado con salida DICOM, registro y muestras PNG.")
    ap.add_argument("--entrada", required=True, help="Carpeta con la salida del inpainting")
    ap.add_argument("--salida", required=True, help="Carpeta de salida (se crean dcm/ y registro/)")
    ap.add_argument("--extension", choices=["dcm", "png"], default="dcm", help="Formato de las imágenes de entrada")
    ap.add_argument("--tamano", type=int, default=224, help="Lado de la imagen de salida")
    ap.add_argument("--n-muestras", type=int, default=30, help="Cantidad de PNG de muestra")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--limite", type=int, default=0, help="Procesar solo las primeras N imágenes (0 = todas)")
    ap.add_argument("--verificar", action="store_true", help="Relee cada .dcm escrito y lo compara")
    ap.add_argument("--mlflow", action="store_true", help="Registra parámetros y métricas en MLflow")
    args = ap.parse_args(argv)

    entrada, salida = Path(args.entrada), Path(args.salida)
    dir_dcm, dir_reg = salida / "dcm", salida / "registro"
    dir_reg.mkdir(parents=True, exist_ok=True)

    archivos = sorted(entrada.glob(f"*.{args.extension}"))
    if not archivos:
        raise SystemExit(f"No hay archivos .{args.extension} en {entrada}")
    if args.limite:
        archivos = archivos[: args.limite]

    try:
        from tqdm import tqdm
        it = tqdm(archivos, desc=f"Reescalando a {args.tamano}")
    except ImportError:
        it = archivos

    t0 = time.time()
    filas = []
    for f in it:
        try:
            filas.append(procesar_archivo(f, dir_dcm, args.tamano, args.verificar))
        except Exception as e:  # un archivo corrupto no detiene el lote
            filas.append(dict(id=f.stem, archivo_entrada=str(f), estado=f"ERROR: {e!r}"))
    total_s = time.time() - t0

    df = pd.DataFrame(filas)
    ok_mask = df["estado"].eq("ok")
    err_mask = df["estado"].str.startswith("ERROR")
    df.to_csv(dir_reg / "registro_reescalado.csv", index=False)

    # Muestras PNG: solo entre las procesadas sin error
    ids_validos = df.loc[~err_mask, "id"].tolist()
    rng = np.random.default_rng(args.semilla)
    n_m = min(args.n_muestras, len(ids_validos))
    ids_m = sorted(rng.choice(ids_validos, n_m, replace=False).tolist()) if n_m else []
    muestras = generar_muestras(ids_m, dir_dcm, dir_reg / "muestras_png",
                                dir_reg / "montaje_muestra.png") if n_m else []

    df_ok = df[~err_mask]
    tam_in = (df_ok["alto_entrada"].astype(int).astype(str) + "x" + df_ok["ancho_entrada"].astype(int).astype(str)
              ).value_counts().to_dict() if len(df_ok) else {}
    resumen = dict(
        n_encontradas=len(archivos),
        n_ok=int(ok_mask.sum()),
        n_advertencia=int((~ok_mask & ~err_mask).sum()),
        n_errores=int(err_mask.sum()),
        n_no_cuadradas=int((df_ok["es_cuadrada"] == False).sum()) if len(df_ok) else 0,  # noqa: E712
        tamanos_entrada={str(k): int(v) for k, v in list(tam_in.items())[:10]},
        tiempo_ms_medio=float(df_ok["tiempo_ms"].mean()) if len(df_ok) else 0.0,
        tiempo_total_s=total_s,
    )
    meta = dict(
        fecha=dt.datetime.now().isoformat(timespec="seconds"),
        parametros=dict(entrada=str(entrada), salida=str(salida), extension=args.extension,
                        tamano=args.tamano, interpolacion=NOMBRE_INTERPOLACION,
                        formato_salida="DICOM 16 bits MONOCHROME2 sin comprimir",
                        semilla=args.semilla, n_muestras=n_m, verificar=args.verificar),
        versiones=dict(python=platform.python_version(), numpy=np.__version__,
                       opencv=cv2.__version__, pydicom=pydicom.__version__, pandas=pd.__version__),
        resumen=resumen,
        ids_muestra=ids_m,
    )
    (dir_reg / "registro_reescalado.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if len(df_ok):
        escribir_md(dir_reg / "registro_reescalado.md", meta, df_ok, muestras)

    print("\nResumen:", json.dumps(resumen, indent=2, ensure_ascii=False))
    print(f"Registro en: {dir_reg}")
    for _, r in df[err_mask].head(10).iterrows():
        print("ERROR", r["id"], r["estado"])

    if args.mlflow:
        import mlflow
        mlflow.set_experiment("preprocesamiento_reescalado")
        with mlflow.start_run():
            mlflow.log_params({k: v for k, v in meta["parametros"].items()})
            mlflow.log_metrics({k: v for k, v in resumen.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(dir_reg / "registro_reescalado.csv"))
            mlflow.log_artifact(str(dir_reg / "registro_reescalado.json"))
            mlflow.log_artifact(str(dir_reg / "montaje_muestra.png"))


if __name__ == "__main__":
    main()
