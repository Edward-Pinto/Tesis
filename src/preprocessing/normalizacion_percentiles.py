"""
normalizacion_percentiles.py
============================

Paso 5 del preprocesamiento previo al baricentro de Wasserstein:

    5. Clip por percentiles 1-99 y reescalado a [0, 1].

¿Qué hace y por qué?
--------------------
Para CADA imagen, de forma independiente:

    1. Calcula lo = percentil `p_bajo` (1 por defecto) y hi = percentil `p_alto` (99).
    2. Recorta (clip) los valores: todo lo menor que `lo` pasa a valer `lo`, y todo lo
       mayor que `hi` pasa a valer `hi`.
    3. Reescala linealmente: x_norm = (x_clip - lo) / (hi - lo)   ->  rango [0, 1].

Esto es necesario antes del baricentro porque el transporte óptimo trabaja con
"masa": las imágenes se convierten en distribuciones (suman 1). Si una imagen
tiene unos pocos píxeles extremos (objetos metálicos, restos de marcadores,
fondo totalmente negro) el rango útil de las demás intensidades se comprime y
esa imagen aporta una distribución de masa muy distinta a las otras solo por
una diferencia de exposición, no de anatomía. Los percentiles 1-99 son un
estiramiento de contraste robusto a esos extremos y dejan todas las imágenes en
una escala común.

Detalles que conviene saber
---------------------------
* Los percentiles son POR IMAGEN (no globales). Los valores `lo` y `hi` usados
  se guardan en el registro (CSV) para poder revertir o auditar la operación.
* Por defecto los percentiles se calculan sobre TODOS los píxeles. Si tus
  imágenes tienen mucho fondo negro (relleno del recorte cuadrado), el percentil
  1 puede caer sobre ese fondo. Con `--ignorar-fondo` los percentiles se
  calculan solo sobre píxeles con valor > mínimo de la imagen (el clip y el
  reescalado se aplican igual a toda la imagen).
* Si hi - lo es ~0 (imagen casi constante) la imagen no se puede normalizar:
  se escribe en ceros y se marca `estado = advertencia: imagen sin contraste`.
* Tras el paso la imagen es float32 en [0, 1]. Aproximadamente un 1 % de los
  píxeles queda exactamente en 0 y otro 1 % exactamente en 1 (es el efecto del clip).

Formatos de salida (--formato)
------------------------------
    npy  (por defecto)  float32 en [0,1], sin pérdida. Recomendado: los pasos 6-8
                        (suavizado, masa, baricentro) trabajan en float.
    dcm                 DICOM 16 bits: se guarda round(x * 65535). Para recuperar
                        el valor: pixel_array / 65535. Cuantiza (error máx. ~7.6e-6).
    png                 PNG 16 bits con la misma convención (x * 65535).

Uso (Anaconda Prompt, entorno `tesis`)
--------------------------------------
    python src/preprocessing/normalizacion_percentiles.py \
        --entrada data/processed/Final_preprocessed/step_4/AP/dcm \
        --salida  data/processed/Final_preprocessed/step_5/AP

        E:\Tesis\data\processed\Final_preprocessed\step_4\AP\dcm

    # DICOM de salida, percentiles 2-98, prueba con 50 imágenes
    python src/normalizacion_percentiles.py --entrada ... --salida ... ^
        --formato dcm --p-bajo 2 --p-alto 98 --limite 50

Estructura de salida
--------------------
    <salida>/
    ├── datos/<id>.npy|.dcm|.png                imágenes normalizadas (paso 5)
    └── registro/
        ├── registro_normalizacion.csv          una fila por imagen (lo, hi, % clip, estadísticas)
        ├── registro_normalizacion.json         parámetros, versiones y resumen
        ├── registro_normalizacion.md           informe legible
        ├── montaje_muestra.png                 cuadrícula de 30 imágenes
        ├── distribucion_percentiles.png        histogramas de lo/hi y ejemplo antes/después
        └── muestras_png/<id>.png               30 PNG de 8 bits (x*255, sin ventana extra)

Las muestras se leen DESDE los archivos ya guardados, para mostrar lo que
realmente quedó en disco.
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

EPS_CONTRASTE = 1e-6   # si (hi - lo) <= EPS * max(1, |hi|) la imagen se considera sin contraste


# ----------------------------------------------------------------------------
# Lectura
# ----------------------------------------------------------------------------
def leer_entrada(ruta: Path) -> tuple[np.ndarray, pydicom.Dataset | None]:
    """Lee .dcm / .png / .npy y devuelve (float32 2D, dataset|None)."""
    suf = ruta.suffix.lower()
    if suf == ".dcm":
        ds = pydicom.dcmread(str(ruta))
        img = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            img = img.max() - img
        return img, ds
    if suf == ".npy":
        return np.load(ruta).astype(np.float32), None
    raw = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise IOError(f"No se pudo leer {ruta}")
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    img = raw.astype(np.float32)
    return (img * 257.0 if raw.dtype == np.uint8 else img), None


def leer_salida(ruta: Path) -> np.ndarray:
    """Relee un archivo de salida y lo devuelve como float32 en [0,1]."""
    suf = ruta.suffix.lower()
    if suf == ".npy":
        return np.load(ruta).astype(np.float32)
    if suf == ".dcm":
        return pydicom.dcmread(str(ruta)).pixel_array.astype(np.float32) / 65535.0
    return cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0


# ----------------------------------------------------------------------------
# Paso 5
# ----------------------------------------------------------------------------
def normalizar_percentiles(img: np.ndarray, p_bajo: float = 1.0, p_alto: float = 99.0,
                           ignorar_fondo: bool = False) -> tuple[np.ndarray, dict]:
    """Clip por percentiles y reescalado a [0,1].

    Returns
    -------
    norm : float32 2D en [0,1].
    info : dict con lo, hi, frac_clip_bajo, frac_clip_alto, sin_contraste.
    """
    base = img[img > img.min()] if ignorar_fondo and (img > img.min()).any() else img
    lo, hi = np.percentile(base, [p_bajo, p_alto])
    lo, hi = float(lo), float(hi)

    info = dict(
        p_lo=lo, p_hi=hi,
        frac_clip_bajo=float((img < lo).mean()),
        frac_clip_alto=float((img > hi).mean()),
        sin_contraste=False,
    )
    if hi - lo <= EPS_CONTRASTE * max(1.0, abs(hi)):
        info["sin_contraste"] = True
        return np.zeros_like(img, dtype=np.float32), info

    norm = (np.clip(img, lo, hi) - lo) / (hi - lo)
    return norm.astype(np.float32), info


# ----------------------------------------------------------------------------
# Escritura
# ----------------------------------------------------------------------------
def guardar_salida(norm: np.ndarray, ds_origen: pydicom.Dataset | None, ruta: Path,
                   formato: str, comentario: str = "") -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if formato == "npy":
        np.save(ruta, norm.astype(np.float32))
        return
    u16 = np.clip(np.round(norm * 65535.0), 0, 65535).astype(np.uint16)
    if formato == "png":
        if not cv2.imwrite(str(ruta), u16):
            raise IOError(f"No se pudo escribir {ruta}")
        return

    # formato == "dcm"
    if ds_origen is not None:
        ds = copy.deepcopy(ds_origen)
    else:
        ds = pydicom.Dataset()
        ds.file_meta = pydicom.dataset.FileMetaDataset()
        ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
        ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID
        ds.PatientID = ruta.stem
        ds.Modality = "CR"
    for tag in ("PixelSpacing", "ImagerPixelSpacing", "WindowCenter", "WindowWidth",
                "RescaleSlope", "RescaleIntercept"):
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
    ds.ImageComments = (comentario + " | valor_normalizado = pixel/65535")[:1024]
    ds.save_as(str(ruta))


# ----------------------------------------------------------------------------
# Procesamiento de un archivo
# ----------------------------------------------------------------------------
def procesar_archivo(ruta: Path, dir_datos: Path, formato: str, p_bajo: float,
                     p_alto: float, ignorar_fondo: bool) -> dict:
    t0 = time.perf_counter()
    img, ds = leer_entrada(ruta)
    norm, info = normalizar_percentiles(img, p_bajo, p_alto, ignorar_fondo)

    destino = dir_datos / f"{ruta.stem}.{formato}"
    guardar_salida(norm, ds, destino, formato,
                   comentario=f"Paso 5: clip percentiles {p_bajo}-{p_alto} y reescalado a [0,1]")

    fila = dict(
        id=ruta.stem, archivo_entrada=str(ruta), archivo_salida=str(destino),
        alto=img.shape[0], ancho=img.shape[1],
        in_min=float(img.min()), in_max=float(img.max()), in_media=float(img.mean()),
        **info,
        out_min=float(norm.min()), out_max=float(norm.max()),
        out_media=float(norm.mean()), out_std=float(norm.std()),
        estado="advertencia: imagen sin contraste" if info["sin_contraste"] else "ok",
        tiempo_ms=round((time.perf_counter() - t0) * 1000, 2),
    )
    return fila


# ----------------------------------------------------------------------------
# Muestras y figuras
# ----------------------------------------------------------------------------
def generar_muestras(df: pd.DataFrame, ids: list[str], dir_png: Path, ruta_montaje: Path) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dir_png.mkdir(parents=True, exist_ok=True)
    filas = df.set_index("id")
    imgs, info = [], []
    for i in ids:
        a = leer_salida(Path(filas.loc[i, "archivo_salida"]))
        cv2.imwrite(str(dir_png / f"{i}.png"), np.round(np.clip(a, 0, 1) * 255).astype(np.uint8))
        imgs.append((i, a))
        info.append(dict(id=i, forma=f"{a.shape[0]}x{a.shape[1]}", min=float(a.min()), max=float(a.max()),
                         lo=float(filas.loc[i, "p_lo"]), hi=float(filas.loc[i, "p_hi"]),
                         archivo_png=f"muestras_png/{i}.png"))

    ncols = 6
    nrows = int(np.ceil(len(imgs) / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.8 * nrows), squeeze=False)
    for a_ in ax.ravel():
        a_.axis("off")
    for a_, (i, a), m in zip(ax.ravel(), imgs, info):
        a_.imshow(a, cmap="gray", vmin=0, vmax=1)
        a_.set_title(f"{i[:8]}\n[{m['min']:.2f}, {m['max']:.2f}]", fontsize=7)
    fig.suptitle(f"Muestra de {len(imgs)} imágenes normalizadas a [0,1] (leídas desde disco)", fontsize=10)
    plt.tight_layout()
    fig.savefig(ruta_montaje, dpi=110)
    plt.close(fig)
    return info


def figura_percentiles(df: pd.DataFrame, id_ejemplo: str, ruta: Path) -> None:
    """Histogramas de lo/hi en todo el dataset y ejemplo antes/después."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fila = df.set_index("id").loc[id_ejemplo]
    antes, _ = leer_entrada(Path(fila["archivo_entrada"]))
    despues = leer_salida(Path(fila["archivo_salida"]))

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    ax[0].hist(df["p_lo"], bins=40, color="#4477aa"); ax[0].set_title("Percentil bajo (lo) por imagen")
    ax[1].hist(df["p_hi"], bins=40, color="#cc6677"); ax[1].set_title("Percentil alto (hi) por imagen")
    ax[2].hist(antes.ravel(), bins=100, color="gray")
    ax[2].axvline(fila["p_lo"], color="b"); ax[2].axvline(fila["p_hi"], color="r")
    ax[2].set_title(f"Antes ({id_ejemplo[:8]}): lo azul, hi rojo")
    ax[3].hist(despues.ravel(), bins=100, color="gray"); ax[3].set_title("Después: rango [0,1]")
    for a in ax:
        a.set_yscale("log") if a in (ax[2], ax[3]) else None
    plt.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Informe Markdown
# ----------------------------------------------------------------------------
def escribir_md(ruta: Path, meta: dict, df: pd.DataFrame, muestras: list[dict]) -> None:
    r, p = meta["resumen"], meta["parametros"]
    L = [
        "# Registro del paso 5: clip por percentiles y reescalado a [0,1]", "",
        f"- **Fecha de ejecución:** {meta['fecha']}",
        f"- **Percentiles:** {p['p_bajo']} - {p['p_alto']} (por imagen)",
        f"- **Percentiles calculados ignorando fondo:** {p['ignorar_fondo']}",
        f"- **Formato de salida:** `{p['formato']}`"
        + (" (float32 en [0,1])" if p["formato"] == "npy" else " (valor = pixel / 65535)"),
        f"- **Carpeta de entrada:** `{p['entrada']}`",
        f"- **Carpeta de salida:** `{p['salida']}`",
        f"- **Semilla (muestras):** {p['semilla']}", "",
        "## Resumen", "",
        "| Métrica | Valor |", "|---|---|",
        f"| Imágenes encontradas | {r['n_encontradas']} |",
        f"| Correctas | {r['n_ok']} |",
        f"| Con advertencia (sin contraste) | {r['n_advertencia']} |",
        f"| Con error | {r['n_errores']} |",
        f"| lo medio (mín - máx) | {r['lo_medio']:.1f} ({r['lo_min']:.1f} - {r['lo_max']:.1f}) |",
        f"| hi medio (mín - máx) | {r['hi_medio']:.1f} ({r['hi_min']:.1f} - {r['hi_max']:.1f}) |",
        f"| % píxeles recortados abajo (media) | {100*r['frac_clip_bajo_media']:.2f} % |",
        f"| % píxeles recortados arriba (media) | {100*r['frac_clip_alto_media']:.2f} % |",
        f"| Media de intensidad de salida | {r['out_media_media']:.3f} |",
        f"| Tiempo medio por imagen (ms) | {r['tiempo_ms_medio']:.2f} |",
        f"| Tiempo total (s) | {r['tiempo_total_s']:.1f} |", "",
        "## Entorno", "", "| Componente | Versión |", "|---|---|",
    ]
    L += [f"| {k} | {v} |" for k, v in meta["versiones"].items()]
    L += ["", "## Distribución de los percentiles", "", "![Percentiles](distribucion_percentiles.png)", "",
          "## Muestra de salida", "", "![Montaje](montaje_muestra.png)", "",
          "| ID | Forma | Mín | Máx | lo usado | hi usado | PNG |", "|---|---|---|---|---|---|---|"]
    L += [f"| {m['id']} | {m['forma']} | {m['min']:.3f} | {m['max']:.3f} | {m['lo']:.1f} | {m['hi']:.1f} | "
          f"[{m['archivo_png']}]({m['archivo_png']}) |" for m in muestras]
    L += ["", "> Los PNG de muestra son x*255 (8 bits) solo para visualizar; los datos reales "
          "están en los archivos de `datos/`.", ""]
    ruta.write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Paso 5: clip por percentiles y reescalado a [0,1].")
    ap.add_argument("--entrada", required=True, help="Carpeta con las imágenes del paso 4")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--extension", choices=["dcm", "png", "npy"], default="dcm", help="Formato de la entrada")
    ap.add_argument("--formato", choices=["npy", "dcm", "png"], default="npy", help="Formato de la salida")
    ap.add_argument("--p-bajo", type=float, default=1.0)
    ap.add_argument("--p-alto", type=float, default=99.0)
    ap.add_argument("--ignorar-fondo", action="store_true",
                    help="Calcula los percentiles solo con píxeles > mínimo de la imagen")
    ap.add_argument("--n-muestras", type=int, default=30)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--limite", type=int, default=0, help="Procesar solo las primeras N (0 = todas)")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)

    if not (0 <= args.p_bajo < args.p_alto <= 100):
        raise SystemExit("Se requiere 0 <= p-bajo < p-alto <= 100")

    entrada, salida = Path(args.entrada), Path(args.salida)
    dir_datos, dir_reg = salida / "datos", salida / "registro"
    dir_reg.mkdir(parents=True, exist_ok=True)

    archivos = sorted(entrada.glob(f"*.{args.extension}"))
    if not archivos:
        raise SystemExit(f"No hay archivos .{args.extension} en {entrada}")
    if args.limite:
        archivos = archivos[: args.limite]

    try:
        from tqdm import tqdm
        it = tqdm(archivos, desc="Normalizando")
    except ImportError:
        it = archivos

    t0 = time.time()
    filas = []
    for f in it:
        try:
            filas.append(procesar_archivo(f, dir_datos, args.formato, args.p_bajo,
                                          args.p_alto, args.ignorar_fondo))
        except Exception as e:
            filas.append(dict(id=f.stem, archivo_entrada=str(f), estado=f"ERROR: {e!r}"))
    total_s = time.time() - t0

    df = pd.DataFrame(filas)
    df.to_csv(dir_reg / "registro_normalizacion.csv", index=False)
    err = df["estado"].str.startswith("ERROR")
    df_ok = df[~err].reset_index(drop=True)

    muestras: list[dict] = []
    if len(df_ok):
        rng = np.random.default_rng(args.semilla)
        n_m = min(args.n_muestras, len(df_ok))
        ids_m = sorted(rng.choice(df_ok["id"].tolist(), n_m, replace=False).tolist())
        muestras = generar_muestras(df_ok, ids_m, dir_reg / "muestras_png", dir_reg / "montaje_muestra.png")
        figura_percentiles(df_ok, ids_m[0], dir_reg / "distribucion_percentiles.png")

    resumen = dict(
        n_encontradas=len(archivos),
        n_ok=int((df["estado"] == "ok").sum()),
        n_advertencia=int((~err & (df["estado"] != "ok")).sum()),
        n_errores=int(err.sum()),
        lo_medio=float(df_ok["p_lo"].mean()) if len(df_ok) else 0.0,
        lo_min=float(df_ok["p_lo"].min()) if len(df_ok) else 0.0,
        lo_max=float(df_ok["p_lo"].max()) if len(df_ok) else 0.0,
        hi_medio=float(df_ok["p_hi"].mean()) if len(df_ok) else 0.0,
        hi_min=float(df_ok["p_hi"].min()) if len(df_ok) else 0.0,
        hi_max=float(df_ok["p_hi"].max()) if len(df_ok) else 0.0,
        frac_clip_bajo_media=float(df_ok["frac_clip_bajo"].mean()) if len(df_ok) else 0.0,
        frac_clip_alto_media=float(df_ok["frac_clip_alto"].mean()) if len(df_ok) else 0.0,
        out_media_media=float(df_ok["out_media"].mean()) if len(df_ok) else 0.0,
        tiempo_ms_medio=float(df_ok["tiempo_ms"].mean()) if len(df_ok) else 0.0,
        tiempo_total_s=total_s,
    )
    meta = dict(
        fecha=dt.datetime.now().isoformat(timespec="seconds"),
        parametros=dict(entrada=str(entrada), salida=str(salida), extension=args.extension,
                        formato=args.formato, p_bajo=args.p_bajo, p_alto=args.p_alto,
                        ignorar_fondo=args.ignorar_fondo, semilla=args.semilla,
                        n_muestras=len(muestras)),
        versiones=dict(python=platform.python_version(), numpy=np.__version__,
                       opencv=cv2.__version__, pydicom=pydicom.__version__, pandas=pd.__version__),
        resumen=resumen,
        ids_muestra=[m["id"] for m in muestras],
    )
    (dir_reg / "registro_normalizacion.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if len(df_ok):
        escribir_md(dir_reg / "registro_normalizacion.md", meta, df_ok, muestras)

    print("\nResumen:", json.dumps(resumen, indent=2, ensure_ascii=False))
    print(f"Registro en: {dir_reg}")
    for _, r in df[err].head(10).iterrows():
        print("ERROR", r["id"], r["estado"])

    if args.mlflow:
        import mlflow
        mlflow.set_experiment("preprocesamiento_normalizacion")
        with mlflow.start_run():
            mlflow.log_params(meta["parametros"])
            mlflow.log_metrics({k: v for k, v in resumen.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(dir_reg / "registro_normalizacion.csv"))
            mlflow.log_artifact(str(dir_reg / "registro_normalizacion.json"))


if __name__ == "__main__":
    main()
