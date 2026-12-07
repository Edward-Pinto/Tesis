"""
suavizado_gaussiano.py
======================

Paso 6 del preprocesamiento previo al baricentro de Wasserstein:

    6. Suavizado gaussiano con sigma ~ 1.

¿Qué hace y por qué?
--------------------
Convoluciona cada imagen (float32 en [0,1], salida del paso 5) con un núcleo
gaussiano 2D de desviación estándar `sigma` (en píxeles).

    img_suave = G_sigma * img

Motivos para hacerlo antes del baricentro:
  * El transporte óptimo con regularización entrópica (Sinkhorn) mueve "masa"
    píxel a píxel. El ruido de alta frecuencia (granulado de la radiografía,
    artefactos del reescalado y del inpainting) crea muchos picos de masa
    pequeños e inconexos que el algoritmo intenta transportar como si fueran
    estructuras reales. Suavizar produce distribuciones más regulares.
  * Mejora la estabilidad numérica y la convergencia de Sinkhorn.
  * Con sigma ~ 1 solo se atenúa el ruido fino; las estructuras anatómicas
    (costillas, clavículas, silueta cardiaca, bordes pulmonares) se conservan.
    Un sigma mayor empezaría a borrar bordes finos.

Detalles técnicos
-----------------
* Núcleo: tamaño explícito ksize = 2*ceil(4*sigma) + 1 (con sigma=1 -> 9x9),
  es decir, se trunca a 4 sigmas. Los pesos son positivos y suman 1.
* Bordes: reflexión (`BORDER_REFLECT_101`), para no introducir bordes oscuros.
* Como el núcleo es no negativo y suma 1, el resultado queda dentro de
  [min, max] de la entrada: si la entrada está en [0,1], la salida también.
  El valor 0 y el 1 exactos del clip (paso 5) se atenúan cerca de los bordes de
  las zonas recortadas, así que min/max de la salida pueden ser algo menores
  que 0/1 en extremo; es el comportamiento esperado.
* El paso 7 vuelve a normalizar a suma 1, por lo que la media de la imagen no
  necesita preservarse exactamente aquí.

Formatos
--------
Entrada (--extension): npy (por defecto, salida del paso 5), dcm o png de 16
bits (se interpretan como valor/65535).
Salida (--formato):
    npy  (por defecto)  float32 sin pérdida. Recomendado para los pasos 7-8.
    dcm                 DICOM 16 bits con valor = round(x*65535).
    png                 PNG 16 bits con la misma convención.

Uso (Anaconda Prompt, entorno `tesis`)
--------------------------------------
    python src/preprocessing/suavizado_gaussiano.py \
        --entrada data/processed/Final_preprocessed/step_5/AP/datos \
        --salida  data/processed/Final_preprocessed/step_6/AP

        E:\Tesis\data\processed\Final_preprocessed\step_5\AP\datos
    # sigma distinto y prueba con 50 imágenes
    python src/suavizado_gaussiano.py --entrada ... --salida ... --sigma 1.5 --limite 50

Estructura de salida
--------------------
    <salida>/
    ├── datos/<id>.npy|.dcm|.png                  imágenes suavizadas (paso 6)
    └── registro/
        ├── registro_suavizado.csv                una fila por imagen (estadísticas, nitidez)
        ├── registro_suavizado.json               parámetros, versiones y resumen
        ├── registro_suavizado.md                 informe legible
        ├── montaje_muestra.png                   30 imágenes suavizadas
        ├── perfil_intensidad.png                 perfil de una fila: antes vs. después
        └── muestras_png/<id>.png                 30 comparaciones: antes | después | diferencia

Cada PNG de muestra es un tríptico de 8 bits: [antes | después | |diferencia| x ganancia].
La ganancia (--ganancia-dif, 8 por defecto) solo amplifica la diferencia para que
se vea; no afecta a los datos. Las muestras se leen desde los archivos ya guardados.

Métricas del registro
---------------------
    mae_cambio       error absoluto medio entre antes y después (cuánto cambió la imagen)
    max_cambio       mayor cambio absoluto en un píxel
    std_in/std_out   desviación estándar de la intensidad
    nitidez_in/out   varianza del Laplaciano (más alta = más detalle fino / ruido)
    ratio_nitidez    nitidez_out / nitidez_in (debe ser < 1: el suavizado reduce el detalle fino)
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import platform
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

TOL_RANGO = 1e-3   # tolerancia para considerar la entrada dentro de [0,1]


# ----------------------------------------------------------------------------
# Lectura (siempre devuelve float32; dcm/png se interpretan como valor/65535)
# ----------------------------------------------------------------------------
def leer_imagen(ruta: Path) -> tuple[np.ndarray, pydicom.Dataset | None]:
    suf = ruta.suffix.lower()
    if suf == ".npy":
        return np.load(ruta).astype(np.float32), None
    if suf == ".dcm":
        ds = pydicom.dcmread(str(ruta))
        img = ds.pixel_array.astype(np.float32) / 65535.0
        return img, ds
    raw = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise IOError(f"No se pudo leer {ruta}")
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    return raw.astype(np.float32) / (255.0 if raw.dtype == np.uint8 else 65535.0), None


# ----------------------------------------------------------------------------
# Paso 6
# ----------------------------------------------------------------------------
def suavizar_gaussiano(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Suavizado gaussiano con núcleo truncado a 4 sigmas y bordes reflejados."""
    if sigma <= 0:
        raise ValueError("sigma debe ser > 0")
    k = 2 * math.ceil(4 * sigma) + 1
    return cv2.GaussianBlur(img.astype(np.float32), (k, k), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT_101)


def nitidez(img: np.ndarray) -> float:
    """Varianza del Laplaciano: medida simple de detalle fino/ruido."""
    return float(cv2.Laplacian(img.astype(np.float32), cv2.CV_32F).var())


# ----------------------------------------------------------------------------
# Escritura
# ----------------------------------------------------------------------------
def guardar_salida(img: np.ndarray, ds_origen: pydicom.Dataset | None, ruta: Path,
                   formato: str, comentario: str = "") -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if formato == "npy":
        np.save(ruta, img.astype(np.float32))
        return
    u16 = np.clip(np.round(img * 65535.0), 0, 65535).astype(np.uint16)
    if formato == "png":
        if not cv2.imwrite(str(ruta), u16):
            raise IOError(f"No se pudo escribir {ruta}")
        return

    if ds_origen is not None:
        ds = copy.deepcopy(ds_origen)
    else:
        fm = pydicom.dataset.FileMetaDataset()
        fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"  # Secondary Capture
        fm.MediaStorageSOPInstanceUID = generate_uid()
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = pydicom.dataset.FileDataset(str(ruta), {}, file_meta=fm, preamble=b"\0" * 128)
        ds.SOPClassUID = fm.MediaStorageSOPClassUID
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
    ds.ImageComments = (comentario + " | valor = pixel/65535")[:1024]
    ds.save_as(str(ruta))


# ----------------------------------------------------------------------------
# Procesamiento de un archivo
# ----------------------------------------------------------------------------
def procesar_archivo(ruta: Path, dir_datos: Path, formato: str, sigma: float) -> dict:
    t0 = time.perf_counter()
    img, ds = leer_imagen(ruta)
    suave = suavizar_gaussiano(img, sigma)

    destino = dir_datos / f"{ruta.stem}.{formato}"
    guardar_salida(suave, ds, destino, formato, comentario=f"Paso 6: suavizado gaussiano sigma={sigma}")

    fuera = bool(img.min() < -TOL_RANGO or img.max() > 1 + TOL_RANGO)
    dif = np.abs(suave - img)
    n_in, n_out = nitidez(img), nitidez(suave)
    return dict(
        id=ruta.stem, archivo_entrada=str(ruta), archivo_salida=str(destino),
        alto=img.shape[0], ancho=img.shape[1],
        in_min=float(img.min()), in_max=float(img.max()), in_media=float(img.mean()), std_in=float(img.std()),
        out_min=float(suave.min()), out_max=float(suave.max()), out_media=float(suave.mean()),
        std_out=float(suave.std()),
        mae_cambio=float(dif.mean()), max_cambio=float(dif.max()),
        nitidez_in=n_in, nitidez_out=n_out, ratio_nitidez=(n_out / n_in) if n_in > 0 else np.nan,
        estado="advertencia: entrada fuera de [0,1]" if fuera else "ok",
        tiempo_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


# ----------------------------------------------------------------------------
# Muestras y figuras
# ----------------------------------------------------------------------------
def _u8(a: np.ndarray) -> np.ndarray:
    return np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)


def generar_muestras(df: pd.DataFrame, ids: list[str], dir_png: Path, ruta_montaje: Path,
                     ganancia: float) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dir_png.mkdir(parents=True, exist_ok=True)
    filas = df.set_index("id")
    info, suaves = [], []
    sep = np.full((224, 4), 255, np.uint8)
    for i in ids:
        antes, _ = leer_imagen(Path(filas.loc[i, "archivo_entrada"]))
        despues, _ = leer_imagen(Path(filas.loc[i, "archivo_salida"]))
        dif = np.clip(np.abs(despues - antes) * ganancia, 0, 1)
        h = antes.shape[0]
        sepa = np.full((h, 4), 255, np.uint8)
        tript = np.hstack([_u8(antes), sepa, _u8(despues), sepa, _u8(dif)])
        cv2.imwrite(str(dir_png / f"{i}.png"), tript)
        suaves.append((i, despues))
        info.append(dict(id=i, mae=float(filas.loc[i, "mae_cambio"]),
                         ratio_nitidez=float(filas.loc[i, "ratio_nitidez"]),
                         archivo_png=f"muestras_png/{i}.png"))

    ncols = 6
    nrows = int(np.ceil(len(suaves) / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.8 * nrows), squeeze=False)
    for a_ in ax.ravel():
        a_.axis("off")
    for a_, (i, a), m in zip(ax.ravel(), suaves, info):
        a_.imshow(a, cmap="gray", vmin=0, vmax=1)
        a_.set_title(f"{i[:8]}\nnitidez x{m['ratio_nitidez']:.2f}", fontsize=7)
    fig.suptitle(f"Muestra de {len(suaves)} imágenes suavizadas (leídas desde disco)", fontsize=10)
    plt.tight_layout()
    fig.savefig(ruta_montaje, dpi=110)
    plt.close(fig)
    return info


def figura_perfil(df: pd.DataFrame, id_ejemplo: str, ruta: Path) -> None:
    """Perfil de la fila central: antes vs. después, y recorte ampliado."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = df.set_index("id").loc[id_ejemplo]
    antes, _ = leer_imagen(Path(f["archivo_entrada"]))
    despues, _ = leer_imagen(Path(f["archivo_salida"]))
    fila = antes.shape[0] // 2
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(antes[fila], lw=0.9, label="antes (paso 5)")
    ax[0].plot(despues[fila], lw=1.4, label="después (paso 6)")
    ax[0].set_title(f"Perfil de la fila {fila} ({id_ejemplo[:8]})"); ax[0].legend()
    ax[0].set_xlabel("columna"); ax[0].set_ylabel("intensidad [0,1]")
    s = slice(fila - 30, fila + 30)
    ax[1].plot(antes[fila, s.start:s.start + 60], lw=0.9, label="antes")
    ax[1].plot(despues[fila, s.start:s.start + 60], lw=1.4, label="después")
    ax[1].set_title("Zoom (60 px)"); ax[1].legend()
    plt.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Informe Markdown
# ----------------------------------------------------------------------------
def escribir_md(ruta: Path, meta: dict, muestras: list[dict]) -> None:
    r, p = meta["resumen"], meta["parametros"]
    L = [
        "# Registro del paso 6: suavizado gaussiano", "",
        f"- **Fecha de ejecución:** {meta['fecha']}",
        f"- **sigma:** {p['sigma']} px (núcleo {p['ksize']}x{p['ksize']}, truncado a 4 sigmas, bordes reflejados)",
        f"- **Formato de salida:** `{p['formato']}`"
        + (" (float32)" if p["formato"] == "npy" else " (valor = pixel / 65535)"),
        f"- **Carpeta de entrada:** `{p['entrada']}`",
        f"- **Carpeta de salida:** `{p['salida']}`",
        f"- **Semilla (muestras):** {p['semilla']}", "",
        "## Resumen", "", "| Métrica | Valor |", "|---|---|",
        f"| Imágenes encontradas | {r['n_encontradas']} |",
        f"| Correctas | {r['n_ok']} |",
        f"| Con advertencia | {r['n_advertencia']} |",
        f"| Con error | {r['n_errores']} |",
        f"| Cambio absoluto medio (MAE) | {r['mae_medio']:.5f} |",
        f"| Cambio máximo en un píxel | {r['max_cambio_max']:.4f} |",
        f"| Desv. estándar de intensidad (antes -> después) | {r['std_in_media']:.4f} -> {r['std_out_media']:.4f} |",
        f"| Razón de nitidez media (después/antes) | {r['ratio_nitidez_media']:.3f} |",
        f"| Mín / máx de salida (global) | {r['out_min_global']:.4f} / {r['out_max_global']:.4f} |",
        f"| Tiempo medio por imagen (ms) | {r['tiempo_ms_medio']:.2f} |",
        f"| Tiempo total (s) | {r['tiempo_total_s']:.1f} |", "",
        "## Entorno", "", "| Componente | Versión |", "|---|---|",
    ]
    L += [f"| {k} | {v} |" for k, v in meta["versiones"].items()]
    L += ["", "## Perfil de intensidad", "", "![Perfil](perfil_intensidad.png)", "",
          "## Muestra de salida", "", "![Montaje](montaje_muestra.png)", "",
          f"Cada PNG de `muestras_png/` es un tríptico: antes | después | |diferencia| x {p['ganancia_dif']}.", "",
          "| ID | MAE | Razón de nitidez | PNG |", "|---|---|---|---|"]
    L += [f"| {m['id']} | {m['mae']:.5f} | {m['ratio_nitidez']:.3f} | [{m['archivo_png']}]({m['archivo_png']}) |"
          for m in muestras]
    L += [""]
    ruta.write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Paso 6: suavizado gaussiano con registro y muestras PNG.")
    ap.add_argument("--entrada", required=True, help="Carpeta con las imágenes del paso 5")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--extension", choices=["npy", "dcm", "png"], default="npy", help="Formato de la entrada")
    ap.add_argument("--formato", choices=["npy", "dcm", "png"], default="npy", help="Formato de la salida")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--n-muestras", type=int, default=30)
    ap.add_argument("--ganancia-dif", type=float, default=8.0, help="Amplificación de la diferencia en las muestras")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--limite", type=int, default=0, help="Procesar solo las primeras N (0 = todas)")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)

    if args.sigma <= 0:
        raise SystemExit("--sigma debe ser > 0")
    ksize = 2 * math.ceil(4 * args.sigma) + 1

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
        it = tqdm(archivos, desc=f"Suavizado sigma={args.sigma}")
    except ImportError:
        it = archivos

    t0 = time.time()
    filas = []
    for f in it:
        try:
            filas.append(procesar_archivo(f, dir_datos, args.formato, args.sigma))
        except Exception as e:
            filas.append(dict(id=f.stem, archivo_entrada=str(f), estado=f"ERROR: {e!r}"))
    total_s = time.time() - t0

    df = pd.DataFrame(filas)
    df.to_csv(dir_reg / "registro_suavizado.csv", index=False)
    err = df["estado"].str.startswith("ERROR")
    df_ok = df[~err].reset_index(drop=True)

    muestras: list[dict] = []
    if len(df_ok):
        rng = np.random.default_rng(args.semilla)
        n_m = min(args.n_muestras, len(df_ok))
        ids_m = sorted(rng.choice(df_ok["id"].tolist(), n_m, replace=False).tolist())
        muestras = generar_muestras(df_ok, ids_m, dir_reg / "muestras_png",
                                    dir_reg / "montaje_muestra.png", args.ganancia_dif)
        figura_perfil(df_ok, ids_m[0], dir_reg / "perfil_intensidad.png")

    def m(col, f=np.mean):
        return float(f(df_ok[col])) if len(df_ok) else 0.0

    resumen = dict(
        n_encontradas=len(archivos),
        n_ok=int((df["estado"] == "ok").sum()),
        n_advertencia=int((~err & (df["estado"] != "ok")).sum()),
        n_errores=int(err.sum()),
        mae_medio=m("mae_cambio"), max_cambio_max=m("max_cambio", np.max),
        std_in_media=m("std_in"), std_out_media=m("std_out"),
        ratio_nitidez_media=m("ratio_nitidez"),
        out_min_global=m("out_min", np.min), out_max_global=m("out_max", np.max),
        tiempo_ms_medio=m("tiempo_ms"), tiempo_total_s=total_s,
    )
    meta = dict(
        fecha=dt.datetime.now().isoformat(timespec="seconds"),
        parametros=dict(entrada=str(entrada), salida=str(salida), extension=args.extension,
                        formato=args.formato, sigma=args.sigma, ksize=ksize,
                        borde="BORDER_REFLECT_101", ganancia_dif=args.ganancia_dif,
                        semilla=args.semilla, n_muestras=len(muestras)),
        versiones=dict(python=platform.python_version(), numpy=np.__version__,
                       opencv=cv2.__version__, pydicom=pydicom.__version__, pandas=pd.__version__),
        resumen=resumen, ids_muestra=[x["id"] for x in muestras],
    )
    (dir_reg / "registro_suavizado.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if len(df_ok):
        escribir_md(dir_reg / "registro_suavizado.md", meta, muestras)

    print("\nResumen:", json.dumps(resumen, indent=2, ensure_ascii=False))
    print(f"Registro en: {dir_reg}")
    for _, r in df[err].head(10).iterrows():
        print("ERROR", r["id"], r["estado"])

    if args.mlflow:
        import mlflow
        mlflow.set_experiment("preprocesamiento_suavizado")
        with mlflow.start_run():
            mlflow.log_params(meta["parametros"])
            mlflow.log_metrics({k: v for k, v in resumen.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(dir_reg / "registro_suavizado.csv"))
            mlflow.log_artifact(str(dir_reg / "registro_suavizado.json"))


if __name__ == "__main__":
    main()
