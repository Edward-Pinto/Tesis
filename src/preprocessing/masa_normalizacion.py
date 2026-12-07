"""
masa_normalizacion.py
=====================

Paso 7 del preprocesamiento previo al baricentro de Wasserstein:

    7. Variante de masa (directa, invertida o gamma, con o sin máscara central)
       y normalización a suma 1 con piso epsilon.

¿Qué hace y por qué?
--------------------
El baricentro de Wasserstein opera sobre MEDIDAS DE PROBABILIDAD, no sobre
imágenes. Este paso convierte cada imagen suavizada (float32 en [0,1], salida
del paso 6) en una distribución discreta sobre la rejilla de píxeles:

    1. Variante de masa  m(x):  qué se interpreta como "masa" a transportar
         directa    m = x            (lo brillante = hueso/mediastino pesa más)
         invertida  m = 1 - x        (lo oscuro = parénquima pulmonar pesa más)
         gamma      m = x ** gamma   (realza o atenúa el contraste de la masa;
                                      gamma < 1 aplana, gamma > 1 concentra)
    2. Máscara central (opcional): ventana elíptica suave que concentra la masa
       en la región torácica y reduce la masa en los bordes (hombros, esquinas,
       bordes del campo), que de otro modo se transportarían como si fueran
       anatomía.  m <- m * w(x,y)
    3. Piso epsilon:  m <- m + eps. Garantiza que TODOS los píxeles tengan masa
       estrictamente positiva. Con Sinkhorn esto evita ceros en el núcleo
       K = exp(-C/reg) (divisiones por cero / underflow en dominio logarítmico)
       y mejora la convergencia.
    4. Normalización:  p = m / sum(m)  ->  sum(p) = 1, p > 0.

Para el paso 8 (baricentro -> posprocesamiento) se guarda en el registro, por
imagen, la información necesaria para volver a escala de intensidad:
    suma_pre  suma de la masa ANTES de normalizar (escala original)
    max_pre   máximo de la masa antes de normalizar
Además, el JSON guarda la variante: si fue `invertida`, el posprocesamiento
debe deshacer la inversión (1 - x) tras reescalar el baricentro.

Detalles técnicos
-----------------
* Máscara elíptica: w = 1 / (1 + exp((r - 1) / suavidad)), con
  r = sqrt(((y-cy)/ry)^2 + ((x-cx)/rx)^2). Es un borde suave (logístico), no
  binario, para no crear discontinuidades artificiales en la masa.
* El piso se aplica DESPUÉS de la máscara: fuera de la ventana la masa es ~eps,
  pero nunca cero.
* Cálculo en float64; guardado en float32 (npy). Con 224x224 los valores son
  ~2e-5 y el error de suma en float32 es ~1e-7; se registra `err_suma`.
  Use --dtype float64 si desea suma exacta (doble de espacio en disco).
* La salida es SIEMPRE npy: una distribución con suma 1 no es representable de
  forma útil en PNG/DICOM de 16 bits.

Formatos
--------
Entrada (--extension): npy (por defecto, salida del paso 6), dcm o png de 16
bits (se interpretan como valor/65535, igual que en el paso 6).
Salida: npy float32 (o float64 con --dtype).

Uso (Anaconda Prompt, entorno `tesis`)
--------------------------------------
    # variante directa sin máscara
python src/preprocessing/masa_normalizacion.py \
        --entrada data/processed/Final_preprocessed/step_6/AP/datos \
        --salida  data/processed/Final_preprocessed/step_7/invertida/AP \
        --variante directa

    python src/preprocessing/masa_normalizacion.py \
        --entrada data/processed/Final_preprocessed/step_6/AP/datos \
        --salida  data/processed/Final_preprocessed/step_7/invertida/AP \
        --variante invertida --mascara elipse

    # invertida con máscara central
    python src/preprocessing/masa_normalizacion.py ^
        --entrada ... --salida ... --variante invertida --mascara elipse

    # gamma 0.7, piso 1e-5, prueba con 50 imágenes
    python src/preprocessing/masa_normalizacion.py ^
        --entrada ... --salida ... --variante gamma --gamma 0.7 --eps 1e-5 --limite 50

Estructura de salida
--------------------
    <salida>/
    ├── datos/<id>.npy                          distribuciones (suma 1, todo > 0)
    └── registro/
        ├── registro_masa.csv                   una fila por imagen
        ├── registro_masa.json                  parámetros, versiones y resumen
        ├── registro_masa.md                    informe legible
        ├── montaje_muestra.png                 30 distribuciones (masa / max)
        ├── mascara.png                         máscara central usada (si aplica)
        └── muestras_png/<id>.png               30 trípticos: entrada | masa/max | máscara

Métricas del registro
---------------------
    suma_pre         suma de la masa antes de normalizar
    max_pre          máximo de la masa antes de normalizar
    suma_out         suma tras normalizar (debe ser 1)
    err_suma         |suma_out - 1|
    min_out/max_out  extremos de la distribución (min_out > 0)
    ratio_max_min    max_out / min_out (rango dinámico de la masa)
    frac_masa_piso   fracción de la masa total aportada por el piso eps
    frac_masa_centro fracción de la masa dentro del elipse r<=1
    entropia         entropía de Shannon (nats) de la distribución
    soporte_efectivo exp(entropía) / N: fracción "efectiva" de píxeles con masa
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

TOL_RANGO = 1e-3   # tolerancia para considerar la entrada dentro de [0,1]


# ----------------------------------------------------------------------------
# Lectura (siempre devuelve float32; dcm/png se interpretan como valor/65535)
# ----------------------------------------------------------------------------
def leer_imagen(ruta: Path) -> np.ndarray:
    suf = ruta.suffix.lower()
    if suf == ".npy":
        return np.load(ruta).astype(np.float32)
    if suf == ".dcm":
        return pydicom.dcmread(str(ruta)).pixel_array.astype(np.float32) / 65535.0
    raw = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise IOError(f"No se pudo leer {ruta}")
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    return raw.astype(np.float32) / (255.0 if raw.dtype == np.uint8 else 65535.0)


# ----------------------------------------------------------------------------
# Máscara central
# ----------------------------------------------------------------------------
def radio_elipse(shape: tuple[int, int], cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    """Radio normalizado r (r<=1 dentro del elipse). Parámetros como fracción del tamaño."""
    h, w = shape
    y = (np.arange(h, dtype=np.float64) + 0.5) / h
    x = (np.arange(w, dtype=np.float64) + 0.5) / w
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)


def mascara_elipse(shape: tuple[int, int], cy: float, cx: float, ry: float, rx: float,
                   suavidad: float) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (w suave en [0,1], r). Borde logístico: w = 1/(1+exp((r-1)/suavidad))."""
    r = radio_elipse(shape, cy, cx, ry, rx)
    z = np.clip((r - 1.0) / suavidad, -60, 60)
    return 1.0 / (1.0 + np.exp(z)), r


# ----------------------------------------------------------------------------
# Paso 7
# ----------------------------------------------------------------------------
def variante_masa(img: np.ndarray, variante: str, gamma: float) -> np.ndarray:
    x = np.clip(img.astype(np.float64), 0.0, 1.0)
    if variante == "directa":
        return x
    if variante == "invertida":
        return 1.0 - x
    if variante == "gamma":
        return x ** gamma
    raise ValueError(f"variante desconocida: {variante}")


def construir_distribucion(img: np.ndarray, variante: str, gamma: float, eps: float,
                           w: np.ndarray | None) -> tuple[np.ndarray, dict]:
    """Imagen [0,1] -> distribución p (suma 1, p>0). Devuelve (p, info)."""
    m = variante_masa(img, variante, gamma)
    if w is not None:
        m = m * w
    m = m + eps                                   # piso: masa estrictamente positiva
    suma_pre = float(m.sum())
    if not np.isfinite(suma_pre) or suma_pre <= 0:
        raise ValueError("suma de masa no válida")
    p = m / suma_pre
    return p, dict(suma_pre=suma_pre, max_pre=float(m.max()))


def entropia(p: np.ndarray) -> float:
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())


# ----------------------------------------------------------------------------
# Procesamiento de un archivo
# ----------------------------------------------------------------------------
def procesar_archivo(ruta: Path, dir_datos: Path, a: argparse.Namespace, cache_mascara: dict) -> dict:
    t0 = time.perf_counter()
    img = leer_imagen(ruta)

    w = r = None
    if a.mascara == "elipse":
        if img.shape not in cache_mascara:
            cache_mascara[img.shape] = mascara_elipse(img.shape, a.cy, a.cx, a.ry, a.rx, a.suavidad)
        w, r = cache_mascara[img.shape]

    p, info = construir_distribucion(img, a.variante, a.gamma, a.eps, w)

    destino = dir_datos / f"{ruta.stem}.npy"
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.save(destino, p.astype(a.dtype))
    p_chk = np.load(destino).astype(np.float64)   # métricas sobre lo realmente guardado

    fuera = bool(img.min() < -TOL_RANGO or img.max() > 1 + TOL_RANGO)
    n = p_chk.size
    h = entropia(p_chk)
    frac_piso = float(a.eps * n / info["suma_pre"])
    frac_centro = float(p_chk[r <= 1.0].sum()) if r is not None else np.nan
    return dict(
        id=ruta.stem, archivo_entrada=str(ruta), archivo_salida=str(destino),
        alto=img.shape[0], ancho=img.shape[1],
        in_min=float(img.min()), in_max=float(img.max()), in_media=float(img.mean()),
        suma_pre=info["suma_pre"], max_pre=info["max_pre"],
        suma_out=float(p_chk.sum()), err_suma=abs(float(p_chk.sum()) - 1.0),
        min_out=float(p_chk.min()), max_out=float(p_chk.max()),
        ratio_max_min=float(p_chk.max() / p_chk.min()) if p_chk.min() > 0 else np.inf,
        frac_masa_piso=frac_piso, frac_masa_centro=frac_centro,
        entropia=h, soporte_efectivo=float(math.exp(h) / n),
        estado=("advertencia: entrada fuera de [0,1]" if fuera
                else "advertencia: min_out <= 0" if p_chk.min() <= 0 else "ok"),
        tiempo_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


# ----------------------------------------------------------------------------
# Muestras y figuras
# ----------------------------------------------------------------------------
def _u8(a: np.ndarray) -> np.ndarray:
    return np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)


def generar_muestras(df: pd.DataFrame, ids: list[str], dir_png: Path, ruta_montaje: Path,
                     cache_mascara: dict) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dir_png.mkdir(parents=True, exist_ok=True)
    filas = df.set_index("id")
    info, masas = [], []
    for i in ids:
        antes = leer_imagen(Path(filas.loc[i, "archivo_entrada"]))
        p = np.load(Path(filas.loc[i, "archivo_salida"])).astype(np.float64)
        masa_v = p / p.max()
        h = antes.shape[0]
        sepa = np.full((h, 4), 255, np.uint8)
        if antes.shape in cache_mascara:
            wv = cache_mascara[antes.shape][0]
        else:
            wv = np.ones_like(masa_v)
        cv2.imwrite(str(dir_png / f"{i}.png"),
                    np.hstack([_u8(antes), sepa, _u8(masa_v), sepa, _u8(wv)]))
        masas.append((i, masa_v))
        info.append(dict(id=i, entropia=float(filas.loc[i, "entropia"]),
                         soporte=float(filas.loc[i, "soporte_efectivo"]),
                         archivo_png=f"muestras_png/{i}.png"))

    ncols = 6
    nrows = int(np.ceil(len(masas) / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.8 * nrows), squeeze=False)
    for a_ in ax.ravel():
        a_.axis("off")
    for a_, (i, mv), m in zip(ax.ravel(), masas, info):
        a_.imshow(mv, cmap="gray", vmin=0, vmax=1)
        a_.set_title(f"{i[:8]}\nsoporte {m['soporte']:.2f}", fontsize=7)
    fig.suptitle(f"Muestra de {len(masas)} distribuciones (masa / máximo, leídas desde disco)", fontsize=10)
    plt.tight_layout()
    fig.savefig(ruta_montaje, dpi=110)
    plt.close(fig)
    return info


def figura_mascara(cache_mascara: dict, ruta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shape = next(iter(cache_mascara))
    w = cache_mascara[shape][0]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].imshow(w, cmap="gray", vmin=0, vmax=1)
    ax[0].set_title(f"Máscara central {shape[0]}x{shape[1]}")
    ax[1].plot(w[shape[0] // 2], label="fila central")
    ax[1].plot(w[:, shape[1] // 2], label="columna central")
    ax[1].set_title("Perfiles de la máscara"); ax[1].legend()
    plt.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Informe Markdown
# ----------------------------------------------------------------------------
def escribir_md(ruta: Path, meta: dict, muestras: list[dict]) -> None:
    r, p = meta["resumen"], meta["parametros"]
    L = [
        "# Registro del paso 7: variante de masa y normalización", "",
        f"- **Fecha de ejecución:** {meta['fecha']}",
        f"- **Variante:** `{p['variante']}`" + (f" (gamma = {p['gamma']})" if p["variante"] == "gamma" else "")
        + (" -> el posprocesamiento debe deshacer la inversión (1 - x)" if p["variante"] == "invertida" else ""),
        f"- **Piso epsilon:** {p['eps']}",
        f"- **Máscara central:** `{p['mascara']}`"
        + (f" (cy={p['cy']}, cx={p['cx']}, ry={p['ry']}, rx={p['rx']}, suavidad={p['suavidad']})"
           if p["mascara"] == "elipse" else ""),
        f"- **dtype de salida:** {p['dtype']}",
        f"- **Carpeta de entrada:** `{p['entrada']}`",
        f"- **Carpeta de salida:** `{p['salida']}`",
        f"- **Semilla (muestras):** {p['semilla']}", "",
        "## Resumen", "", "| Métrica | Valor |", "|---|---|",
        f"| Imágenes encontradas | {r['n_encontradas']} |",
        f"| Correctas | {r['n_ok']} |",
        f"| Con advertencia | {r['n_advertencia']} |",
        f"| Con error | {r['n_errores']} |",
        f"| Error máximo de suma (|suma-1|) | {r['err_suma_max']:.2e} |",
        f"| Mínimo global de la distribución | {r['min_out_global']:.3e} |",
        f"| Máximo global de la distribución | {r['max_out_global']:.3e} |",
        f"| Razón max/min media | {r['ratio_max_min_media']:.1f} |",
        f"| Fracción de masa aportada por el piso (media) | {r['frac_masa_piso_media']:.4f} |",
        f"| Fracción de masa en el elipse central (media) | {r['frac_masa_centro_media']:.4f} |",
        f"| Entropía media (nats) | {r['entropia_media']:.3f} |",
        f"| Soporte efectivo medio | {r['soporte_efectivo_medio']:.3f} |",
        f"| Tiempo medio por imagen (ms) | {r['tiempo_ms_medio']:.2f} |",
        f"| Tiempo total (s) | {r['tiempo_total_s']:.1f} |", "",
        "## Entorno", "", "| Componente | Versión |", "|---|---|",
    ]
    L += [f"| {k} | {v} |" for k, v in meta["versiones"].items()]
    L += ["", "## Muestra de salida", "", "![Montaje](montaje_muestra.png)", ""]
    if p["mascara"] == "elipse":
        L += ["## Máscara central", "", "![Máscara](mascara.png)", ""]
    L += ["Cada PNG de `muestras_png/` es un tríptico: entrada | masa/máximo | máscara.", "",
          "| ID | Entropía | Soporte efectivo | PNG |", "|---|---|---|---|"]
    L += [f"| {m['id']} | {m['entropia']:.3f} | {m['soporte']:.3f} | [{m['archivo_png']}]({m['archivo_png']}) |"
          for m in muestras]
    L += [""]
    ruta.write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Paso 7: variante de masa y normalización a suma 1 con piso epsilon.")
    ap.add_argument("--entrada", required=True, help="Carpeta con las imágenes del paso 6")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--extension", choices=["npy", "dcm", "png"], default="npy", help="Formato de la entrada")
    ap.add_argument("--variante", choices=["directa", "invertida", "gamma"], default="directa")
    ap.add_argument("--gamma", type=float, default=0.7, help="Exponente (solo variante gamma)")
    ap.add_argument("--eps", type=float, default=1e-4, help="Piso de masa por píxel (escala de intensidad [0,1])")
    ap.add_argument("--mascara", choices=["ninguna", "elipse"], default="ninguna")
    ap.add_argument("--cy", type=float, default=0.50, help="Centro vertical del elipse (fracción)")
    ap.add_argument("--cx", type=float, default=0.50, help="Centro horizontal del elipse (fracción)")
    ap.add_argument("--ry", type=float, default=0.46, help="Semieje vertical (fracción del alto)")
    ap.add_argument("--rx", type=float, default=0.42, help="Semieje horizontal (fracción del ancho)")
    ap.add_argument("--suavidad", type=float, default=0.08, help="Suavidad del borde de la máscara")
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    ap.add_argument("--n-muestras", type=int, default=30)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--limite", type=int, default=0, help="Procesar solo las primeras N (0 = todas)")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)

    if args.eps <= 0:
        raise SystemExit("--eps debe ser > 0 (el piso garantiza masa positiva)")
    if args.variante == "gamma" and args.gamma <= 0:
        raise SystemExit("--gamma debe ser > 0")
    if args.mascara == "elipse" and min(args.ry, args.rx, args.suavidad) <= 0:
        raise SystemExit("--ry, --rx y --suavidad deben ser > 0")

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
        it = tqdm(archivos, desc=f"Masa {args.variante}")
    except ImportError:
        it = archivos

    cache_mascara: dict = {}
    t0 = time.time()
    filas = []
    for f in it:
        try:
            filas.append(procesar_archivo(f, dir_datos, args, cache_mascara))
        except Exception as e:
            filas.append(dict(id=f.stem, archivo_entrada=str(f), estado=f"ERROR: {e!r}"))
    total_s = time.time() - t0

    df = pd.DataFrame(filas)
    df.to_csv(dir_reg / "registro_masa.csv", index=False)
    err = df["estado"].str.startswith("ERROR")
    df_ok = df[~err].reset_index(drop=True)

    muestras: list[dict] = []
    if len(df_ok):
        rng = np.random.default_rng(args.semilla)
        n_m = min(args.n_muestras, len(df_ok))
        ids_m = sorted(rng.choice(df_ok["id"].tolist(), n_m, replace=False).tolist())
        muestras = generar_muestras(df_ok, ids_m, dir_reg / "muestras_png",
                                    dir_reg / "montaje_muestra.png", cache_mascara)
        if cache_mascara:
            figura_mascara(cache_mascara, dir_reg / "mascara.png")

    def m(col, f=np.mean):
        return float(f(df_ok[col])) if len(df_ok) else 0.0

    resumen = dict(
        n_encontradas=len(archivos),
        n_ok=int((df["estado"] == "ok").sum()),
        n_advertencia=int((~err & (df["estado"] != "ok")).sum()),
        n_errores=int(err.sum()),
        err_suma_max=m("err_suma", np.max),
        min_out_global=m("min_out", np.min), max_out_global=m("max_out", np.max),
        ratio_max_min_media=m("ratio_max_min"),
        frac_masa_piso_media=m("frac_masa_piso"),
        frac_masa_centro_media=float(np.nanmean(df_ok["frac_masa_centro"])) if len(df_ok) and args.mascara == "elipse" else 0.0,
        entropia_media=m("entropia"), soporte_efectivo_medio=m("soporte_efectivo"),
        tiempo_ms_medio=m("tiempo_ms"), tiempo_total_s=total_s,
    )
    meta = dict(
        fecha=dt.datetime.now().isoformat(timespec="seconds"),
        parametros=dict(entrada=str(entrada), salida=str(salida), extension=args.extension,
                        variante=args.variante, gamma=args.gamma, eps=args.eps,
                        mascara=args.mascara, cy=args.cy, cx=args.cx, ry=args.ry, rx=args.rx,
                        suavidad=args.suavidad, dtype=args.dtype,
                        invertida=(args.variante == "invertida"),
                        semilla=args.semilla, n_muestras=len(muestras)),
        versiones=dict(python=platform.python_version(), numpy=np.__version__,
                       opencv=cv2.__version__, pydicom=pydicom.__version__, pandas=pd.__version__),
        resumen=resumen, ids_muestra=[x["id"] for x in muestras],
    )
    (dir_reg / "registro_masa.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if len(df_ok):
        escribir_md(dir_reg / "registro_masa.md", meta, muestras)

    print("\nResumen:", json.dumps(resumen, indent=2, ensure_ascii=False))
    print(f"Registro en: {dir_reg}")
    for _, r in df[err].head(10).iterrows():
        print("ERROR", r["id"], r["estado"])

    if args.mlflow:
        import mlflow
        mlflow.set_experiment("preprocesamiento_masa")
        with mlflow.start_run():
            mlflow.log_params(meta["parametros"])
            mlflow.log_metrics({k: v for k, v in resumen.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(dir_reg / "registro_masa.csv"))
            mlflow.log_artifact(str(dir_reg / "registro_masa.json"))


if __name__ == "__main__":
    main()
