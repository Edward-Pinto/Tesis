# -*- coding: utf-8 -*-
"""io_utils.py — Entrada/salida del pipeline.

Lista y carga las distribuciones del PASO 7 (npy, suma 1), lee su registro
(variante de masa, suma_pre), arma grupos
DENTRO DE CADA CLASE con pesos, protege la carpeta de salida y mide nitidez.
No contiene el algoritmo; eso vive en barycenter_pipeline.py y postproceso.py.
"""

import json
import random
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

TOL_SUMA = 1e-3


# ----------------------------------------------------------------------------
# Entrada: distribuciones del paso 7
# ----------------------------------------------------------------------------
def listar_distribuciones(carpeta_datos, extension=".npy"):
    """Dict id -> Path de las distribuciones (recursivo). El id es el nombre sin extensión."""
    carpeta = Path(carpeta_datos)
    if not carpeta.is_dir():
        raise FileNotFoundError(f"No existe la carpeta '{carpeta}'. Ejecuta antes el paso 7.")
    rutas = {}
    for r in sorted(carpeta.rglob(f"*{extension}")):
        if r.stem in rutas:
            print(f"Aviso: id repetido '{r.stem}' ({r}); se conserva el primero.")
            continue
        rutas[r.stem] = r
    if not rutas:
        raise ValueError(f"No hay archivos '{extension}' en '{carpeta}'.")
    return rutas


def leer_registro_masa(carpeta_datos):
    """Lee `<datos>/../registro/registro_masa.{json,csv}` del paso 7.

    Devuelve (params | None, dict id -> suma_pre). `params` incluye variante, gamma, eps,
    mascara, cy, cx, ry, rx, suavidad.
    """
    reg = Path(carpeta_datos).parent / "registro"
    params, suma_pre = None, {}
    if (reg / "registro_masa.json").exists():
        params = json.loads((reg / "registro_masa.json").read_text(encoding="utf-8"))["parametros"]
    if (reg / "registro_masa.csv").exists():
        df = pd.read_csv(reg / "registro_masa.csv", usecols=["id", "suma_pre"]).dropna()
        suma_pre = dict(zip(df["id"].astype(str), df["suma_pre"].astype(float)))
    return params, suma_pre


def cargar_distribucion(ruta):
    """Carga una distribución del paso 7 (2D cuadrada, positiva, suma 1) en float64."""
    p = np.load(ruta).astype(np.float64)
    if p.ndim != 2 or p.shape[0] != p.shape[1]:
        raise ValueError(f"{ruta}: se esperaba una imagen 2D cuadrada, llegó {p.shape}")
    if not np.isfinite(p).all() or p.min() <= 0:
        raise ValueError(f"{ruta}: la distribución debe ser finita y estrictamente positiva (revisa --eps del paso 7)")
    s = p.sum()
    if abs(s - 1.0) > TOL_SUMA:
        raise ValueError(f"{ruta}: suma = {s:.6f}, no es una distribución (¿se ejecutó el paso 7?)")
    return p / s   # elimina el error de redondeo de float32


def preparar_lote(rutas_grupo):
    """Arma el array (n_imagenes, H, W) que espera POT."""
    return np.stack([cargar_distribucion(r) for r in rutas_grupo], axis=0)


def slug(texto):
    return re.sub(r"[^A-Za-z0-9]+", "_", texto).strip("_")


# ----------------------------------------------------------------------------
# Grupos dentro de clase y pesos
# ----------------------------------------------------------------------------
def generar_pesos(n, modo, peso_min, rng):
    """Pesos que suman 1. 'uniformes' o 'aleatorios' (Dirichlet(1) con piso peso_min)."""
    if modo == "uniformes" or n * peso_min >= 1.0:
        return [1.0 / n] * n
    g = [rng.gammavariate(1.0, 1.0) for _ in range(n)]
    s = sum(g)
    return [peso_min + (1.0 - n * peso_min) * x / s for x in g]


def crear_grupos_por_clase(ids_por_clase, tamano_grupo, num_grupos, semilla, modo_pesos, peso_min):
    """Grupos de `tamano_grupo` imágenes de la MISMA clase; cada grupo da UNA imagen nueva.

    Se recorre una cola barajada de la clase: una imagen solo se repite cuando se agotó
    toda la clase (máxima diversidad). Deterministas por (semilla, clase, tamaño de grupo),
    así que son los mismos para todas las combinaciones reg/backend/método.
    Devuelve lista de dicts {clase, idx, ids, pesos}.

    `idx` es ÚNICO entre todas las clases: el grid search guarda los baricentros como
    `g<idx>.npy` y, si cada clase empezara en 0, la última clase sobrescribiría los
    archivos de las anteriores (esto pasó en la v3 antes de esta corrección).
    """
    grupos = []
    idx_global = 0
    for clase in sorted(ids_por_clase):
        pool = ids_por_clase[clase]
        if len(pool) < tamano_grupo:
            print(f"Aviso: la clase '{clase}' tiene {len(pool)} imágenes (< grupo de {tamano_grupo}); se omite.")
            continue
        rng = random.Random(f"{semilla}|{clase}|{tamano_grupo}")
        cola = []
        for _ in range(num_grupos):
            if len(cola) < tamano_grupo:
                cola = pool[:]
                rng.shuffle(cola)
            ids = [cola.pop() for _ in range(tamano_grupo)]
            grupos.append(dict(clase=clase, idx=idx_global, ids=ids,
                               pesos=generar_pesos(tamano_grupo, modo_pesos, peso_min, rng)))
            idx_global += 1
    return grupos


# ----------------------------------------------------------------------------
# Salida
# ----------------------------------------------------------------------------
def preparar_carpetas_salida(output_dir, subcarpetas, sobrescribir):
    """Crea la carpeta de resultados. NO borra nada salvo que se pida --sobrescribir."""
    out = Path(output_dir)
    existentes = [out / s for s in subcarpetas if (out / s).exists() and any((out / s).rglob("*"))]
    if existentes and not sobrescribir:
        raise SystemExit(
            "ERROR: la carpeta de salida ya contiene resultados:\n  "
            + "\n  ".join(str(e) for e in existentes)
            + "\nUsa otro --output-dir o agrega --sobrescribir para borrarlos y regenerar."
        )
    for s in subcarpetas:
        if (out / s).exists():
            shutil.rmtree(out / s)
        (out / s).mkdir(parents=True, exist_ok=True)
    return out


# ----------------------------------------------------------------------------
# Nitidez
# ----------------------------------------------------------------------------
def _laplaciano_var(img):
    p = np.pad(img, 1, mode="reflect")
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * img
    return float(lap.var())


def varianza_laplaciano(bary):
    """Nitidez del baricentro crudo, escalado por su máximo a 0-255 (comparable con corridas previas)."""
    maximo = bary.max()
    if maximo <= 0:
        raise ValueError("El baricentro quedó en cero.")
    img = (bary / maximo * 255.0).clip(0, 255).astype(np.uint8).astype(np.float64)
    return _laplaciano_var(img)


def varianza_laplaciano_u8(u8):
    """Nitidez de la imagen final (uint8). No comparable con la del baricentro crudo (CLAHE la eleva)."""
    return _laplaciano_var(u8.astype(np.float64))