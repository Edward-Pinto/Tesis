#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
preparar_paso7_64px.py — Genera distribuciones de paso 7 a 64x64 usando los
mejores hiperparámetros del grid search v4 (partida v4), sin modificar ningún
archivo existente.

Salida: data/processed/Final_preprocessed_64px/
  step_2/<vista>/                 recorte cuadrado + reescalado a 64
  step_3/inpainting/<vista>/      inpainting de marcadores
  step_4/<vista>/dcm/             reescalado a 64x64 (DICOM)
  step_5/<vista>/datos/           normalización por percentiles (npy)
  step_6/<vista>/datos/           suavizado gaussiano (npy)
  step_7/<variante>/<vista>/datos/ masa + normalización a suma 1 (npy)
  step_7/<variante>/<vista>/registro/ registro_masa.json/csv

Procesa SOLO las imágenes que aparecen en el manifiesto v4 (neumonía, train,
no reservado), para no re-procesar el dataset entero.

Uso
---
    python scripts/preparar_paso7_64px.py
    python scripts/preparar_paso7_64px.py --vistas AP PA --limite 0
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_PRE = ROOT / "src" / "preprocessing"
RUN_ALL = SRC_PRE / "run_all.py"

FINAL_64 = ROOT / "data" / "processed" / "Final_preprocessed_64px"
MANIFIESTO_V4 = ROOT / "data" / "processed" / "manifiesto_pares_v4.csv"

# Mejores hiperparámetros del grid search v4 (partida v4) para pasos 2-7.
# Fuente: results/gridsearch/v4_partida/{AP,PA}.json  y  v4_AP/v4_PA mejores_parametros.json
# Las etapas 8a/8b se aplican en el script de lotes, no aquí.
PARAMS_V4 = {
    "AP": {
        # Paso 2
        "thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1,
        "max_black_after": 0.15, "min_kept": 0.35,
        # Paso 3
        "umbral_sat": 0.99, "area_max_frac": 0.005, "area_min_px": 3,
        "dilatacion": 5, "radio_inpaint": 5, "metodo_inpaint": "telea",
        "usar_tophat": False, "tophat_kernel": 15, "tophat_umbral": 0.25,
        "max_frac_mascara": 0.02,
        # Paso 4
        "tamano": 64,
        # Paso 5
        "p_bajo": 0.5, "p_alto": 99.5, "ignorar_fondo": False,
        # Paso 6
        "sigma": 2.5,
        # Paso 7
        "variante": "gamma", "gamma": 0.7, "eps": 1e-4, "mascara": "elipse",
        "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08,
    },
    "PA": {
        # Paso 2
        "thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1,
        "max_black_after": 0.15, "min_kept": 0.35,
        # Paso 3
        "umbral_sat": 0.995, "area_max_frac": 0.005, "area_min_px": 3,
        "dilatacion": 5, "radio_inpaint": 5, "metodo_inpaint": "telea",
        "usar_tophat": True, "tophat_kernel": 15, "tophat_umbral": 0.25,
        "max_frac_mascara": 0.02,
        # Paso 4
        "tamano": 64,
        # Paso 5
        "p_bajo": 0.5, "p_alto": 99.8, "ignorar_fondo": True,
        # Paso 6
        "sigma": 2.5,
        # Paso 7
        "variante": "invertida", "gamma": 0.7, "eps": 1e-3, "mascara": "elipse",
        "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08,
    },
}

VARIANTE_POR_VISTA = {"AP": "gamma", "PA": "invertida"}
VISTAS = ("AP", "PA")


def leer_imagenes_manifiesto_v4() -> dict[str, set[str]]:
    """Devuelve el conjunto de patientId necesarias por vista, desde el manifiesto v4."""
    df = pd.read_csv(MANIFIESTO_V4, dtype={"img_a": str, "img_b": str})
    resultado: dict[str, set[str]] = {v: set() for v in VISTAS}
    for _, fila in df.iterrows():
        vista = fila["vista"]
        resultado[vista].add(str(fila["img_a"]))
        resultado[vista].add(str(fila["img_b"]))
    return resultado


def crear_step1_reducido(vista: str, ids_necesarios: set[str], log) -> Path:
    """
    Crea una carpeta step_1/Neumonia/<vista> con solo los DICOM de las imágenes
    del manifiesto v4, para que run_all.py procese solo lo necesario.

    Devuelve la ruta de la carpeta step_1 reducida.
    """
    paso1_completo = ROOT / "data" / "processed" / "Final_preprocessed" / "step_1" / "Neumonia" / vista
    paso1_reducido = FINAL_64 / "step_1" / "Neumonia" / vista
    paso1_reducido.mkdir(parents=True, exist_ok=True)

    copiados = 0
    faltantes = 0
    for pid in sorted(ids_necesarios):
        src = paso1_completo / f"{pid}.dcm"
        dst = paso1_reducido / f"{pid}.dcm"
        if src.exists():
            if not dst.exists():
                shutil.copy2(src, dst)
            copiados += 1
        else:
            faltantes += 1
    log(f"  {vista}: {copiados} DICOM copiados, {faltantes} no encontrados en step_1 completo")
    return paso1_reducido


def ejecutar_run_all(vista: str, params: dict, paso1_reducido: Path, log) -> None:
    """Ejecuta run_all.py para una vista, pasos 2-7, a 64px."""
    salida_vista = FINAL_64
    cmd = [
        sys.executable, str(RUN_ALL),
        "--desde", "2", "--hasta", "7",
        "--vistas", vista,
        "--variantes", VARIANTE_POR_VISTA[vista],
        "--dir-entrada", str(FINAL_64),
        "--dir-salida", str(salida_vista),
        "--step1-subdir", "Neumonia",
        "--tamano", str(params["tamano"]),
        # Paso 2
        "--thr", str(params["thr"]), "--min-frac", str(params["min_frac"]),
        "--margin", str(params["margin"]), "--max-trim", str(params["max_trim"]),
        "--max-black-after", str(params["max_black_after"]), "--min-kept", str(params["min_kept"]),
        # Paso 3
        "--umbral-sat", str(params["umbral_sat"]), "--area-max-frac", str(params["area_max_frac"]),
        "--area-min-px", str(params["area_min_px"]), "--dilatacion", str(params["dilatacion"]),
        "--radio-inpaint", str(params["radio_inpaint"]), "--metodo-inpaint", params["metodo_inpaint"],
        "--tophat-kernel", str(params["tophat_kernel"]), "--tophat-umbral", str(params["tophat_umbral"]),
        "--max-frac-mascara", str(params["max_frac_mascara"]),
        # Paso 5
        "--p-bajo", str(params["p_bajo"]), "--p-alto", str(params["p_alto"]),
        # Paso 6
        "--sigma", str(params["sigma"]),
        # Paso 7
        "--gamma", str(params["gamma"]), "--eps", str(params["eps"]),
        "--cy", str(params["cy"]), "--cx", str(params["cx"]),
        "--ry", str(params["ry"]), "--rx", str(params["rx"]),
        "--suavidad", str(params["suavidad"]),
        "--n-muestras", "30", "--semilla", "42",
        "--sin-limpiar",
    ]
    if params["usar_tophat"]:
        cmd.append("--usar-tophat")
    if params["ignorar_fondo"]:
        cmd.append("--ignorar-fondo")
    if params["mascara"] != "auto":
        cmd += ["--mascara", params["mascara"]]

    log("")
    log("=" * 70)
    log(f"EJECUTANDO run_all.py para {vista} (pasos 2-7, 64px, variante {VARIANTE_POR_VISTA[vista]})")
    log("=" * 70)
    log("  " + " ".join(cmd))

    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    t0 = time.time()
    try:
        subprocess.run(cmd, cwd=str(ROOT), check=True, env=env)
        segundos = time.time() - t0
        log(f"  OK {vista} en {segundos / 60:.1f} min ({segundos:.1f} s)")
    except subprocess.CalledProcessError as e:
        log(f"  ERROR {vista}: código {e.returncode}")
        raise


def main() -> None:
    print("Leyendo manifiesto v4 para identificar imágenes necesarias...")
    ids_por_vista = leer_imagenes_manifiesto_v4()
    for v in VISTAS:
        print(f"  {v}: {len(ids_por_vista[v])} imágenes únicas necesarias")

    # Crear step_1 reducido con solo las imágenes del manifiesto v4
    print("\nCreando step_1 reducido (solo imágenes del manifiesto v4)...")
    paso1_por_vista: dict[str, Path] = {}
    for vista in VISTAS:
        paso1_por_vista[vista] = crear_step1_reducido(vista, ids_por_vista[vista], print)

    # Ejecutar run_all.py para cada vista
    print("\nEjecutando preprocesamiento pasos 2-7 a 64px...")
    for vista in VISTAS:
        ejecutar_run_all(vista, PARAMS_V4[vista], paso1_por_vista[vista], print)

    # Verificar salidas de paso 7
    print("\n=== Verificación de salidas paso 7 ===")
    for vista in VISTAS:
        variante = VARIANTE_POR_VISTA[vista]
        datos_dir = FINAL_64 / "step_7" / variante / vista / "datos"
        registro_dir = FINAL_64 / "step_7" / variante / vista / "registro"
        if datos_dir.is_dir():
            n_npy = len([f for f in os.listdir(datos_dir) if f.endswith(".npy")])
            print(f"  step_7/{variante}/{vista}/datos: {n_npy} .npy")
        else:
            print(f"  {datos_dir}: NO EXISTE")
        if registro_dir.is_dir():
            print(f"  step_7/{variante}/{vista}/registro: OK")
        else:
            print(f"  {registro_dir}: NO EXISTE")

    print("\nListo. Distribuciones de paso 7 a 64px en:", FINAL_64)


if __name__ == "__main__":
    main()
