# -*- coding: utf-8 -*-
"""
benchmark.py
------------
Protocolo de validacion de hardware para el calculo del baricentro de
Wasserstein en imagenes de radiografia de torax (dataset RSNA, formato DICOM).

QUE HACE:
Toma varias imagenes .dcm, las redimensiona a distintas resoluciones
(128, 196, 224), calcula el baricentro de Wasserstein con la libreria POT,
y mide cuanto tiempo y memoria toma cada calculo. Guarda todo en results.csv.

COMO USARLO (paso a paso):
1. Deja este archivo en una carpeta cualquiera, por ejemplo:
   validacion_hardware/benchmark.py
2. Dentro de esa misma carpeta, crea otra carpeta llamada "imagenes"
   y pon ahi entre 5 y 10 archivos .dcm de muestra del RSNA.
3. Abre una terminal en esa carpeta e instala lo necesario (una sola vez):
       pip install pydicom pot numpy psutil pillow
       pip install torch
   (el ultimo paso instala PyTorch; si tienes GPU NVIDIA, el script la
   detecta solo y la usa para comparar contra CPU)
4. Corre el script:
       python benchmark.py
5. Cuando termine, va a aparecer un archivo "results.csv" en la misma
   carpeta. Ese archivo es el que hay que compartir para el analisis.

NOTA: Este script empieza con pocas repeticiones (REPETICIONES = 5) para
que la primera corrida sea rapida y confirmen que todo funciona. Una vez
verificado, subir REPETICIONES a 20-30 para el protocolo final.
"""

import os
import time
import csv
import glob
import itertools

import numpy as np
import psutil
import pydicom
from PIL import Image
import ot

try:
    import torch
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False

# ---------------------------------------------------------------------------
# CONFIGURACION DEL PROTOCOLO - ajustar aqui si se necesita
# ---------------------------------------------------------------------------
# Rutas ancladas a la raiz del proyecto (funcionan desde cualquier CWD).
# src/validation/benchmark.py -> parents[2] = Tesis/
from pathlib import Path as _Path
_RAIZ = _Path(__file__).resolve().parents[2]
CARPETA_IMAGENES = str(_RAIZ / "data" / "raw" / "rsna" / "muestra_validacion")
RUTA_SALIDA_CSV = str(_RAIZ / "results" / "metrics" / "hardware" / "benchmark_results.csv")

RESOLUCIONES = [224]
REGULARIZACIONES = [0.0001]
TAMANOS_GRUPO = [2]
REPETICIONES = 1
#RESOLUCIONES = [128, 196, 224]
#REGULARIZACIONES = [0.01, 0.001]      # alto vs bajo (afecta velocidad/calidad)
#TAMANOS_GRUPO = [2, 4]                # cuantas imagenes se promedian por corrida
#REPETICIONES = 10                   # subir a 20-30 para el protocolo final
#BACKENDS = ["cpu"] + (["gpu"] if CUDA_AVAILABLE else [])
BACKENDS =(["gpu"] if CUDA_AVAILABLE else [])

def cargar_imagen_dcm(ruta, resolucion):
    """Lee un archivo DICOM, lo redimensiona y lo normaliza a distribucion
    de probabilidad (los valores deben sumar 1, requisito de POT)."""
    ds = pydicom.dcmread(ruta)
    arr = ds.pixel_array.astype(np.float32)
    img = Image.fromarray(arr)
    img = img.resize((resolucion, resolucion), Image.BILINEAR)
    arr = np.array(img, dtype=np.float64)
    arr = np.clip(arr, 0, None)  # por seguridad, sin valores negativos
    total = arr.sum()
    if total == 0:
        raise ValueError(f"La imagen {ruta} quedo en cero tras normalizar.")
    return arr / total


def preparar_lote(rutas, resolucion, n_imagenes):
    """Arma el array (n_imagenes, resolucion, resolucion) que espera POT."""
    seleccion = rutas[:n_imagenes]
    imgs = [cargar_imagen_dcm(r, resolucion) for r in seleccion]
    return np.stack(imgs, axis=0)


def medir_barycenter(lote, reg, backend):
    """Calcula el baricentro y devuelve (tiempo_segundos, memoria_mb, iteraciones)."""
    proceso = psutil.Process(os.getpid())
    mem_antes = proceso.memory_info().rss / (1024 ** 2)  # MB

    if backend == "gpu":
        datos = torch.tensor(lote, dtype=torch.float64, device="cuda")
    else:
        datos = lote

    inicio = time.perf_counter()
    bar, log = ot.bregman.convolutional_barycenter2d(
        datos, reg, numItermax=100000, stopThr=1e-4, log=True, warn=False
    )
    fin = time.perf_counter()

    if backend == "gpu":
        torch.cuda.synchronize()
        mem_pico = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
        torch.cuda.reset_peak_memory_stats()
    else:
        mem_despues = proceso.memory_info().rss / (1024 ** 2)
        mem_pico = mem_despues - mem_antes

    tiempo = fin - inicio
    iteraciones = log.get("niter", None)
    return tiempo, mem_pico, iteraciones


def main():
    rutas = sorted(glob.glob(os.path.join(CARPETA_IMAGENES, "*.dcm")))
    if not rutas:
        print(f"No se encontraron archivos .dcm en la carpeta '{CARPETA_IMAGENES}'.")
        print("Revisa que la carpeta 'imagenes' exista junto a este script y tenga archivos .dcm.")
        return

    print(f"Se encontraron {len(rutas)} imagenes .dcm.")
    print(f"Backends disponibles para esta prueba: {BACKENDS}")
    if not CUDA_AVAILABLE:
        print("(No se detecto GPU o PyTorch con CUDA; solo se probara CPU)")

    resultados = []
    combinaciones = itertools.product(RESOLUCIONES, TAMANOS_GRUPO, REGULARIZACIONES, BACKENDS)

    for resolucion, n_imagenes, reg, backend in combinaciones:
        if n_imagenes > len(rutas):
            print(f"Saltando combinacion: se necesitan {n_imagenes} imagenes pero solo hay {len(rutas)}.")
            continue

        print(f"\n--- resolucion={resolucion} grupo={n_imagenes} reg={reg} backend={backend} ---")
        try:
            lote = preparar_lote(rutas, resolucion, n_imagenes)
        except Exception as e:
            print(f"Error preparando el lote de imagenes: {e}")
            continue

        for rep in range(REPETICIONES):
            try:
                tiempo, memoria, iteraciones = medir_barycenter(lote, reg, backend)
                print(f"  repeticion {rep + 1}/{REPETICIONES}: {tiempo:.3f}s, {memoria:.1f}MB, {iteraciones} iteraciones")
                resultados.append({
                    "resolucion": resolucion,
                    "n_imagenes": n_imagenes,
                    "reg": reg,
                    "backend": backend,
                    "repeticion": rep + 1,
                    "tiempo_s": round(tiempo, 4),
                    "memoria_mb": round(memoria, 2),
                    "iteraciones": iteraciones,
                })
            except Exception as e:
                print(f"  Error en la repeticion {rep + 1}: {e}")

    if resultados:
        os.makedirs(os.path.dirname(RUTA_SALIDA_CSV), exist_ok=True)
        with open(RUTA_SALIDA_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=resultados[0].keys())
            writer.writeheader()
            writer.writerows(resultados)
        print(f"\nListo. Se guardaron {len(resultados)} filas en {RUTA_SALIDA_CSV}")
    else:
        print("\nNo se genero ningun resultado. Revisa los mensajes de error de arriba.")


if __name__ == "__main__":
    main()
