# -*- coding: utf-8 -*-
"""
config.py
---------
Configuracion central del pipeline de generacion de imagenes por
baricentro de Wasserstein (dataset RSNA, formato DICOM).

Todos los parametros ajustables del protocolo viven aqui. Los demas
modulos (io_utils, barycenter_pipeline, main) solo los importan, asi
que si hay que cambiar resoluciones, regularizaciones, rutas, etc.,
este es el unico archivo que hay que tocar.
"""

import os
from pathlib import Path

# Raiz del proyecto (Tesis/), calculada desde este archivo:
# src/pipelines/wasserstein/config.py -> parents[3] = Tesis/
RAIZ_PROYECTO = Path(__file__).resolve().parents[3]

try:
    import torch
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False


# ---------------------------------------------------------------------------
# RUTAS POR DEFECTO (absolutas, ancladas a la raiz: funcionan desde cualquier CWD)
# ---------------------------------------------------------------------------
# Carpeta de entrada: aqui se espera el dataset RSNA ya descargado.
CARPETA_DATOS_DEFAULT = str(RAIZ_PROYECTO / "data" / "raw" / "rsna" / "stage_2_train_images")

# Carpeta raiz de resultados. Dentro de ella:
#   - SUBCARPETA_IMAGENES se BORRA Y RECREA en cada corrida (imagenes nuevas).
#   - NOMBRE_CSV se sobrescribe en cada corrida (metricas de costo/tiempo).
CARPETA_RESULTADOS_DEFAULT = str(RAIZ_PROYECTO / "results" / "pipelines" / "pipeline_normal" / "ultima_corrida")
SUBCARPETA_IMAGENES = "imagenes_generadas"
NOMBRE_CSV = "results.csv"

EXTENSION_DICOM = ".dcm"
FORMATO_IMAGEN_SALIDA = "png"


# ---------------------------------------------------------------------------
# PARAMETROS DEL PROTOCOLO - ajustar aqui si se necesita
# ---------------------------------------------------------------------------
# Resoluciones a las que se redimensiona cada radiografia antes de calcular
# el baricentro.
RESOLUCIONES = [224]

# Coeficientes de regularizacion entropica para Sinkhorn/POT (mas bajo =
# mas fiel pero mas lento; mas alto = mas rapido pero mas "borroso").
REGULARIZACIONES = [0.0001, 0.00005]

# Cuantas imagenes se promedian (baricentro) para producir UNA imagen nueva.
TAMANOS_GRUPO = [2]

# Cuantas veces se repite el mismo calculo para tener una medicion de
# tiempo/memoria mas estable. La imagen generada es la misma en todas las
# repeticiones (el calculo es determinista); solo se guarda una vez.
REPETICIONES = 5

# Backends a probar. Por defecto siempre se prueba CPU, y se agrega GPU
# automaticamente si hay una disponible con PyTorch + CUDA.
BACKENDS = (["gpu"] if CUDA_AVAILABLE else [])

# Semilla por defecto para que la seleccion de imagenes sea reproducible
# cuando se usa seleccion aleatoria (ver io_utils.seleccionar_imagenes).
SEMILLA_DEFAULT = 42

# Numero maximo de iteraciones y umbral de paro para el solver de POT.
NUM_ITER_MAX = 10000
STOP_THR = 1e-4
