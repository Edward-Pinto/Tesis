# -*- coding: utf-8 -*-
"""config.py — Parámetros centrales del pipeline debiased.

Baricentro de Wasserstein con solver Sinkhorn debiased
(ot.bregman.convolutional_barycenter2d_debiased).
Todo el protocolo ajustable vive aquí; main.py y fidelidad.py lo leen.
"""

from pathlib import Path

# Raíz del proyecto (Tesis/): src/pipelines/wasserstein_debiased_pipeline/config.py -> parents[3]
RAIZ_PROYECTO = Path(__file__).resolve().parents[3]

try:
    import torch
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False


# --- Rutas por defecto (absolutas, funcionan desde cualquier CWD) ---
CARPETA_DATOS_DEFAULT = str(RAIZ_PROYECTO / "data" / "raw" / "rsna" / "stage_2_train_images")
CARPETA_RESULTADOS_DEFAULT = str(RAIZ_PROYECTO / "results" / "pipelines" / "pipeline_debiased" / "ultima_corrida")
SUBCARPETA_IMAGENES = "imagenes_generadas"
NOMBRE_CSV = "results.csv"

EXTENSION_DICOM = ".dcm"
FORMATO_IMAGEN_SALIDA = "png"


# --- Protocolo (ajustar aquí) ---
RESOLUCIONES = [224]
REGULARIZACIONES = [0.001, 0.003]
TAMANOS_GRUPO = [2]
REPETICIONES = 1

# Variante del solver: "sinkhorn" (rápido) | "sinkhorn_log" (estable con reg bajo, más lento).
METODOS_SINKHORN = ["sinkhorn"]

BACKENDS = (["gpu"] if CUDA_AVAILABLE else [])

SEMILLA_DEFAULT = 42

NUM_ITER_MAX = 200000
STOP_THR = 1e-4

# Umbral de estabilización numérica (None = default de POT).
STAB_THR = None
