# -*- coding: utf-8 -*-
"""config.py — Parámetros centrales del pipeline de baricentros.

Baricentro de Wasserstein sobre las distribuciones del PASO 7 del
preprocesamiento. Dos variantes del solver: `debiased`
(ot.bregman.convolutional_barycenter2d_debiased, el usado históricamente) y
`estandar` (ot.bregman.convolutional_barycenter2d). Todo el protocolo
ajustable vive aquí; main.py lo lee y la mayoría de valores se puede
sobrescribir por línea de comandos.

Flujo completo:
    pasos 1-6  ->  paso 7 (masa_normalizacion.py)  ->  ESTE PIPELINE (paso 8)
    paso 8 = baricentro -> posprocesamiento (deshacer variante de masa) -> CLAHE común
"""

from pathlib import Path

# Raíz del proyecto (Tesis/): src/preprocessing/baricentro_pipeline/config.py -> parents[3]
RAIZ_PROYECTO = Path(__file__).resolve().parents[3]

try:
    import torch
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False


# --- Configuración ganadora por vista (grid search v4, 224x224) ---
# Etapas 2-7 congeladas en la partida v4 (= ganadoras v3: AP cfg 6, PA cfg 0;
# results/gridsearch/v4_partida/). La repetición v4 de 8a/8b
# (results/gridsearch/INFORME_V4_DENS_REL.md) cambió:
#   AP: reg 0.003 -> 0.002, CLAHE 1.0/8 -> 1.5/4
#   PA: reg 0.005 -> 0.003, CLAHE 0.5/4 (sin cambio)
# El paso 7 de AP es gamma con eps=1e-4 (cfg 6). El AP viejo con eps=1e-3 quedó
# archivado en step_7/gamma/AP_v3 solo como referencia histórica.
CFG_POR_VISTA = {
    "AP": dict(step7="gamma", gamma=0.7, eps=1e-4, mascara="elipse",
               reg=0.002, metodo="sinkhorn", variante_bary="debiased",
               pesos="aleatorios", peso_min=0.2,
               escala_salida="suma_pre", clahe_clip=1.5, clahe_grid=4),
    "PA": dict(step7="invertida", gamma=0.7, eps=1e-3, mascara="elipse",
               reg=0.003, metodo="sinkhorn", variante_bary="debiased",
               pesos="aleatorios", peso_min=0.2,
               escala_salida="suma_pre", clahe_clip=0.5, clahe_grid=4),
}

# Carpeta `datos` del paso 7 vigente por vista (junto a ella debe estar `registro/`).
RUTA_PASO7_POR_VISTA = {
    "AP": RAIZ_PROYECTO / "data" / "processed" / "Final_preprocessed" / "step_7" / "gamma" / "AP" / "datos",
    "PA": RAIZ_PROYECTO / "data" / "processed" / "Final_preprocessed" / "step_7" / "invertida" / "PA" / "datos",
}


# --- Rutas por defecto (ajustar a tu estructura; se pueden pasar por CLI) ---
# Carpeta(s) `datos` de la salida del paso 7. Una por resolución (la resolución se
# infiere de la forma de las imágenes). Junto a `datos` debe estar `registro/`.
CARPETAS_DATOS_DEFAULT = [str(RUTA_PASO7_POR_VISTA["AP"])]
# Las carpetas de CARPETAS_DATOS_DEFAULT deben contener SOLO imágenes de entrenamiento con
# neumonía: el filtrado por clase y la separación train/test se hacen antes de este pipeline.
CLASE_DEFAULT = "neumonia"                     # etiqueta que reciben las imágenes sintéticas
CARPETA_RESULTADOS_DEFAULT = str(RAIZ_PROYECTO / "results" / "pipelines" / "pipeline_debiased" / "ultima_corrida")

SUBCARPETA_IMAGENES = "imagenes_generadas"     # imágenes finales (post-CLAHE), una subcarpeta por clase
SUBCARPETA_NPY = "baricentros_npy"             # baricentro crudo (suma 1, float32), una subcarpeta por clase
SUBCARPETA_MUESTRAS = "muestras_png"
NOMBRE_CSV = "results.csv"                     # una fila por (imagen generada, repetición): costo y métricas
NOMBRE_CSV_SINTETICAS = "sinteticas.csv"       # una fila por imagen generada: etiquetas para el entrenamiento

EXTENSION_ENTRADA = ".npy"                     # salida del paso 7
FORMATO_IMAGEN_SALIDA = "png"                  # "png" (8 bits) | "dcm" (8 bits, MONOCHROME2)


# --- Protocolo de generación ---
# AP (v4): reg=0.002. PA (v4): reg=0.003. Ver CFG_POR_VISTA.
REGULARIZACIONES = [0.003]   # OJO: en POT el kernel es exp(-(x-y)^2/reg) sobre una rejilla
                             # normalizada a [0,1]: el desenfoque en píxeles crece con la resolución.
                             # Con --reg-equivalente, reg se define a 224 y se escala para otras resoluciones.
REG_RESOLUCION_REFERENCIA = 224
TAMANOS_GRUPO = [2]            # imágenes por baricentro (misma clase)
NUM_GRUPOS_DEFAULT = 10        # baricentros (imágenes nuevas) por clase y por combinación
REPETICIONES = 1               # repeticiones de la medición de costo (la imagen es determinística)

PESOS_DEFAULT = "uniformes"    # "uniformes" | "aleatorios"
PESO_MIN_DEFAULT = 0.2         # con pesos aleatorios, cada peso >= PESO_MIN (evita baricentros ~ copia)

# Variante del solver: "sinkhorn" (rápido) | "sinkhorn_log" (estable con reg bajo, más lento).
METODOS_SINKHORN = ["sinkhorn"]

# Formulación del baricentro (independiente de `metodo`).
# "debiased" es la ganadora del grid search v3 (AP cfg 6 y PA cfg 0).
VARIANTE_BARY_DEFAULT = "debiased"
VARIANTES_BARY = ["debiased"]

BACKENDS = ["gpu"] if CUDA_AVAILABLE else []

SEMILLA_DEFAULT = 42

NUM_ITER_MAX = 200000
STOP_THR = 1e-4
STAB_THR = None                # umbral de estabilización numérica (None = default de POT)


# --- Posprocesamiento (paso 8) ---
# Cómo volver de "masa" a intensidad:
#   "suma_pre"  : bary * suma_pre_grupo - eps  (usa la escala guardada por el paso 7; recomendado)
#   "percentil" : bary / percentil(bary, PERCENTIL_ESCALA)  (alternativa si falta el registro del paso 7)
ESCALA_SALIDA_DEFAULT = "suma_pre"
PERCENTIL_ESCALA = 99.5

# CLAHE común (mismos parámetros para TODAS las imágenes, sintéticas y reales).
# AP (v4): 1.5/4. PA (v4): 0.5/4. Los valores por vista viven en CFG_POR_VISTA;
# los de aquí son el fallback de AP, la vista canónica actual.
CLAHE_CLIP = 1.0
CLAHE_GRID = 8

NUM_MUESTRAS_DEFAULT = 30