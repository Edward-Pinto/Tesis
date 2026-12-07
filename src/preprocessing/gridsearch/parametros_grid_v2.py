# -*- coding: utf-8 -*-
"""parametros_grid_v2.py — segunda corrida del grid search (AP y PA).

Punto de partida = mejores_parametros.json de `verificacion_csv` (corrida 1).
El PRIMER valor de cada lista es justamente ese mejor valor, así las etapas que
no se exploran conservan la configuración ganadora anterior. Se agregan valores
nuevos (bordes de la grilla anterior + parámetros antes fijos) con posible mejora:

  paso 2 : thr más bajo (0.02) y margin mayor (0.05)
  paso 3 : umbral_sat 0.995, dilatación 7 y Top-hat (antes fijo en False)
  paso 5 : percentiles más agresivos (0.2 / 99.8) e ignorar_fondo
  paso 6 : sigma por encima del máximo probado (2.5, 3.0)
  paso 7 : suavidad de la elipse y variante gamma
  paso 8a: reg 0.005/0.0005 y pesos aleatorios (sinkhorn_log se descartó: 82-249 s por evaluación
           sin mejorar el SSIM; quedan 2 evaluaciones guardadas en la corrida AP parcial)
  paso 8b: clahe_clip 0.5/1.5 y rejilla CLAHE 4

La vista se elige por CLI (--vista AP o --vista PA) y la salida con --salida.
El protocolo de muestra (10 imágenes, 2 pares) se mantiene igual que en la
corrida 1 para que los puntajes sean comparables.
"""

from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parents[3]

# =============================================================================
# 1. RUTAS
# =============================================================================
DIR_SCRIPTS_PREPROC = RAIZ_PROYECTO / "src" / "preprocessing"
DIR_BARICENTRO = DIR_SCRIPTS_PREPROC / "baricentro_pipeline"
# Raíz pedida: <...>/step_1/Neumonia; el grid search le agrega /<VISTA>.
CARPETA_STEP1 = (RAIZ_PROYECTO / "data" / "processed" / "Final_preprocessed"
                 / "step_1" / "Neumonia")
VISTA = "AP"                                                           # se sobrescribe con --vista
PARTICION_CSV = RAIZ_PROYECTO / "data" / "processed" / "particion.csv"
CARPETA_SALIDA = RAIZ_PROYECTO / "results" / "gridsearch" / "corrida_v2_AP"  # se sobrescribe con --salida

# =============================================================================
# 2. MUESTRA Y PROTOCOLO (idénticos a la corrida 1)
# =============================================================================
N_IMAGENES = 10
NUM_GRUPOS_EVAL = 2
SEMILLA = 42
CLASE = "neumonia"
BACKEND = "auto"
USAR_BRISQUE = True

# =============================================================================
# 3. ESTRATEGIA
# =============================================================================
ORDEN_ETAPAS = ["2", "3", "4", "5", "6", "7", "8a", "8b"]
TOP_K = 1
RONDAS = 1

# =============================================================================
# 4. CRITERIO DE SELECCIÓN (idéntico a la corrida 1)
# =============================================================================
METRICAS_SCORE = {
    "SSIM_vs_fuentes":    (+1, 1.0),
    "PSNR_vs_fuentes":    (+1, 1.0),
    "BRISQUE_generada":   (-1, 1.0),
    "error_nitidez_rel":  (-1, 1.0),
}
MIN_TASA_VALIDO = 0.90
MIN_TASA_CONVERGENCIA = 0.50
MIN_COBERTURA_PARES = 0.75

# =============================================================================
# 5. GRILLAS  (primer valor = mejor de la corrida 1)
# =============================================================================
GRILLAS = {
    "2": {
        "thr":             [0.05, 0.03, 0.08, 0.02],
        "min_frac":        [0.02],
        "margin":          [0.01, 0.03, 0.05],
        "max_trim":        [0.10],
        "size":            [None],
        "max_black_after": [0.15],
        "min_kept":        [0.35],
    },
    "3": {
        "umbral_sat":       [0.99, 0.995],
        "area_max_frac":    [0.005],
        "area_min_px":      [3],
        "dilatacion":       [5, 7],
        "radio_inpaint":    [5],
        "metodo":           ["telea", "ns"],
        "usar_tophat":      [False, True],      # NUEVO: antes fijo en False
        "tophat_kernel":    [15],
        "tophat_umbral":    [0.25, 0.35],       # NUEVO: solo con top-hat
        "max_frac_mascara": [0.02],
    },
    "4": {
        "tamano": [224],                        # fijo: métricas no comparables entre resoluciones
    },
    "5": {
        "p_bajo":        [0.5, 0.2, 1.0],
        "p_alto":        [99.5, 99.8, 99.0],
        "ignorar_fondo": [False, True],         # NUEVO: antes fijo en False
    },
    "6": {
        "sigma": [2.0, 2.5, 3.0, 1.5],
    },
    "7": {
        "variante": ["invertida", "directa", "gamma"],
        "gamma":    [0.7],                      # solo activo con variante == "gamma"
        "eps":      [1e-4, 1e-3],
        "mascara":  ["elipse", "ninguna"],
        "cy":       [0.50],
        "cx":       [0.50],
        "ry":       [0.46],
        "rx":       [0.42],
        "suavidad": [0.08, 0.15],               # NUEVO: solo con mascara == "elipse"
    },
    "8a": {
        "reg":             [0.003, 0.001, 0.005, 0.0005],
        "reg_equivalente": [False],
        "metodo":          ["sinkhorn"],                 # sinkhorn_log descartado por costo/beneficio
        "tamano_grupo":    [2],
        "pesos":           ["uniformes", "aleatorios"],   # NUEVO: antes solo uniformes
        "peso_min":        [0.2],                         # solo con pesos == "aleatorios"
        "stop_thr":        [1e-4],
        "num_iter_max":    [200000],
        "stab_thr":        [None],
    },
    "8b": {
        "escala_salida":    ["suma_pre", "percentil"],
        "percentil_escala": [99.5],                       # solo con escala_salida == "percentil"
        "clahe_clip":       [1.0, 0.5, 1.5],
        "clahe_grid":       [8, 4],                       # NUEVO: antes solo 8
    },
}

DEPENDENCIAS = {
    "3": {"tophat_kernel": ("usar_tophat", [True]),
          "tophat_umbral": ("usar_tophat", [True])},
    "7": {"gamma":    ("variante", ["gamma"]),
          "cy":       ("mascara", ["elipse"]),
          "cx":       ("mascara", ["elipse"]),
          "ry":       ("mascara", ["elipse"]),
          "rx":       ("mascara", ["elipse"]),
          "suavidad": ("mascara", ["elipse"])},
    "8a": {"peso_min": ("pesos", ["aleatorios"])},
    "8b": {"percentil_escala": ("escala_salida", ["percentil"])},
}

# =============================================================================
# 6. OTROS
# =============================================================================
REG_RESOLUCION_REFERENCIA = 224
N_MUESTRAS_POR_PASO = 1
