# -*- coding: utf-8 -*-
"""parametros_grid_v3.py — corrida v3 del grid search (plan, paso 3).

NOTA: para el plan por sesiones use `parametros_grid_v3_cribado.py`,
`parametros_grid_v3_finalistas.py` y `parametros_grid_v3_confirmacion.py`.
Este módulo conserva la grilla completa (357 iteraciones de cota, 3 semillas)
y la formulación histórica `debiased`.

Incorpora las correcciones 3.1-3.10 del plan de ajuste:
- puntaje normalizado con pesos explícitos y BRISQUE descriptivo (peso 0)
- restricción dura de nitidez relativa [0.7, 1.5] y SSIM_max_vs_fuente < 0.95
- referencia euclidiana ya registrada por calidad_grid.py
- pesos del baricentro fijos en [0.2, 0.8] (no optimizados)
- muestra solo de train con val_reservada == False desde particion.csv
- 3 clases, 3 semillas, TOP_K=2, RONDAS=2

Ejemplos:
  python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --parametros parametros_grid_v3 --vista AP --salida results/gridsearch/corrida_v3_AP
  python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --parametros parametros_grid_v3 --vista PA --salida results/gridsearch/corrida_v3_PA
  # 3.10: reajuste 8a/8b para 64x64 (partir de la configuración ganadora a 224)
  python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --parametros parametros_grid_v3 --vista AP --tamano 64 --etapas 8a 8b --partir-de results/gridsearch/corrida_v3_AP/mejores_parametros.json --salida results/gridsearch/corrida_v3_AP_64
"""

from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parents[3]

# =============================================================================
# 1. RUTAS
# =============================================================================
DIR_SCRIPTS_PREPROC = RAIZ_PROYECTO / "src" / "preprocessing"
DIR_BARICENTRO = DIR_SCRIPTS_PREPROC / "baricentro_pipeline"
CARPETA_STEP1 = RAIZ_PROYECTO / "data" / "processed" / "Final_preprocessed" / "step_1" / "Neumonia"
VISTA = "AP"  # se sobrescribe con --vista
PARTICION_CSV = RAIZ_PROYECTO / "data" / "processed" / "particion.csv"
# Fuente por vista con las 3 clases; {VISTA} se resuelve en runtime.
RAICES_MUESTRA = [RAIZ_PROYECTO / "data" / "processed" / "split" / "{VISTA}"]
CARPETA_SALIDA = RAIZ_PROYECTO / "results" / "gridsearch" / "corrida_v3_AP"

# =============================================================================
# 2. MUESTRA Y PROTOCOLO (3.7, 3.8, 3.9)
# =============================================================================
CLASES = ["Lung Opacity", "No Lung Opacity / Not Normal", "Normal"]
N_POR_CLASE = 15        # 10-15 por clase (3.9); total 45 imágenes
N_IMAGENES = N_POR_CLASE * len(CLASES)
NUM_GRUPOS_EVAL = 6     # baricentros por iteración por clase (total depende de clases)
SEMILLA = 42
SEMILLAS = [42, 43, 44] # 3.7: variabilidad por semillas
BACKEND = "auto"
USAR_BRISQUE = True     # 3.2: descriptivo, peso 0 en score

# =============================================================================
# 3. ESTRATEGIA (3.7)
# =============================================================================
ORDEN_ETAPAS = ["2", "3", "4", "5", "6", "7", "8a", "8b"]
TOP_K = 2
RONDAS = 2

# =============================================================================
# 4. CRITERIO DE SELECCIÓN (3.1, 3.2, 3.3, 3.6)
# =============================================================================
METRICAS_SCORE = {
    "SSIM_vs_fuentes":   (+1, 0.35),
    "PSNR_vs_fuentes":   (+1, 0.15),
    "error_nitidez_rel": (-1, 0.35),
    "BRISQUE_generada":  (-1, 0.00),  # descriptivo: BRISQUE no calibrado para RX
}
MIN_TASA_VALIDO = 0.90
MIN_TASA_CONVERGENCIA = 0.50
MIN_COBERTURA_PARES = 0.75
NITIDEZ_REL_MIN = 0.7
NITIDEZ_REL_MAX = 1.5
MAX_SSIM_VS_FUENTE = 0.95
DESVIACION_EMPATE_SCORE = 0.0

# =============================================================================
# 5. GRILLAS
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
        "usar_tophat":      [False, True],
        "tophat_kernel":    [15],
        "tophat_umbral":    [0.25, 0.35],
        "max_frac_mascara": [0.02],
    },
    "4": {
        "tamano": [224],  # 3.10: repetir 8a/8b con --tamano 64
    },
    "5": {
        "p_bajo":        [0.5, 0.2, 1.0],
        "p_alto":        [99.5, 99.8, 99.0],
        "ignorar_fondo": [False, True],
    },
    "6": {
        "sigma": [2.0, 2.5, 3.0, 1.5],
    },
    "7": {
        "variante": ["invertida", "directa", "gamma"],
        "gamma":    [0.7],
        "eps":      [1e-4, 1e-3],
        "mascara":  ["elipse", "ninguna"],
        "cy":       [0.50],
        "cx":       [0.50],
        "ry":       [0.46],
        "rx":       [0.42],
        "suavidad": [0.08, 0.15],
    },
    "8a": {
        "reg":             [0.003, 0.001, 0.005, 0.0005],
        "reg_equivalente": [False],
        "metodo":          ["sinkhorn"],
        "variante_bary":   ["debiased"],       # formulación usada en v2; compare con finalistas
        "tamano_grupo":    [2],
        "pesos":           ["aleatorios"],  # 3.5: decisión de diseño, no optimizada
        "peso_min":        [0.2],           # implica [0.2, 0.8] para grupos de 2
        "stop_thr":        [1e-4],
        "num_iter_max":    [200000],
        "stab_thr":        [None],
    },
    "8b": {
        "escala_salida":    ["suma_pre", "percentil"],
        "percentil_escala": [99.5],
        "clahe_clip":       [1.0, 0.5, 1.5],
        "clahe_grid":       [8, 4],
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
