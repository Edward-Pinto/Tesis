# -*- coding: utf-8 -*-
"""parametros_grid_v4.py — repetición de 8a/8b con el puntaje de densidad de bordes.

Motivación (ver `results/inspeccion_visual/` y `results/gridsearch/REPUNTUACION_V4.md`):
el SSIM/PSNR contra las fuentes favorece por construcción al promedio euclidiano y,
en 224, el baricentro queda demasiado suave (`dens_rel` < 1). Esta corrida:

- usa solo `Lung Opacity` (neumonía);
- forma cada par dentro del MISMO rango de edad y de la MISMA vista
  (`MUESTRA_POR_EDAD`, muestra balanceada 0-19 / 20-39 / 40-59 / 60+);
- añade `error_dens_rel = |dens_rel_generada - 1|` como métrica dominante del puntaje;
- busca `reg` (8a) y CLAHE (8b) alrededor de las configuraciones ganadoras, con
  valores más bajos de `reg` para corregir el exceso de suavizado observado a 224.

Las etapas 2-7 se congelan con la configuración ganadora de cada vista usando
`--partir-de results/gridsearch/v4_partida/<VISTA>.json` y `--etapas 8a 8b`.

Uso (una sesión por vista):
  python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
      --parametros parametros_grid_v4 --vista AP --etapas 8a 8b \
      --partir-de results/gridsearch/v4_partida/AP.json \
      --salida results/gridsearch/v4_AP
"""

from parametros_grid_v3 import *  # noqa: F401,F403
from parametros_grid_v3 import GRILLAS as _GRILLAS, DEPENDENCIAS as _DEPENDENCIAS

# =============================================================================
# 1. MUESTRA: solo neumonía, misma vista y mismo rango de edad por par
# =============================================================================
CLASES = ["Lung Opacity"]
MUESTRA_POR_EDAD = True
EDADES_CSV = RAIZ_PROYECTO / "data" / "processed" / "edades_pacientes.csv"
N_POR_CLASE = 32              # se reparte entre los 4 rangos de edad (>=2 por rango)
N_IMAGENES = N_POR_CLASE
NUM_GRUPOS_EVAL = 12          # pares por iteración (round-robin entre rangos de edad)
SEMILLA = 42
SEMILLAS = [42, 43]
BACKEND = "auto"
USAR_BRISQUE = True

# =============================================================================
# 2. ESTRATEGIA
# =============================================================================
ORDEN_ETAPAS = ["2", "3", "4", "5", "6", "7", "8a", "8b"]
TOP_K = 2
RONDAS = 1
CARPETA_SALIDA = RAIZ_PROYECTO / "results" / "gridsearch" / "v4_AP"   # se sobrescribe con --salida

# =============================================================================
# 3. CRITERIO: densidad de bordes primero; SSIM/PSNR pasan a descriptivos
# =============================================================================
METRICAS_SCORE = {
    "error_dens_rel":    (-1, 0.50),   # |dens_rel - 1|: una sola anatomía
    "error_nitidez_rel": (-1, 0.20),   # evita el baricentro borroso
    "SSIM_vs_fuentes":   (+1, 0.10),   # descriptivo
    "PSNR_vs_fuentes":   (+1, 0.05),   # descriptivo
    "BRISQUE_generada":  (-1, 0.00),   # descriptivo
}
MIN_TASA_VALIDO = 0.90
MIN_TASA_CONVERGENCIA = 0.50
MIN_COBERTURA_PARES = 0.75
NITIDEZ_REL_MIN = 0.7
NITIDEZ_REL_MAX = 1.5
MAX_SSIM_VS_FUENTE = 0.95
DESVIACION_EMPATE_SCORE = 0.0

# =============================================================================
# 4. GRILLAS (solo 8a/8b se recorren; 2-7 vienen de --partir-de)
# =============================================================================
GRILLAS = {etapa: dict(params) for etapa, params in _GRILLAS.items()}
GRILLAS["4"] = {"tamano": [224]}
GRILLAS["8a"] = {
    # Valores bajos de reg para recuperar bordes a 224 (dens_rel < 1 en la inspección).
    "reg":             [0.005, 0.003, 0.002, 0.001],
    "reg_equivalente": [False],
    "metodo":          ["sinkhorn"],
    "variante_bary":   ["debiased"],
    "tamano_grupo":    [2],
    "pesos":           ["aleatorios"],
    "peso_min":        [0.2],
    "stop_thr":        [1e-4],
    "num_iter_max":    [200000],
    "stab_thr":        [None],
}
GRILLAS["8b"] = {
    "escala_salida":    ["suma_pre"],
    "percentil_escala": [99.5],
    "clahe_clip":       [0.5, 1.0, 1.5],
    "clahe_grid":       [4, 8],
}

DEPENDENCIAS = {k: dict(v) for k, v in _DEPENDENCIAS.items()}
