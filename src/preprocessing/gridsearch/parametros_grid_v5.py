# -*- coding: utf-8 -*-
"""parametros_grid_v5.py — refinamiento de 8a/8b para acercar `dens_rel` de PA a 1.

Objetivo de esta corrida (pedido 2026-12-05): **reducir el error de densidad de
bordes de PA**, es decir llevar `dens_rel` desde 0.932 (v4) hacia 1.0.  Como
`dens_rel < 1` significa "baricentro más suave que las fuentes", el objetivo se
implementa minimizando `error_dens_rel = |dens_rel_generada - 1|`, con la
restricción de nitidez ya vigente (0.7–1.5).

Diferencias con v4:
- Malla de `reg` más fina alrededor del cruce 0.002–0.003 (13 valores).
- Se exploran las dos formulaciones del baricentro (`debiased`, `estandar`) que v4
  dejó fijas. `sinkhorn_log` se descarta tras el piloto: métricas idénticas a
  `sinkhorn` pero ~20x más lento (inviable en ~6 h).
- CLAHE más fino (clip 0.5–1.2 × grid 4/8; se evitan combos equivalentes por grid).
- Muestra más grande y estable: 64 imágenes (16 por rango de edad), 24 pares por
  iteración, 5 semillas; se conserva la regla de par dentro del MISMO rango de edad
  y la separación AP/PA.
- 2 rondas solo en 8a (refinamiento), 1 en 8b.

Las etapas 2–7 se congelan con `--partir-de results/gridsearch/v4_PA/mejores_parametros.json`
(o el ganador de AP). Solo se recorren 8a y 8b.

Uso:
  python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
      --parametros parametros_grid_v5 --vista PA --etapas 8a 8b \
      --partir-de results/gridsearch/v4_PA/mejores_parametros.json \
      --salida results/gridsearch/v5_PA
"""

from parametros_grid_v3 import *  # noqa: F401,F403
from parametros_grid_v3 import GRILLAS as _GRILLAS, DEPENDENCIAS as _DEPENDENCIAS

# =============================================================================
# 1. MUESTRA: solo neumonía, misma vista y mismo rango de edad por par
# =============================================================================
CLASES = ["Lung Opacity"]
MUESTRA_POR_EDAD = True
EDADES_CSV = RAIZ_PROYECTO / "data" / "processed" / "edades_pacientes.csv"
N_POR_CLASE = 64              # 16 por rango de edad (>=2 por rango)
N_IMAGENES = N_POR_CLASE
NUM_GRUPOS_EVAL = 24          # pares por iteración (round-robin entre rangos)
SEMILLA = 42
SEMILLAS = [42, 43, 44, 45, 46]   # 5 semillas: dens_rel es ruidosa
BACKEND = "auto"
USAR_BRISQUE = True

# =============================================================================
# 2. ESTRATEGIA
# =============================================================================
ORDEN_ETAPAS = ["2", "3", "4", "5", "6", "7", "8a", "8b"]
TOP_K = 2
RONDAS = 1
RONDAS_POR_ETAPA = {"8a": 2, "8b": 1}   # refinar reg; CLAHE con una pasada
CARPETA_SALIDA = RAIZ_PROYECTO / "results" / "gridsearch" / "v5_PA"   # --salida lo sobrescribe

# =============================================================================
# 3. CRITERIO: densidad de bordes como objetivo principal
# =============================================================================
METRICAS_SCORE = {
    "error_dens_rel":    (-1, 0.60),   # |dens_rel - 1|: una sola anatomía
    "error_nitidez_rel": (-1, 0.15),   # evita el baricentro borroso
    "SSIM_vs_fuentes":   (+1, 0.15),   # descriptivo, menor peso que v4
    "PSNR_vs_fuentes":   (+1, 0.10),   # descriptivo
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
    # Malla fina alrededor del cruce observado en v4 (PA: 0.003 -> 0.932, 0.002 -> 1.071)
    # y del piloto v5 (0.0025 -> 0.983 con 1 semilla).
    "reg":             [0.0035, 0.0032, 0.0030, 0.0029, 0.0028, 0.0027, 0.0026,
                        0.0025, 0.0024, 0.0022, 0.0020, 0.0018, 0.0016],
    "reg_equivalente": [False],
    "metodo":          ["sinkhorn"],                 # sinkhorn_log: idéntico pero ~20x más lento
    "variante_bary":   ["debiased", "estandar"],     # estandar cruza por encima de 1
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
    "clahe_clip":       [0.4, 0.5, 0.6, 0.7, 0.8, 1.0],
    "clahe_grid":       [4, 8],
}

DEPENDENCIAS = {k: dict(v) for k, v in _DEPENDENCIAS.items()}
