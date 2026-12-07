# -*- coding: utf-8 -*-
"""parametros_grid_v3_confirmacion.py — PASO 8 del plan: confirmación de finalistas.

Corrida cara, una sola vez por vista, sobre los ganadores del cribado:

- 45 imágenes de train (15 por clase), 6 pares por clase, 3 semillas.
- 2 rondas SOLO en las etapas que interactúan (sigma de la 6 y reg de la 8a);
  1 ronda en el resto. TOP_K=2.
- Tolerancia de Sinkhorn normal (`stop_thr=1e-4`).
- La variante del baricentro se fija con `--variante-bary` según el paso 7;
  por defecto queda `estandar` (la más barata).
- Se exploran: etapa 2, etapa 3, sigma, eps/suavidad de la 7, reg de la 8a y
  clahe_grid de la 8b. Congeladas: 4, 5, variante/mascara de la 7, escala y
  clip de la 8b.

Uso:
  python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
      --parametros parametros_grid_v3_confirmacion --vista AP \
      --partir-de results/gridsearch/cribado_v3_AP/mejores_parametros.json \
      --variante-bary estandar \
      --salida results/gridsearch/corrida_v3_AP
"""

from parametros_grid_v3 import *  # noqa: F401,F403
from parametros_grid_v3 import GRILLAS as _GRILLAS

N_POR_CLASE = 15
N_IMAGENES = N_POR_CLASE * len(CLASES)
NUM_GRUPOS_EVAL = 6
SEMILLAS = [42, 43, 44]
TOP_K = 2
RONDAS = 1                                    # global; se afina por etapa abajo
RONDAS_POR_ETAPA = {"6": 2, "8a": 2}
CARPETA_SALIDA = RAIZ_PROYECTO / "results" / "gridsearch" / "corrida_v3_AP"

GRILLAS = {etapa: dict(params) for etapa, params in _GRILLAS.items()}
GRILLAS["5"] = {**GRILLAS["5"], "p_bajo": [0.5], "p_alto": [99.8], "ignorar_fondo": [False]}
GRILLAS["6"] = {**GRILLAS["6"], "sigma": [3.0, 2.5, 2.0, 1.5]}
GRILLAS["7"] = {**GRILLAS["7"], "variante": ["invertida"], "mascara": ["elipse"]}
GRILLAS["8a"] = {
    **GRILLAS["8a"],
    "reg": [0.003, 0.001, 0.005],
    "variante_bary": ["estandar"],            # sobrescribir con --variante-bary
    "stop_thr": [1e-4],
}
GRILLAS["8b"] = {**GRILLAS["8b"], "escala_salida": ["suma_pre"], "clahe_clip": [0.5]}
