# -*- coding: utf-8 -*-
"""parametros_grid_v3_finalistas.py — PASO 7 del plan: estándar contra debiased.

Se corre DESPUÉS del cribado, partiendo de su `mejores_parametros.json` y con
los 2 o 3 valores de `reg` que sobrevivieron (se pueden pasar con `--regs`).

Mismos pares y mismos pesos para las dos variantes dentro de cada semilla;
2 semillas para medir el ruido. TOP_K=None conserva TODAS las combinaciones:
la regla de decisión es quedarse con `estandar` salvo que `debiased` mejore de
forma clara (gap mayor que la desviación entre semillas) y el costo extra sea
aceptable. El runner ya aplica ese desempate y prefiere el más barato.

Después de esta sesión hay que revisar visualmente ~10 pares por variante con
`muestras_png` / CSV por iteración antes de fijar la variante ganadora.

Uso:
  python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
      --parametros parametros_grid_v3_finalistas --vista AP --etapas 8a \
      --partir-de results/gridsearch/cribado_v3_AP/mejores_parametros.json \
      --regs 0.005 0.003 0.001 \
      --salida results/gridsearch/finalistas_v3_AP
"""

from parametros_grid_v3 import *  # noqa: F401,F403
from parametros_grid_v3 import GRILLAS as _GRILLAS

# Se conservan TODAS las etapas en ORDEN_ETAPAS para que la cadena 2-7 pueda
# construirse; la sesión se limita con `--etapas 8a` en la línea de comandos.
N_POR_CLASE = 15              # 45 imágenes, como la confirmación
N_IMAGENES = N_POR_CLASE * len(CLASES)
NUM_GRUPOS_EVAL = 6
SEMILLAS = [42, 43]           # ruido para decidir si la diferencia es real
TOP_K = None                  # conservar estándar Y debiased
RONDAS = 1
CARPETA_SALIDA = RAIZ_PROYECTO / "results" / "gridsearch" / "finalistas_v3_AP"

GRILLAS = {etapa: dict(params) for etapa, params in _GRILLAS.items()}
GRILLAS["8a"] = {
    **GRILLAS["8a"],
    "reg": [0.003, 0.001, 0.005],        # reemplazar con --regs según el cribado
    "variante_bary": ["estandar", "debiased"],
    "stop_thr": [1e-4],                  # tolerancia normal
}
