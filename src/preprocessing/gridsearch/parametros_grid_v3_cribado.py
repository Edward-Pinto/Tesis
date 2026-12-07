# -*- coding: utf-8 -*-
"""parametros_grid_v3_cribado.py — CRIBADO BARATO (plan de sesiones, pasos 4-6).

Hereda el criterio de `parametros_grid_v3.py` (ya corregido) y recorta el costo:

- ~21 imágenes de entrenamiento (7 por clase, sin val_reservada), 3 pares por clase.
- 1 semilla, 1 ronda, TOP_K=3, comparación por pares fijos con los mismos pesos.
- Etapas estables congeladas: 4 (224), 7 (variante `invertida`, máscara `elipse`),
  8b (`escala_salida=suma_pre`), 5 (percentiles de v2) y CLAHE clip 0.5.
- 8a: 3 valores de `reg`, variante `estandar` y tolerancia laxa (`stop_thr=1e-3`).
  El primer valor de `reg` (0.005) es el que se usa mientras se ajustan las etapas 2-7.

La tolerancia laxa solo acorta el cribado: la confirmación vuelve a `stop_thr=1e-4`.

Uso (una sesión por vista):
  python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
      --parametros parametros_grid_v3_cribado --vista AP \
      --salida results/gridsearch/cribado_v3_AP
  python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
      --parametros parametros_grid_v3_cribado --vista PA \
      --salida results/gridsearch/cribado_v3_PA
"""

from parametros_grid_v3 import *  # noqa: F401,F403
from parametros_grid_v3 import GRILLAS as _GRILLAS, DEPENDENCIAS as _DEPENDENCIAS

# --- Protocolo barato ---
N_POR_CLASE = 7               # 3 clases -> 21 imágenes
N_IMAGENES = N_POR_CLASE * len(CLASES)
NUM_GRUPOS_EVAL = 3           # pares fijos por clase (misma muestra y pesos en todas las iteraciones)
SEMILLAS = [42]
TOP_K = 3
RONDAS = 1
CARPETA_SALIDA = RAIZ_PROYECTO / "results" / "gridsearch" / "cribado_v3_AP"  # se sobrescribe con --salida

# --- Grillas: se exploran 2, 3, 6 (sigma), 7 (eps/suavidad), 8a (reg) y 8b (grid) ---
GRILLAS = {etapa: dict(params) for etapa, params in _GRILLAS.items()}
GRILLAS["5"] = {**GRILLAS["5"], "p_bajo": [0.5], "p_alto": [99.8], "ignorar_fondo": [False]}
GRILLAS["7"] = {**GRILLAS["7"], "variante": ["invertida"], "mascara": ["elipse"]}
GRILLAS["8a"] = {
    **GRILLAS["8a"],
    "reg": [0.005, 0.003, 0.001],   # el mayor converge antes: se usa en etapas 2-7
    "variante_bary": ["estandar"],  # debiased solo entre finalistas (paso 7)
    "stop_thr": [1e-3],             # tolerancia laxa SOLO en cribado
}
GRILLAS["8b"] = {**GRILLAS["8b"], "escala_salida": ["suma_pre"], "clahe_clip": [0.5]}
DEPENDENCIAS = {k: dict(v) for k, v in _DEPENDENCIAS.items()}
