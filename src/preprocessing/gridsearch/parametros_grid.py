# -*- coding: utf-8 -*-
"""parametros_grid.py — ÚNICO archivo de parámetros del grid search del preprocesamiento.

Concentra los parámetros de crop_square, inpainting_marcadores, reescalado_224,
normalizacion_percentiles, suavizado_gaussiano, masa_normalizacion y del paso 8
(barycenter_pipeline + postproceso + config del baricentro). Es lo único que hay que editar.

CÓMO SE LEE
-----------
* GRILLAS[etapa] es un dict {parametro: [valores a probar]}.
* El PRIMER valor de cada lista es el valor POR DEFECTO (el de tus scripts). Con él se arma la
  configuración base, y es el que usan las etapas que todavía no se han optimizado.
* Una lista de un solo valor = parámetro fijo (no se busca nada sobre él).
* Un parámetro que solo tiene sentido bajo cierta condición (p. ej. `gamma` solo si
  variante == "gamma") se declara en DEPENDENCIAS: las combinaciones sin sentido se eliminan
  y no se evalúan dos veces.

ETAPAS (en orden). El paso 8 se divide en dos porque su costo es muy distinto:
    "2"   crop_square                 recorte de borde negro + cuadrado
    "3"   inpainting_marcadores       inpainting de marcadores/texto
    "4"   reescalado_224              reescalado (INTER_AREA)
    "5"   normalizacion_percentiles   clip por percentiles -> [0,1]
    "6"   suavizado_gaussiano         suavizado gaussiano
    "7"   masa_normalizacion          variante de masa + máscara + piso eps + suma 1
    "8a"  baricentro                  reg, método Sinkhorn, grupos, pesos, tolerancias (caro)
    "8b"  posproceso + CLAHE          escala de salida y CLAHE común (barato: reutiliza 8a)

ESTRATEGIA
----------
Búsqueda por etapas (coordenada a coordenada): se evalúa la grilla de la etapa 2 con el resto
en sus valores por defecto, se queda con la mejor, pasa a la etapa 3, etc. TOP_K controla
cuántas configuraciones sobreviven entre etapas (1 = voraz; N = búsqueda en haz; None = grid
completo, producto cartesiano). RONDAS > 1 repite el recorrido con las demás etapas ya
optimizadas.

Cada "iteración" = una configuración completa. Se corre el flujo 2..8 sobre una muestra fija de
imágenes de ENTRENAMIENTO con neumonía, se generan baricentros sobre pares fijos y se miden
PSNR / SSIM / BRISQUE / nitidez. Cada iteración deja su CSV.
"""

from pathlib import Path

# Raíz del proyecto (Tesis/): src/preprocessing/gridsearch/parametros_grid.py -> parents[3]
RAIZ_PROYECTO = Path(__file__).resolve().parents[3]

# =============================================================================
# 1. RUTAS
# =============================================================================
DIR_SCRIPTS_PREPROC = RAIZ_PROYECTO / "src" / "preprocessing"          # donde viven crop_square.py, etc.
DIR_BARICENTRO = DIR_SCRIPTS_PREPROC / "baricentro_pipeline"           # donde viven main.py, config.py, ...
CARPETA_STEP1 = (RAIZ_PROYECTO / "data" / "processed" / "Final_preprocessed"
                 / "step_1" / "Neumonia")                              # <CARPETA_STEP1>/<VISTA>/*.dcm
VISTA = "AP"                                                           # "AP" | "PA"
# CSV de crear_particion.py (columnas patientId, class, split). Si existe, la muestra del grid
# search se toma SOLO de split == "train" (para no ajustar hiperparámetros con imágenes de prueba).
PARTICION_CSV = RAIZ_PROYECTO / "data" / "processed" / "particion.csv"
CARPETA_SALIDA = RAIZ_PROYECTO / "results" / "gridsearch" / "corrida_01"

# =============================================================================
# 2. MUESTRA Y PROTOCOLO DE EVALUACIÓN (comunes a todas las iteraciones)
# =============================================================================
N_IMAGENES = 30            # imágenes de la muestra (pasan por los pasos 2-7)
NUM_GRUPOS_EVAL = 8        # baricentros generados por iteración (pares fijos, mismos en todas)
SEMILLA = 42
CLASE = "neumonia"
BACKEND = "auto"           # "auto" (gpu si hay CUDA) | "gpu" | "cpu"
USAR_BRISQUE = True        # requiere `pip install piq`; si falta se omite y se avisa

# =============================================================================
# 3. ESTRATEGIA DE BÚSQUEDA
# =============================================================================
ORDEN_ETAPAS = ["2", "3", "4", "5", "6", "7", "8a", "8b"]
TOP_K = 1                  # configuraciones que sobreviven entre etapas (None = todas = grid completo)
RONDAS = 1                 # veces que se recorren las etapas

# =============================================================================
# 4. CRITERIO DE SELECCIÓN
# =============================================================================
# Cada métrica se lleva a [0,1] entre las iteraciones de la misma etapa (min-max) y se combina
# con estos pesos. signo: +1 = mayor es mejor, -1 = menor es mejor. Se puede usar cualquier
# columna del resumen (ver resumen_etapa_*.csv). Pesos iguales = criterio neutro.
#
# OJO: PSNR/SSIM contra las fuentes miden FIDELIDAD, no realismo: un baricentro borroso (reg alto,
# parecido al promedio euclidiano) también puntúa bien. Por eso se combinan con BRISQUE y con el
# error de nitidez relativa |log(nitidez_gen / nitidez_fuentes)|, que penaliza el desenfoque.
METRICAS_SCORE = {
    "SSIM_vs_fuentes":    (+1, 1.0),
    "PSNR_vs_fuentes":    (+1, 1.0),
    "BRISQUE_generada":   (-1, 1.0),
    "error_nitidez_rel":  (-1, 1.0),
    # Opcionales:
    # "delta_BRISQUE_vs_euclid": (-1, 1.0),   # BRISQUE(baricentro) - BRISQUE(promedio euclidiano)
    # "tiempo_s":                (-1, 0.5),   # costo de cómputo del baricentro
}
# Una iteración que no cumpla estas restricciones queda fuera de la selección.
MIN_TASA_VALIDO = 0.90          # fracción de baricentros finitos y con suma > 0
MIN_TASA_CONVERGENCIA = 0.50    # fracción que converge antes de num_iter_max
MIN_COBERTURA_PARES = 0.75      # fracción de los pares esperados que se pudo evaluar

# =============================================================================
# 5. GRILLAS POR ETAPA   (primer valor = por defecto)
# =============================================================================
GRILLAS = {
    # --- Paso 2: crop_square.py -------------------------------------------------
    "2": {
        "thr":             [0.05, 0.03, 0.08],  # umbral de "no negro" sobre [0,1]
        "min_frac":        [0.02],              # fracción mínima de fila/columna con contenido
        "margin":          [0.01, 0.03],        # margen extra alrededor de la caja
        "max_trim":        [0.10],              # tolerancia para recortar al lado menor
        "size":            [None],              # reescalado interno de crop_square (None: lo hace el paso 4)
        "max_black_after": [0.15],              # solo alertas del report.csv (no cambian la imagen)
        "min_kept":        [0.35],              # solo alertas del report.csv
    },
    # --- Paso 3: inpainting_marcadores.py ---------------------------------------
    "3": {
        "umbral_sat":       [0.98, 0.99],
        "area_max_frac":    [0.005],
        "area_min_px":      [3],
        "dilatacion":       [3, 5],
        "radio_inpaint":    [5],
        "metodo":           ["telea", "ns"],
        "usar_tophat":      [False],            # poner [False, True] para probar el top-hat
        "tophat_kernel":    [15],               # solo activo si usar_tophat
        "tophat_umbral":    [0.25],             # solo activo si usar_tophat
        "max_frac_mascara": [0.02],
    },
    # --- Paso 4: reescalado_224.py ----------------------------------------------
    # Las métricas NO son comparables entre resoluciones: se busca en una sola (224 por defecto;
    # corre otra búsqueda con --tamano 64). La interpolación es INTER_AREA fija en el script.
    "4": {
        "tamano": [224],
    },
    # --- Paso 5: normalizacion_percentiles.py -----------------------------------
    "5": {
        "p_bajo":        [1.0, 0.5, 2.0],
        "p_alto":        [99.0, 98.0, 99.5],
        "ignorar_fondo": [False],
    },
    # --- Paso 6: suavizado_gaussiano.py -----------------------------------------
    "6": {
        "sigma": [1.0, 0.5, 1.5, 2.0],
    },
    # --- Paso 7: masa_normalizacion.py ------------------------------------------
    "7": {
        "variante": ["directa", "invertida", "gamma"],
        "gamma":    [0.7],                      # solo activo si variante == "gamma"
        "eps":      [1e-4, 1e-3],
        "mascara":  ["ninguna", "elipse"],
        "cy":       [0.50],                     # los 5 siguientes solo activos con mascara == "elipse"
        "cx":       [0.50],
        "ry":       [0.46],
        "rx":       [0.42],
        "suavidad": [0.08],
    },
    # --- Paso 8a: barycenter_pipeline.py + config.py (cálculo del baricentro) ----
    "8a": {
        "reg":             [0.003, 0.001, 0.01],  # regularización entrópica (la más influyente)
        "reg_equivalente": [False],               # True: reg se define a 224 y se reescala por resolución
        "metodo":          ["sinkhorn"],          # "sinkhorn" | "sinkhorn_log" (estable con reg bajo, más lento)
        "tamano_grupo":    [2],                   # imágenes por baricentro
        "pesos":           ["uniformes"],         # "uniformes" | "aleatorios"
        "peso_min":        [0.2],                 # solo activo con pesos == "aleatorios"
        "stop_thr":        [1e-4],
        "num_iter_max":    [200000],              # bájalo (p. ej. 20000) si la búsqueda tarda demasiado
        "stab_thr":        [None],                # None = valor por defecto de POT
    },
    # --- Paso 8b: postproceso.py + config.py (CLAHE común) ----------------------
    "8b": {
        "escala_salida":    ["suma_pre", "percentil"],
        "percentil_escala": [99.5],               # solo activo con escala_salida == "percentil"
        "clahe_clip":       [2.0, 1.0, 3.0],
        "clahe_grid":       [8],
    },
}

# Parámetros que solo importan bajo cierta condición: {etapa: {param: (param_condicion, [valores])}}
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
REG_RESOLUCION_REFERENCIA = 224   # solo se usa con reg_equivalente=True (igual que config.py del baricentro)
N_MUESTRAS_POR_PASO = 1           # PNG de muestra que escribe cada script (>=1; con 0 sus figuras fallan)
