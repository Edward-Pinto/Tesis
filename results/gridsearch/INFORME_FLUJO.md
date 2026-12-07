# Informe del flujo completo de obtención de los hiperparámetros

**Fecha del informe:** 2026-11-27  
**Alcance:** Cómo se llegó a los mejores hiperparámetros guardados en `MEJORES_HIPERPARAMETROS.md`, desde la entrada de datos hasta su aplicación al dataset completo.  
**Fuentes:** código en `src/preprocessing/`, manifiestos, logs, resúmenes CSV y respaldos en `results/gridsearch/`. Rutas relativas a `E:\Tesis` salvo indicación contraria.

---

## 1. Resumen ejecutivo

Se ajustaron los parámetros de un pipeline de preprocesamiento de radiografías de neumonía (etapas 2 a 8b) mediante una **búsqueda por etapas** con validación sobre una muestra fija de 10 imágenes por vista. Se ejecutaron tres corridas: una inicial de verificación (grilla original, AP), una segunda con grilla ampliada para AP y la misma para PA, ambas partiendo del mejor resultado de la primera. Tras detectar que `sinkhorn_log` era demasiado costoso sin mejorar el SSIM, se eliminó de la grilla y se reanudaron las corridas desde caché. El resultado son dos configuraciones finales —una por vista— guardadas en `mejores_parametros.json` de cada corrida y consolidadas en `MEJORES_HIPERPARAMETROS.md`.

Flujo resumido:

```
DICOM step_1 (AP / PA)
  → muestra determinista (10 imgs, semilla 42)
  → pasos 2..7 encadenados y cacheados por hash
  → paso 8a: baricentro de Wasserstein sobre pares fijos (2 por evaluación)
  → paso 8b: reconstrucción a intensidad + CLAHE
  → métricas SSIM/PSNR/BRISQUE/nitidez → score con restricciones
  → selección greedy por etapa (TOP_K=1, 1 ronda)
  → mejores_parametros.json
  → run_all.py --desde-gridsearch (todo el dataset) + run_con_parametros.py (paso 8)
```

---

## 2. Entrada de datos y etapas del pipeline

**Entrada:** `data/processed/Final_preprocessed/step_1/Neumonia/<AP|PA>/*.dcm`. Si existe `data/processed/particion.csv`, se filtran solo los `patientId` del split `train`; en la ejecución real **no existía** ese archivo, por lo que se avisó en los logs que la muestra podía incluir imágenes de prueba.

**Muestra:** `random.Random(42).sample(archivos_ordenados, 10)`, copiada a `<salida>/work/step_1_muestra/`. Los IDs quedan registrados en cada `manifiesto.json`. La firma de la muestra entra en todos los hashes de caché.

| Etapa | Script | Función | Parámetros explorados |
|---|---|---|---|
| 2 | `crop_square.py` | Recorte cuadrado content-aware sobre DICOM, conserva metadatos | `thr`, `margin`, `max_trim`, `min_frac`, `max_black_after`, `min_kept` |
| 3 | `inpainting_marcadores.py` | Detección y borrado de marcadores radiopacos (componentes conexas + `cv2.inpaint`) | `umbral_sat`, `dilatacion`, `metodo` (telea/ns), `usar_tophat`, `tophat_umbral`, `radio_inpaint` |
| 4 | `reescalado_224.py` | Reescalado a 224×224 con `INTER_AREA` | `tamano` (fijo en 224 para este estudio) |
| 5 | `normalizacion_percentiles.py` | Normalización percentil a `[0,1]` | `p_bajo`, `p_alto`, `ignorar_fondo` |
| 6 | `suavizado_gaussiano.py` | Suavizado gaussiano con borde reflectivo | `sigma` |
| 7 | `masa_normalizacion.py` | Variante de masa, máscara elíptica, `eps` y registro de `suma_pre` para el paso 8 | `variante`, `gamma`, `eps`, `mascara`, `suavidad` |
| 8a | `baricentro_pipeline/barycenter_pipeline.py` | Baricentro de Wasserstein regularizado (POT, `convolutional_barycenter2d_debiased`) | `reg`, `metodo`, `pesos`, `tamano_grupo`, `stop_thr`, `num_iter_max` |
| 8b | `postproceso.py` | Reconstrucción a intensidad (`suma_pre`/`percentil`) y CLAHE | `escala_salida`, `percentil_escala`, `clahe_clip`, `clahe_grid` |

Los pasos 2–7 no se reimplementan en el buscador: se invocan sus `main()` reales con los mismos flags de CLI que `run_all.py`. Las salidas de cada paso se cachean en `<salida>/work/step_<n>/<hash>/` con un `_OK`; el hash incluye la muestra, la semilla y los parámetros acumulados, de modo que dos combinaciones que comparten prefijo reutilizan el trabajo previo.

---

## 3. Diseño del experimento

### 3.1 Protocolo común a las tres corridas

- 10 imágenes de muestra, semilla 42, **2 pares de imágenes por evaluación** (`--num-grupos 2`).
- Resolución fija 224×224; las métricas **no son comparables** con corridas a 64×64.
- Backend GPU y BRISQUE activo (`piq` vía `_cargar_brisque()`).
- Un solo grupo por clase (`neumonia`); mismos pares rehechos con la misma semilla en todas las iteraciones.
- `TOP_K=1`, `RONDAS=1`: búsqueda voraz, no óptimo global.
- Duración total de la sesión no es la que figura en el manifiesto (ver §4.3).

### 3.2 Criterio de selección

Cada combinación se evalúa sobre los pares y se resumen: medias de SSIM/PSNR contra fuentes y contra la media euclidiana, BRISQUE de la generada/euclid/fuentes, nitidez relativa y su error, fracción saturada, tiempo, memoria e iteraciones del solver.

- `SSIM_vs_fuentes`, `PSNR_vs_fuentes`: similitud de la imagen generada respecto de sus fuentes.
- `SSIM_vs_euclid`, `PSNR_vs_euclid`: distancia al promedio euclidiano (referencia).
- `BRISQUE_generada`: menor es mejor.
- `nitidez_rel = nitidez_gen / nitidez_fuentes`; `error_nitidez_rel = |log(nitidez_rel)|`. Penaliza tanto el desenfoque como el exceso de nitidez.

Score efectivo (normalización min-max **dentro de la etapa**, una vez aplicadas las restricciones):

```
score = mean_nm(+SSIM_vs_fuentes, +PSNR_vs_fuentes,
                -BRISQUE_generada, -error_nitidez_rel)
```

Cada métrica pesa 1 y se invierte su normalización cuando el signo es negativo; los pesos se renormalizan si falta alguna métrica. Solo compite una combinación si cumple simultáneamente:

| Restricción | Umbral |
|---|---:|
| `tasa_valido` | ≥ 0.90 |
| `tasa_convergio` | ≥ 0.50 |
| `cobertura_pares` | ≥ 0.75 |

Si ninguna cumple, se conserva la configuración anterior. El desempate prefiere la iteración evaluada antes (más cercana al valor por defecto); hay deduplicación por `hash_config`.

### 3.3 Algoritmo de búsqueda por etapas

1. Se evalúa primero el **baseline** (`config_defecto`, o la configuración indicada por `--partir-de`).
2. Para cada etapa en orden `2, 3, 4, 5, 6, 7, 8a, 8b` se expanden las combinaciones de esa etapa con `sklearn.model_selection.ParameterGrid`, se descartan las inválidas y se ordenan de menor a mayor número de cambios respecto del default.
3. Se evalúan contra los *survivors* de la etapa anterior (1 con `TOP_K=1`), se puntúan y se elige el mejor que cumpla las restricciones. La etapa siguiente hereda esa configuración; las posteriores siguen en default.
4. La etapa 4 tiene un único valor (`224`) y se marca como `parámetros fijos; sin búsqueda`.
5. Al terminar, `survivors[0]` es `mejor_config`.

### 3.4 Grillas

**Corrida 1 — `parametros_grid.py` (49 combinaciones previstas):** 6 (etapa 2) + 8 (3) + 1 (4) + 9 (5) + 4 (6) + 12 (7) + 3 (8a) + 6 (8b). Valores típicos: `thr {0.05,0.03,0.08}`, `dilatacion {3,5}`, `p_alto {99,98,99.5}`, `sigma {1,0.5,1.5,2}`, `variante {directa,invertida,gamma}`, `reg {0.003,0.001,0.01}`, `clahe_clip {2,1,3}`.

**Corrida 2 — `parametros_grid_v2.py` (97 combinaciones finales):** 12 + 24 + 1 + 18 + 4 + 18 + 8 + 12. El primer valor de cada lista es el mejor de la corrida 1, porque se usó `--partir-de results/gridsearch/verificacion_csv/mejores_parametros.json`. Novedades: `usar_tophat {False,True}`, `tophat_umbral {0.25,0.35}`, `metodo_inpaint {telea,ns}`, `p_alto` con 99.8, `sigma` hasta 3.0, `eps {1e-4,1e-3}`, `suavidad {0.08,0.15}`, `pesos {uniformes,aleatorios}`, `clahe_grid {8,4}`, `clahe_clip {1,0.5,1.5}` y cuatro valores de `reg`.

---

## 4. Ejecución real y cronología

### 4.1 Corridas

| Momento | Corrida | Plan | Resultado |
|---|---|---|---|
| 2026-11-20 23:58:05 | Corrida 1 `verificacion_csv` (AP, grilla v1) | 49 iteraciones | 49/49 `ok`, 9.23 min, puntaje de partida SSIM 0.4647 |
| 2026-11-21 00:34:50 | v2 AP, primera pasada | 105 iteraciones (8a con 16 combinaciones) | Interrumpida en 8a 11/16 (`sinkhorn_log`, `reg=0.005`); ~27.8 min de cómputo |
| 2026-11-21 00:44:16 | v2 AP reanudada | 97 iteraciones (`sinkhorn_log` eliminado) | 97/97 `ok`, manifiesto 0.08 min (solo el segmento final; 86 evaluaciones desde caché) |
| 2026-11-21 00:59:37 | v2 PA, primera pasada | 97 iteraciones | Corte abrupto en etapa 7 5/18; ~14.8 min de cómputo |
| 2026-11-21 01:05:55 | v2 PA reanudada | 97 iteraciones | 97/97 `ok`, manifiesto 5.78 min (65 evaluaciones desde caché en el segmento final) |

Los logs finales contienen los dos segmentos concatenados: el encabezado `PLAN DEL GRID SEARCH` aparece dos veces y las primeras líneas son idénticas a las de los respaldos parciales. No hay `Traceback`; la interrupción se infiere del corte y la reanudación.

### 4.2 Decisión sobre `sinkhorn_log`

La grilla v2 original incluía `metodo=sinkhorn_log` en 8 de las 16 combinaciones de 8a. Las dos evaluaciones conservadas en `archivo_corrida_v2_AP_parcial_20261121_004348/`:

| Configuración | Tiempo | Iteraciones del solver | SSIM vs fuentes |
|---|---:|---:|---:|
| `sinkhorn_log`, `reg=0.003` | 136.6 s (82.2 + 52.2 s) | 329 + 209 | 0.8908 |
| `sinkhorn_log`, `reg=0.001` | 408.7 s (249.1 + 156.2 s) | 989 + 619 | 0.8886 |
| `sinkhorn`, `reg=0.003` (referencia) | — | — | 0.8908 |

Convergía antes del límite, así que reducir `num_iter_max` no ayudaba, y no mejoraba el SSIM. Se eliminó de `parametros_grid_v2.py` para evitar 30–60 min extra por vista; la cota bajó de 105 a 97. El soporte en el pipeline sigue existiendo, solo se excluyó de la búsqueda.

### 4.3 Comandos ejecutados

No quedó una línea literal completa en los logs; se reconstruyen a partir de `argumentos` en los manifiestos y del parser de `gridsearch_preprocesamiento.py`:

```bash
# Corrida 1
python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --parametros parametros_grid \
  --salida results/gridsearch/verificacion_csv --n-imagenes 10 --num-grupos 2 --backend gpu

# Corrida 2 AP
python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --parametros parametros_grid_v2 \
  --salida results/gridsearch/corrida_v2_AP --vista AP --n-imagenes 10 --num-grupos 2 \
  --partir-de results/gridsearch/verificacion_csv/mejores_parametros.json --backend gpu

# Corrida 2 PA
python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --parametros parametros_grid_v2 \
  --salida results/gridsearch/corrida_v2_PA --vista PA --n-imagenes 10 --num-grupos 2 \
  --partir-de results/gridsearch/verificacion_csv/mejores_parametros.json --backend gpu
```

`top_k`, `rondas`, `etapas`, `dry_run`, `sin_brisque` y `limpiar_work` figuran en `null/false` en los manifiestos: los valores efectivos (1, 1, todas las etapas) vienen de los módulos de parámetros. Para reanudar basta repetir el mismo comando sin borrar `_cache_eval`.

### 4.4 Artefactos por corrida

```
csv_iteraciones/00_baseline/iter_001_*.csv
csv_iteraciones/ronda_1/paso_<etapa>/iter_NNN_<hash>.csv   # una fila por par
resumenes/resumen_ronda1_paso_<etapa>.csv                  # score + ranking + seleccionada
resumenes/resumen_global.csv                               # todas las iteraciones
resumenes/comparacion_baseline_vs_mejor.csv                # métricas antes/después + delta
mejores_parametros.json  comandos_mejor_config.txt
manifiesto.json  gridsearch.log  _cache_eval/  work/
```

Caché observada: 42 entradas en la corrida 1, 92 en AP final y 90 en PA final. Los archivos finales son byte-idénticos a los del respaldo `archivo_corridas_v2_final_20261121_010608/`.

---

## 5. Selección por etapa

Valores de `score` de las filas `seleccionada=True` en `resumenes/resumen_global.csv` (score normalizado por etapa; no comparable entre etapas).

### Corrida 1 (AP, grilla v1)

| Etapa | Iter. | Score | Configuración elegida |
|---|---:|---:|---|
| 2 | 2 | 0.987 | defaults: `thr=0.05`, `margin=0.01` |
| 3 | 13 | 0.739 | `dilatacion=5`, `umbral_sat=0.99` |
| 5 | 23 | 0.643 | `p_bajo=0.5`, `p_alto=99.5` |
| 6 | 28 | 0.978 | `sigma=2.0` |
| 7 | 34 | 0.796 | `variante=invertida`, `mascara=elipse` |
| 8a | 41 | 0.804 | defaults: `sinkhorn`, `reg=0.003`, `pesos=uniformes` |
| 8b | 46 | 0.750 | `clahe_clip=1.0`, `clahe_grid=8` |

### Corrida 2 AP (grilla v2)

| Etapa | Iter. | Score | Configuración elegida |
|---|---:|---:|---|
| 2 | 4 | 0.793 | `thr=0.08` |
| 3 | 36 | 0.810 | `dilatacion=7`, `metodo=ns`, `usar_tophat=True`, `tophat_umbral=0.35` |
| 5 | 41 | 0.713 | `p_alto=99.8` |
| 6 | 58 | 0.750 | `sigma=3.0` |
| 7 | 60 | 0.787 | sin cambios respecto de la corrida 1 |
| 8a | 82 | 0.904 | `pesos=aleatorios` (`sinkhorn`, `reg=0.003`) |
| 8b | 93 | 0.750 | `clahe_clip=0.5`, `clahe_grid=4` |

### Corrida 2 PA (grilla v2)

| Etapa | Iter. | Score | Configuración elegida |
|---|---:|---:|---|
| 2 | 2 | 0.500 | defaults: `thr=0.05` |
| 3 | 19 | 0.934 | `umbral_sat=0.995`, `usar_tophat=True` |
| 5 | 41 | 0.793 | `p_alto=99.8` |
| 6 | 58 | 0.673 | `sigma=3.0` |
| 7 | 72 | 0.820 | `eps=0.001`, `suavidad=0.15` |
| 8a | 83 | 0.822 | `pesos=aleatorios`, `reg=0.001` |
| 8b | 89 | 0.751 | `clahe_clip=0.5`, `clahe_grid=8` |

Todas las filas de `resumen_global.csv` tienen `estado_iteracion=ok`; las seleccionadas cumplen las tres restricciones con valores 1.0.

---

## 6. Hiperparámetros finales y efecto medido

La configuración completa y los cambios respecto del baseline están en `MEJORES_HIPERPARAMETROS.md`. Resumen de lo que cambió en la última ronda:

| Etapa | v2 AP | v2 PA | Baseline de la v2 |
|---|---|---|---|
| 2 | `thr=0.08` | `thr=0.05` | `thr=0.05` |
| 3 | `dilatacion=7`, `metodo=ns`, `tophat=True`, `tophat_umbral=0.35` | `umbral_sat=0.995`, `tophat=True` | `dilatacion=5`, `telea`, `tophat=False`, `umbral_sat=0.99` |
| 5 | `p_alto=99.8` | `p_alto=99.8` | `99.5` |
| 6 | `sigma=3.0` | `sigma=3.0` | `2.0` |
| 7 | sin cambios | `eps=1e-3`, `suavidad=0.15` | `eps=1e-4`, `suavidad=0.08` |
| 8a | `reg=0.003`, `pesos=aleatorios` | `reg=0.001`, `pesos=aleatorios` | `reg=0.003`, `uniformes` |
| 8b | `clahe_clip=0.5`, `clahe_grid=4` | `clahe_clip=0.5`, `clahe_grid=8` | `clip=1.0`, `grid=8` |

Comparación baseline → mejor (`resumenes/comparacion_baseline_vs_mejor.csv`):

| Corrida | SSIM vs fuentes | PSNR vs fuentes | BRISQUE gen. | error nitidez | Tiempo | Iteraciones |
|---|---:|---:|---:|---:|---:|---:|
| Corrida 1 (AP) | 0.465 → 0.861 | 15.21 → 23.84 | 64.85 → 76.00 | 0.575 → 0.085 | 4.57 → 3.63 s | 369 → 274 |
| v2 AP | 0.861 → 0.920 | 23.84 → 25.94 | 76.00 → 83.91 | 0.085 → 0.008 | 3.32 → 3.47 s | 274 → 269 |
| v2 PA | 0.679 → 0.779 | 18.78 → 21.69 | 67.86 → 47.61 | 0.275 → 1.087 | 3.85 → 13.33 s | 319 → 1064 |

Lectura: AP gana fidelidad y nitidez, con BRISQUE más alto (las fuentes también lo están: 68.8 → 82.1). PA baja BRISQUE de verdad pero queda con nitidez 2.97× y casi 4× el tiempo; es la mejor según la fórmula, no necesariamente la más conveniente para producción.

---

## 7. Aplicación de la configuración al dataset completo

`run_all.py --desde-gridsearch <carpeta>` lee `mejores_parametros.json` (o el JSON directamente), mapea cada clave de etapa a los argumentos de los scripts mediante `MAPEO_GRIDSEARCH` y usa esos valores como **defaults**; cualquier flag explícito en la línea de comandos gana. También toma `vista` del JSON, y `semilla`/`num_grupos_eval` del manifiesto hermano. La variante de la etapa 7 se fija por separado (`defaults["variantes"]`).

```bash
python src/preprocessing/run_all.py --desde-gridsearch results/gridsearch/corrida_v2_AP
python src/preprocessing/run_all.py --desde-gridsearch results/gridsearch/corrida_v2_PA
```

- `run_all.py` ejecuta los pasos 2–7 en subprocess con `cwd=E:\Tesis` y escribe `run_all.log` + `run_all_manifest.json`. El paso 8 no se ejecuta salvo `--hasta 8`.
- Para el paso 8 se usa `baricentro_pipeline/run_con_parametros.py`, que fija en memoria `STOP_THR`, `NUM_ITER_MAX`, `STAB_THR`, `PERCENTIL_ESCALA`, `CLAHE_CLIP`, `CLAHE_GRID` y `REG_RESOLUCION_REFERENCIA` antes de delegar en `main.py`. Esto evita tener que editar `config.py` a mano, como sugieren los `comandos_mejor_config.txt` generados por el buscador.
- Salidas del paso 8: `imagenes_generadas/`, `baricentros_npy/`, `results.csv`, `sinteticas.csv`, muestras PNG y `registro_generacion.{json,md}`.

---

## 8. Reproducibilidad, respaldos y límites

**Respaldos conservados:**

| Carpeta | Contenido |
|---|---|
| `archivo_csv_verificacion_csv_20261120_235824/` | 49 CSV de iteración + 42 cachés + resúmenes de la corrida 1 |
| `archivo_corrida_v2_AP_parcial_20261121_004348/` | 87 CSV parciales (incluye las 2 evaluaciones de `sinkhorn_log`), resúmenes hasta etapa 7 y log original |
| `archivo_corridas_v2_final_20261121_010608/` | Copias finales de AP y PA: CSV, cachés, resúmenes, JSON, logs, grilla v2 y logs de terminal |

**Limitaciones que condicionan el resultado:**

1. El ajuste se hizo con **10 imágenes**, no con el dataset completo; sirve para elegir parámetros, no para reportar rendimiento final.
2. No hay `particion.csv`: si había imágenes de prueba en la carpeta, se usaron para ajustar.
3. `TOP_K=1` y una sola ronda → óptimo local por etapas, no global.
4. Las duraciones de los manifiestos (0.08 y 5.78 min) corresponden solo al segmento reanudado; las sesiones completas incluyeron ~27.8 min (AP) y ~14.8 min (PA) previos al corte.
5. Las métricas son a 224×224; no comparables con corridas a 64×64. Las vistas AP y PA tienen imágenes y escalas distintas: comparar cada una contra su propio baseline.
6. La mejor PA empeora el error de nitidez y el costo; conviene validarla antes de adoptarla en producción.
7. No borrar `_cache_eval/` si se quiere repetir o reanudar una corrida.

**Mapa rápido de evidencia:** `INDICE_RESULTADOS.md` (índice y protocolo), `MEJORES_HIPERPARAMETROS.md` (configuración final), `manifiesto.json` (argumentos reales), `gridsearch.log` / `gridsearch_terminal.log` (cronología y selección por etapa), `resumenes/resumen_global.csv` (score y selección), `resumenes/comparacion_baseline_vs_mejor.csv` (efecto), `comandos_mejor_config.txt` (reproducción por etapa).
