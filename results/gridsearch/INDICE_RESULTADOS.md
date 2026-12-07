# Índice de resultados del grid search de preprocesamiento

Todas las rutas son relativas a `E:\Tesis`. Este archivo explica **dónde está cada cosa** y **qué significa**.

## Protocolo común de las corridas

- Entrada: `data/processed/Final_preprocessed/step_1/Neumonia/<AP|PA>` (el grid search agrega la vista).
- Muestra: 10 imágenes, semilla 42, 2 pares de imágenes por iteración (`--n-imagenes 10 --num-grupos 2`).
- Resolución: 224×224 (fija; las métricas no son comparables con corridas a 64×64).
- Backend GPU, BRISQUE activo.
- Criterio de puntaje: `+SSIM_vs_fuentes +PSNR_vs_fuentes -BRISQUE_generada -error_nitidez_rel`,
  con restricciones de tasa de válidos ≥ 0.90, convergencia ≥ 0.50 y cobertura de pares ≥ 0.75.
- Búsqueda por etapas: cada etapa se optimiza con las siguientes en su valor por defecto (o en el ya optimizado), `TOP_K=1`, 1 ronda.

> **Histórico:** cuando se ejecutaron las corridas v1/v2 no existía `data/processed/particion.csv`;
> la muestra se tomó de todas las imágenes de la carpeta y pudo incluir prueba.
> Hoy `particion.csv` sí existe y el grid search falla si no está: filtra
> `particion == 'train'` y `val_reservada == False`. Esas corridas antiguas no se
> rehicieron; sus CSV se reevaluaron con el criterio corregido en `reevaluacion_v2/`.

## Corridas v3 por sesiones (plan de `plan_gridsearch_sinkhorn_por_sesiones.md`)

- `reevaluacion_v2/`: puntaje recalculado sobre los CSV de v2, sin GPU.
- `cribado_v3_AP` / `cribado_v3_PA`: 21 imágenes, 3 pares, 1 semilla, `TOP_K=3`,
  `stop_thr=1e-3` y variante `estandar`; 124 iteraciones de cota por vista.
- `finalistas_v3_AP` / `finalistas_v3_PA`: 6 combinaciones de 8a (3 `reg` × 2 variantes),
  2 semillas, `TOP_K=None`, tolerancia normal.
- `corrida_v3_AP` / `corrida_v3_PA`: confirmación con 45 imágenes, 6 pares,
  3 semillas, `TOP_K=2`, 2 rondas solo en sigma y `reg`; 101 iteraciones de cota.
- `corrida_v3_*_64`: reajuste de 8a/8b a 64×64 sobre la configuración ganadora.

Órdenes, estado y reglas de caché: `bitacora_sesiones.md`.

### Reevaluación corregida de la v3

El bug de índices de grupos (ver `CORRECCION_GRUPOS_V3.md`) contaminó el score de la v3.
Se reevaluaron los finalistas con pares correctos, caché nueva, 3 semillas y 18 pares por
configuración. El ganador cambió en AP 224 (cfg 0 → cfg 6) y en AP 64 (cfg 0 → cfg 1);
PA 224 y PA 64 conservaron el cfg 0.

| Carpeta | Corrida reevaluada | Configs | Ganador corregido |
|---|---|---:|---:|
| `reevaluacion_v3_AP_finalistas/` | `corrida_v3_AP` | 10 | cfg 6 |
| `reevaluacion_v3_PA_finalistas/` | `corrida_v3_PA` | 13 | cfg 0 |
| `reevaluacion_v3_AP_64_finalistas/` | `corrida_v3_AP_64` | 4 | cfg 1 |
| `reevaluacion_v3_PA_64_finalistas/` | `corrida_v3_PA_64` | 3 | cfg 0 |

Cada carpeta contiene `configs.json`, `resumen_configs.csv`, `pares_corregidos.csv`,
`informe.md` y un `work/` propio (la caché viciada no se reutilizó). Log de ejecución:
`reevaluar_finalistas.log`.

Resultados finales consolidados: `MEJORES_HIPERPARAMETROS.md` (incluye v3 corregida y v2).
Material del paso 5: `results/inspeccion_visual/`.

---

## Corridas y respaldos

| Carpeta | Qué es | CSV de iteración | Resúmenes | Caché |
|---|---|---:|---:|---:|
| `results/gridsearch/verificacion_csv/` | **Corrida 1 (verificación)**. Grilla original, 49 iteraciones, 9.23 min. No fue sobreescrita. | 49 | 9 | 42 |
| `results/gridsearch/archivo_csv_verificacion_csv_20261120_235824/` | Respaldo de los 249 CSV de la corrida 1 (CSV por iteración + caché + resúmenes). | 49 | 9 | 42 |
| `results/gridsearch/corrida_v2_AP/` | **Corrida 2, vista AP**. Grilla v2 sin `sinkhorn_log`, partiendo del mejor de la corrida 1. 97 iteraciones. | 97 | 9 | 92 |
| `results/gridsearch/archivo_corrida_v2_AP_parcial_20261121_004348/` | Respaldo de la corrida AP interrumpida: 87 CSV parciales (incluye las 2 evaluaciones de `sinkhorn_log`), resúmenes hasta paso 7 y log original. | 87 | 5 | — |
| `results/gridsearch/corrida_v2_PA/` | **Corrida 2, vista PA**. Misma grilla v2, mismo punto de partida. 97 iteraciones, todas `ok`, 5.78 min. | 97 | 9 | 90 |
| `results/gridsearch/archivo_corridas_v2_final_20261121_010608/` | Respaldo **final** de ambas corridas v2 (AP y PA): CSV por iteración, caché, resúmenes, JSON, logs y la grilla usada. | 97 + 97 | 9 + 9 | 92 + 90 |

La corrida AP se reanudó desde caché después de quitar `sinkhorn_log` de la grilla, por lo que terminó en 0.08 min. PA partió sin caché y tardó 5.78 min.

---

## Qué contiene cada archivo

Dentro de cada carpeta de corrida:

- **`csv_iteraciones/00_baseline/iter_001_*.csv`**: iteración con la configuración de partida.
- **`csv_iteraciones/ronda_1/paso_<etapa>/iter_NNN_<hash>.csv`**: **un CSV por combinación evaluada**.
  Cada fila es un par de imágenes/baricentro y contiene:
  - metadatos: `iter_id`, `ronda`, `etapa`, `hash_config`, `estado_iteracion`, `csv`;
  - métricas: `SSIM_vs_fuentes`, `PSNR_vs_fuentes`, `BRISQUE_generada`, `nitidez_rel`, `n_pares_eval`, `n_pares_esperados`, tasas de válido/convergencia;
  - costo: `iteraciones`, `tiempo_s`, `convergio`, `segundos_iteracion`;
  - parámetros: `p2_thr`, `p3_dilatacion`, …, `p8b_clahe_clip` (columnas `p<etapa>_<parámetro>`).
- **`resumenes/resumen_ronda1_paso_<etapa>.csv`**: una fila por iteración de esa etapa, con `score`, `ranking` y `seleccionada`.
- **`resumenes/resumen_global.csv`**: todas las iteraciones de todas las etapas.
- **`resumenes/comparacion_baseline_vs_mejor.csv`**: métricas baseline vs mejor configuración y su delta.
- **`_cache_eval/<hash>.csv`**: evaluaciones ya calculadas, claveadas por hash de muestra + configuración.
  **No borrar si se quiere reanudar** una corrida: basta repetir el mismo comando.
- **`work/`**: imágenes intermedias por paso y baricentros; se puede eliminar con `--limpiar-work`.
- **`mejores_parametros.json`**: `mejor_config` (etapa por etapa), `config_baseline`, métricas del mejor y del baseline, y criterio usado. Es lo que consume `run_all.py --desde-gridsearch`.
- **`comandos_mejor_config.txt`**: comandos para reproducir la mejor configuración sobre todo el dataset.
- **`manifiesto.json`**: fecha, duración, número de iteraciones, backend, semilla, imágenes usadas y argumentos de la línea de comandos.
- **`gridsearch.log`**: log completo con el detalle de cada combinación y su puntaje.

---

## Mejores configuraciones

### Corrida 1 — `verificacion_csv/mejores_parametros.json` (AP)

| Etapa | Mejor |
|---|---|
| 2 | valores por defecto (`thr=0.05`, `margin=0.01`) |
| 3 | `dilatacion=5`, `umbral_sat=0.99` |
| 4 | `tamano=224` |
| 5 | `p_bajo=0.5`, `p_alto=99.5` |
| 6 | `sigma=2.0` |
| 7 | `variante=invertida`, `mascara=elipse`, `eps=1e-4` |
| 8a | `metodo=sinkhorn`, `reg=0.003`, `pesos=uniformes` |
| 8b | `clahe_clip=1.0`, `clahe_grid=8`, `escala_salida=suma_pre` |

### Corrida 2 AP — `corrida_v2_AP/mejores_parametros.json`

| Etapa | Mejor |
|---|---|
| 2 | `thr=0.08` (el valor anterior, `0.05`, quedó segundo) |
| 3 | `dilatacion=7`, `metodo=ns`, `usar_tophat=True`, `tophat_umbral=0.35`, `umbral_sat=0.99` |
| 4 | `tamano=224` |
| 5 | `p_bajo=0.5`, `p_alto=99.8` |
| 6 | `sigma=3.0` |
| 7 | igual que la corrida 1 (`invertida`, `elipse`, `eps=1e-4`) |
| 8a | `metodo=sinkhorn`, `reg=0.003`, `pesos=aleatorios` |
| 8b | `clahe_clip=0.5`, `clahe_grid=4`, `escala_salida=suma_pre` |

### Corrida 2 PA — `corrida_v2_PA/mejores_parametros.json`

| Etapa | Mejor |
|---|---|
| 2 | valores por defecto (`thr=0.05`, `margin=0.01`) |
| 3 | `umbral_sat=0.995`, `usar_tophat=True` (sin dilatación ni método cambiados) |
| 4 | `tamano=224` |
| 5 | `p_bajo=0.5`, `p_alto=99.8` |
| 6 | `sigma=3.0` |
| 7 | `variante=invertida`, `mascara=elipse`, `eps=1e-3`, `suavidad=0.15` |
| 8a | `metodo=sinkhorn`, `reg=0.001`, `pesos=aleatorios` |
| 8b | `clahe_clip=0.5`, `clahe_grid=8`, `escala_salida=suma_pre` |

Métricas del mejor PA: SSIM vs fuentes 0.779, PSNR 21.69, BRISQUE 47.61, nitidez relativa 2.97.

Los CSV de la corrida 1 siguen intactos; la v2 no los tocó porque usa `--salida` distinta.

---

## Sobre `sinkhorn_log`

La grilla v2 original incluía `metodo=sinkhorn_log` (8 de las 16 combinaciones del paso 8a). Se midió:

- `reg=0.003`: 136.6 s (82.2 s en caché, 329 iteraciones, convergió).
- `reg=0.001`: 408.7 s (249.1 s en caché, 989 iteraciones, convergió).

Convergía antes del límite, así que bajar `num_iter_max` no ayudaba. No mejoró el SSIM
(0.8908 vs 0.8908 de `sinkhorn`; con `reg=0.001` bajó a 0.8886), así que se quitó del archivo
`src/preprocessing/gridsearch/parametros_grid_v2.py` para evitar ~30-60 min extra entre AP y PA.
Ambas evaluaciones quedan conservadas en el respaldo parcial de AP.

---

## Cómo aplicar un resultado

```bash
python src/preprocessing/run_all.py --desde-gridsearch results/gridsearch/corrida_v2_AP
python src/preprocessing/run_all.py --desde-gridsearch results/gridsearch/corrida_v2_PA
```

El wrapper del paso 8 permite fijar además los valores que antes solo se editaban en `config.py`:

```bash
python src/preprocessing/baricentro_pipeline/run_con_parametros.py --help
```
