# Corrección del índice de grupos en el grid search v3

Fecha: 2026-11-29.

## Hallazgo

`io_utils.crear_grupos_por_clase()` numeraba los pares desde `0` **dentro de cada clase**.
`calidad_grid.generar_baricentros()` guarda cada baricentro como `g<idx:04d>.npy`, sin
incluir la clase en el nombre. Con 3 clases y 6 pares por clase:

- `costos.csv` tenía 18 filas (correctas),
- pero solo se escribían 6 archivos `.npy`: el último grupo de cada índice pertenecía
  a `Normal` y sobrescribía a `Lung Opacity` y `No Lung Opacity / Not Normal`,
- `evaluar_posproceso()` leía el `.npy` por `grupo_idx`, sin distinguir la clase.

Evidencia: `results/gridsearch/corrida_v3_AP/work/step_8a/022551850a/` tiene 18 filas
en `costos.csv`, 6 valores únicos de `grupo_idx` y 6 archivos `.npy`.

Consecuencia: 12 de 18 pares (67%) se evaluaron con el baricentro de otra clase.
El `score` de la v3 y las métricas por clase quedaron contaminados.

## Corrección aplicada

1. `src/preprocessing/baricentro_pipeline/io_utils.py`: `idx` ahora es único entre
   todas las clases (`idx_global`).
2. `src/preprocessing/gridsearch/calidad_grid.py`: una caché con `grupo_idx` repetido
   se detecta y se recalcula, en lugar de reutilizarse.
3. `src/preprocessing/gridsearch/gridsearch_preprocesamiento.py`: la cobertura de pares
   se calcula sobre `num_grupos_eval × n_clases` (18), no sobre 6.

El pipeline de producción (`baricentro_pipeline/main.py`) no tenía esta colisión porque
sus nombres de salida incluyen el slug de la clase.

## Reevaluación

`src/validation/reevaluar_finalistas_v3.py` vuelve a calcular los pares de los
finalistas de las cuatro corridas v3 (AP/PA a 224 y 64) usando los `step_7` ya
existentes y una caché de baricentros nueva. Resultados en:

- `results/gridsearch/reevaluacion_v3_AP_finalistas/`
- `results/gridsearch/reevaluacion_v3_PA_finalistas/`
- `results/gridsearch/reevaluacion_v3_AP_64_finalistas/`
- `results/gridsearch/reevaluacion_v3_PA_64_finalistas/`

No se rehicieron las 357 iteraciones completas de cada corrida: se evaluaron la
ganadora, la baseline y los sobrevivientes de la última ronda de cada etapa.

Además se corrigió `cfg_desde_fila()` en el script de reevaluación: las columnas ausentes
o con NaN de la grilla (`2.size`, `8a.stab_thr`, etc.) ahora toman el valor por defecto en
vez de omitirse. Sin eso, el hash de la configuración no coincidía con el `step_7` de la v3
y la reevaluación se detenía en la configuración 2 de AP.

### Resultado de la reevaluación

| Corrida | Ganador v3 | Ganador corregido | ΔSSIM corregido |
|---|---:|---:|---:|
| AP 224 | cfg 0 | cfg 6 | −0.0344 |
| PA 224 | cfg 0 | cfg 0 | −0.0714 |
| AP 64 | cfg 0 | cfg 1 | −0.0624 |
| PA 64 | cfg 0 | cfg 0 | −0.0649 |

Las cuatro ganadoras cumplen las restricciones de válidos, convergencia y cobertura, pero
el ΔSSIM frente al promedio euclidiano sigue siendo negativo. Por eso el paso 5
(`results/inspeccion_visual/`) queda pendiente de revisión humana con criterio clínico.
