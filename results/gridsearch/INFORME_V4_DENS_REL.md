# Informe v4 — repetición de 8a/8b con densidad de bordes y muestra por edad

**Fecha:** 2026-12-05
**Continúa:** Paso 2 del plan (`REPUNTUACION_V4.md`) y la inspección visual del Paso 4.
**Objetivo:** repetir solo las etapas 8a/8b usando `dens_rel` como criterio principal,
con una muestra restringida a `Lung Opacity`, pares del mismo rango de edad y vistas
separadas. Las etapas 2-7 quedan congeladas en la configuración ganadora corregida v3.

---

## 1. Qué se cambió

### 1.1 Muestra (solo neumonía, misma edad por par, vista separada)

`preparar_muestra` acepta ahora `MUESTRA_POR_EDAD` (en `parametros_grid_v4.py`):

- Solo `class == "Lung Opacity"`.
- Solo `train` con `val_reservada == False` (sin cambios).
- Cada par se forma **dentro del mismo `intervalo_edad`** (`0-19`, `20-39`, `40-59`, `60+`).
- La vista sigue separada: cada corrida usa `--vista AP` o `--vista PA`.
- La muestra se reparte en partes iguales entre los cuatro rangos (mínimo 2 imágenes por rango).

Configuración usada: **32 imágenes** (8 por rango de edad), **12 pares por iteración**
(round-robin entre rangos), **2 semillas** (42, 43). Verificación sobre las 1.104 filas
de pares evaluadas: **0 pares con rangos de edad distintos**.

### 1.2 `dens_rel` dentro del grid search

En `calidad_grid.evaluar_posproceso` se calcula, para cada par y con el mismo detector
(`sigma=1.0`, `k_alto=0.30`, `k_bajo=0.15`, Canny relativo, máscara elíptica):

- `dens_rel_generada` (baricentro),
- `dens_rel_euclid` (promedio euclidiano),
- `dens_ref`, `delta_dens_rel_vs_euclid` y `error_dens_rel = |dens_rel_generada - 1|`.

`error_dens_rel` entra al puntaje; las columnas quedan en los CSV por iteración y en
los resúmenes. Esto corrige la limitación explícita de `REPUNTUACION_V4.md`, donde
`dens_rel` era solo una señal agregada por vista/resolución.

### 1.3 Puntaje

`parametros_grid_v4.py` define:

| Métrica | Signo | Peso |
|:---|:---:|---:|
| `error_dens_rel` | −1 | **0.50** |
| `error_nitidez_rel` | −1 | 0.20 |
| `SSIM_vs_fuentes` | +1 | 0.10 |
| `PSNR_vs_fuentes` | +1 | 0.05 |
| `BRISQUE_generada` | −1 | 0.00 (descriptivo) |

### 1.4 Corrección del desempate entre semillas

El runner comparaba la desviación entre semillas de cada métrica **en sus unidades
crudas** (p. ej. una std de PSNR ≈ 1.4) contra un `score` en 0–1. Eso declaraba empate
casi siempre y, al preferir la opción más barata, podía devolver la configuración
cacheada (en PA elegía `reg=0.005`, el valor de partida). Ahora cada std se normaliza
por el rango de su métrica en la etapa y se pondera igual que en el score, de modo que
el umbral queda en unidades de score. Con el arreglo, PA selecciona `reg=0.003`.

---

## 2. Búsqueda

- **8a:** `reg ∈ {0.005, 0.003, 0.002, 0.001}`, `variante_bary=debiased`,
  `metodo=sinkhorn`, `pesos=aleatorios` en `[0.2, 0.8]`, `stop_thr=1e-4`.
- **8b:** `clahe_clip ∈ {0.5, 1.0, 1.5}` × `clahe_grid ∈ {4, 8}`, `escala_salida=suma_pre`.
- Etapas 2-7 congeladas con `--partir-de results/gridsearch/v4_partida/<VISTA>.json`
  (AP: cfg 6; PA: cfg 0). `TOP_K=2`, 1 ronda, 17 iteraciones por vista.

## 3. Resultados 8a

### AP

| iter | `reg` | cumple | score | cobertura | `dens_rel` | `error_dens_rel` | `nitidez_rel` | tiempo (s) |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.005 | sí | 0.011 | 1.000 | 0.797 | 0.203 | 0.934 | 1.65 |
| 3 | 0.003 | sí | 0.525 | 0.958 | 0.847 | 0.153 | 0.954 | 2.72 |
| **4** | **0.002** | **sí** | **0.795** | **0.917** | **0.922** | **0.083** | **1.009** | **4.02** |
| 5 | 0.001 | sí | 0.765 | 0.750 | 1.040 | 0.054 | 1.069 | 8.07 |

### PA

| iter | `reg` | cumple | score | cobertura | `dens_rel` | `error_dens_rel` | `nitidez_rel` | tiempo (s) |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.005 | sí | 0.332 | 1.000 | 0.804 | 0.229 | 0.947 | 2.08 |
| **3** | **0.003** | **sí** | **0.945** | **0.917** | **0.908** | **0.116** | **1.043** | **3.38** |
| 4 | 0.002 | sí | 0.538 | 0.875 | 1.071 | 0.137 | 1.156 | 5.07 |
| 5 | 0.001 | no | — | 0.250 | 1.279 | 0.279 | 1.309 | 9.08 |

**Lectura:** en ambas vistas bajar `reg` aumenta `dens_rel` hacia 1. En AP el óptimo
está en `0.002`; en PA en `0.003` (con `0.002` ya se pasa de 1 y sube la nitidez a 1.16;
`0.001` directamente no cubre los pares).

## 4. Resultados 8b (mejores con `cumple`)

### AP (padre `reg=0.002`)

| `clahe_clip` | `clahe_grid` | score | cobertura | `dens_rel` | `error_dens_rel` | `nitidez_rel` |
|---:|---:|---:|---:|---:|---:|---:|
| **1.5** | **4** | **0.820** | **0.917** | **0.962** | **0.053** | **1.003** |
| 1.0 | 4 | 0.641 | 0.833 | 0.945 | 0.067 | 1.011 |
| 0.5 | 4 | 0.557 | 0.792 | 0.933 | 0.077 | 1.022 |
| 1.5 | 8 | 0.480 | 0.958 | 0.933 | 0.073 | 1.004 |

### PA (padre `reg=0.003`)

| `clahe_clip` | `clahe_grid` | score | cobertura | `dens_rel` | `error_dens_rel` | `nitidez_rel` |
|---:|---:|---:|---:|---:|---:|---:|
| **0.5** | **4** | **0.694** | **0.917** | **0.908** | **0.116** | **1.043** |
| 0.5 | 8 | 0.556 | 0.917 | 0.917 | 0.127 | 1.029 |
| 1.0 | 4 | 0.363 | 0.958 | 0.878 | 0.135 | 1.062 |

(En PA, `reg=0.002` + `clip=1.5` daba `dens_rel=1.024` con score 0.684, apenas por
debajo del ganador y con mayor costo; el desempate prefiere la opción más barata.)

## 5. Configuración seleccionada y comparación con la vigente

| Vista | `reg` | `clahe_clip` | `clahe_grid` | `dens_rel_gen` | `error_dens_rel` | `nitidez_rel` | SSIM | PSNR |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AP** | 0.003 → **0.002** | 1.0 → **1.5** | 8 → **4** | 0.850 → **0.958** | 0.150 → **0.056** | 0.942 → **0.986** | 0.854 → 0.859 | 23.00 → 23.26 |
| **PA** | 0.005 → **0.003** | 0.5 → **0.5** | 4 → **4** | 0.798 → **0.932** | 0.202 → **0.112** | 0.962 → **1.070** | 0.776 → 0.770 | 19.52 → 19.61 |

Los valores por defecto son la configuración vigente (partida); `mejor` es la
seleccionada por v4. Las etapas 2-7 no cambian.

**Costo:** el baricentro pasa de 2.73 s a 4.02 s en AP y de 2.14 s a 3.51 s en PA
(media por par, 224×224, GTX 1650). Es el precio de un `reg` menor; el tiempo del
grid search completo fue de ~8 min (AP) y ~10 min (PA) con caché entre configuraciones.

## 6. Lectura y límites

- La nueva métrica **sí cambia la decisión**: en ambas vistas el ganador baja `reg`,
  sube `dens_rel` y mejora `error_nitidez_rel` (AP) sin sacrificar SSIM/PSNR.
- En PA `dens_rel` sigue por debajo de 1 (0.932): el baricentro aún es algo más suave
  que las fuentes. El óptimo parece estar entre `reg=0.002` y `0.003`; una malla más
  fina (p. ej. `0.0025`) queda como refinamiento opcional.
- `SSIM_vs_fuentes` baja levemente en PA (−0.005), coherente con haberlo degradado a
  métrica descriptiva.
- La muestra es chica (32 imágenes, 12 pares, 2 semillas) y la malla de `reg` es gruesa:
  los valores deben leerse como **adaptación**, no como óptimo fino. `dens_rel` es
  descriptiva y no sustituye la inspección ciega ni el desempeño del clasificador.
- El arreglo del desempate cambia la regla de selección respecto de v3; se documenta
  explícitamente porque afecta la comparabilidad con corridas anteriores.

## 7. Cómo reproducir

```bash
python scripts/preparar_partida_v4.py

python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
  --parametros parametros_grid_v4 --vista AP --etapas 8a 8b \
  --partir-de results/gridsearch/v4_partida/AP.json \
  --salida results/gridsearch/v4_AP

python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
  --parametros parametros_grid_v4 --vista PA --etapas 8a 8b \
  --partir-de results/gridsearch/v4_partida/PA.json \
  --salida results/gridsearch/v4_PA
```

## 8. Artefactos

- `src/preprocessing/gridsearch/parametros_grid_v4.py`
- `src/preprocessing/gridsearch/calidad_grid.py` (métrica + pares por edad)
- `src/preprocessing/gridsearch/gridsearch_preprocesamiento.py` (muestra por edad + desempate)
- `src/preprocessing/gridsearch/metricas_extra.py` (sin cambios)
- `scripts/preparar_partida_v4.py`
- `results/gridsearch/v4_partida/{AP,PA}.json`
- `results/gridsearch/v4_AP/`, `results/gridsearch/v4_PA/`
  - `mejores_parametros.json`, `manifiesto.json`
  - `resumenes/resumen_global.csv`, `resumen_ronda1_paso_8a.csv`, `resumen_ronda1_paso_8b.csv`, `comparacion_baseline_vs_mejor.csv`
  - `csv_iteraciones/` (una fila por par, con `grupo_edad` y `dens_rel_*`)
- `results/gridsearch/v4_piloto_AP/` (prueba con 16 imágenes y 2 `reg`)
