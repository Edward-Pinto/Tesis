# Informe de generación de baricentros

**Proyecto:** Tesis RSNA — generación de imágenes sintéticas de tórax mediante baricentros de Wasserstein
**Fecha del informe:** 2026-12-07
**Alcance:** manifiestos de pares v2 y v3, grid search de preprocesamiento (v3 y v4), configuración final de producción y lote sintético `lotes_v3_v4`.

---

## Resumen ejecutivo

- Se construyeron dos manifiestos de pares de imágenes de neumonía (`Lung Opacity`), siempre con la **misma vista** (AP o PA) y el **mismo rango de edad** dentro de cada par: **v2 con 1.000 pares** y **v3 con 5.000 pares** (5 pares por imagen elegible).
- El grid search v3 dejó como ganadoras la **cfg 6 para AP** y la **cfg 0 para PA** a 224×224. La corrida **v4** repitió únicamente las etapas **8a/8b** (baricentro y posprocesado) usando **solo neumonía**, **AP y PA separadas** y **pares del mismo rango de edad**; las etapas 2–7 se congelaron en la partida v3.
- v4 seleccionó, con `dens_rel` (densidad de bordes relativa) como criterio principal:
  - **AP:** `reg = 0.002`, CLAHE `1.5 / 4`.
  - **PA:** `reg = 0.003`, CLAHE `0.5 / 4`.
- Con esa configuración se generó el lote **`lotes_v3_v4`**: **5.000 baricentros** (3.905 AP + 1.095 PA), **0 errores**, en ~5 h 37 min. Las 5.000 imágenes son 224×224 y quedaron acompañadas por sus baricentros crudos `.npy`.
- El lote se generó con **baricentro de Wasserstein *debiased*** (`ot.bregman.convolutional_barycenter2d_debiased`), pesos aleatorios por par en [0.2, 0.8] y postproceso `suma_pre` + CLAHE v4. **No** se usó promedio euclidiano ni baricentro estándar.

---

## 1. Contexto y pipeline

El pipeline transforma radiografías del dataset RSNA en **distribuciones de masa** y calcula, para cada par, un **baricentro de Wasserstein** que se interpreta como una imagen sintética new. El flujo tiene ocho etapas:

| Etapa | Script | Función |
|:---:|:---|:---|
| 1 | entrada | Radiografías de neumonía por vista (`Neumonia/AP`, `Neumonia/PA`) |
| 2 | `crop_square.py` | Recorte de borde negro y reencuadre cuadrado |
| 3 | `inpainting_marcadores.py` | Eliminación de marcadores, letras y electrodos |
| 4 | `reescalado_224.py` | Reescalado a 224×224 (o 64×64 en la exploración secundaria) |
| 5 | `normalizacion_percentiles.py` | Normalización robusta por percentiles |
| 6 | `suavizado_gaussiano.py` | Suavizado gaussiano |
| 7 | `masa_normalizacion.py` | Conversión a distribución de masa que suma 1 |
| 8a | `baricentro_pipeline/` | Baricentro de Wasserstein del par |
| 8b | `postproceso.py` | Masa → intensidad (`suma_pre`) + CLAHE |

### 1.1. Tres formas de combinar dos imágenes

| Técnica | Definición | Uso en el proyecto |
|:---|:---|:---|
| **Promedio euclidiano** | Media ponderada píxel a píxel de las dos fuentes | Solo como **referencia de comparación** en el grid search |
| **Baricentro estándar** | `ot.bregman.convolutional_barycenter2d`; minimiza el costo regularizado | Explorado en v5 para PA; no seleccionado |
| **Baricentro *debiased*** | `ot.bregman.convolutional_barycenter2d_debiased`; minimiza la suma ponderada de divergencias de Sinkhorn y corrige el sesgo de la regularización | **Técnica usada** en v3, v4 y en el lote final |

El baricentro *debiased* produce imágenes menos desenfocadas que el estándar, a costa de más tiempo de cómputo.

---

## 2. Datos y partición

Fuente: `data/processed/particion.csv` (nivel paciente) y `data/processed/edades_pacientes.csv` (nivel paciente–vista).

### 2.1. Partición por clase

| Partición | Lung Opacity | No Lung Opacity / Not Normal | Normal |
|:---|---:|---:|---:|
| train | 4.208 | 8.275 | 6.196 |
| test | 1.804 | 3.546 | 2.655 |

Los manifiestos y el grid search usan **solo `train` con `val_reservada == False`**. El test nunca se usa para construir pares ni para elegir hiperparámetros.

### 2.2. Base elegible para pares (solo neumonía, paso 7 disponible)

| Concepto | AP | PA | Total |
|:---|---:|---:|---:|
| Imágenes elegibles | 2.780 | 797 | **3.577** |
| Rango 0–19 | — | — | 281 |
| Rango 20–39 | — | — | 995 |
| Rango 40–59 | — | — | 1.499 |
| Rango 60+ | — | — | 802 |

Los cuatro rangos de edad son `0-19`, `20-39`, `40-59` y `60+`. La diferencia entre 4.208 pacientes de neumonía en train y 3.577 imágenes elegibles se explica porque un paciente puede aportar una o dos vistas (AP/PA) y porque se exige que exista la distribución del paso 7.

---

## 3. Manifiestos de pares

### 3.1. Reglas comunes (v2 y v3)

1. Solo clase **`Lung Opacity`** (neumonía).
2. **Misma vista** (AP o PA) dentro de cada par.
3. **Mismo rango de edad** dentro de cada par.
4. Solo `train` con `val_reservada == False`.
5. Pesos en **[0.2, 0.8]**; la suma de los dos pesos es exactamente 1.
6. **Pares únicos**: no se repite el mismo par de imágenes.
7. **Niveles anidados** por `rango_clase`: 100 → 500 → 1.000 imágenes elegibles (los pares de un nivel se acumulan sobre los anteriores).
8. Emparejamiento por **vecino más cercano en embeddings AlexNet** (coseno) dentro de cada celda vista × edad.
9. La similitud de fuentes se mide con **SSIM entre las distribuciones `.npy`** de las dos imágenes del par.

El experimento control genera, además, **30 pares por similitud y 30 al azar** por celda, para verificar que el emparejamiento por embeddings no es equivalente al azar.

### 3.2. Manifiesto v2

- **1.000 pares** en total.
- **770 imágenes** usadas; máximo **7** participaciones por imagen; media ≈ 2,6.
- Generado en 5,7 s.

| Nivel | Pares | Acumulado | AP | PA |
|---:|---:|---:|---:|---:|
| 100 | 99 | 99 | 73 | 26 |
| 500 | 401 | 500 | 320 | 81 |
| 1.000 | 500 | 1.000 | 388 | 112 |

| Métrica global | Valor | IC 95% |
|:---|---:|:---:|
| Similitud embedding (coseno) | 0,9684 | [0,9674; 0,9694] |
| Similitud fuentes (SSIM) | 0,7892 | [0,7826; 0,7955] |

### 3.3. Manifiesto v3

v3 hereda **todas** las reglas de v2 y añade una sola novedad: **`k = 5` pares por imagen elegible** (`--pares-por-imagen 5`). El objetivo de cada celda pasa de `n × 1` a `n × 5` pares, multiplicando la cantidad de sintéticas sin romper ninguna restricción.

- **5.000 pares** en total.
- **994 imágenes** usadas; máximo **26** participaciones por imagen; media **10,06**.
- Generado en 751,8 s (~12,5 min), **0 errores**.

| Nivel | Pares | Acumulado | AP | PA |
|---:|---:|---:|---:|---:|
| 100 | 448 | 448 | 351 | 97 |
| 500 | 2.047 | 2.495 | 1.614 | 433 |
| 1.000 | 2.505 | 5.000 | 1.940 | 565 |

| Métrica global | Valor | IC 95% |
|:---|---:|:---:|
| Similitud embedding (coseno) | 0,9558 | [0,9551; 0,9564] |
| Similitud fuentes (SSIM) | 0,7584 | [0,7553; 0,7614] |

Distribución por vista y edad:

| Vista | 0–19 | 20–39 | 40–59 | 60+ | Total |
|:---|---:|---:|---:|---:|---:|
| AP | 340 | 1.065 | 1.660 | 840 | **3.905** |
| PA | 110 | 320 | 355 | 310 | **1.095** |
| **Total** | **450** | **1.385** | **2.015** | **1.150** | **5.000** |

Fuentes por vista: AP usa 775 imágenes únicas (máx. 26 participaciones; media 10,08); PA usa 219 únicas (máx. 23; media 10,0). Pesos: media 0,5021, mínimo 0,2, máximo 0,7999.

### 3.4. Comparación v2 vs v3

| Métrica | v2 | v3 |
|:---|---:|---:|
| Pares | 1.000 | **5.000** |
| Imágenes usadas | 770 | 994 |
| Máx. participaciones/imagen | 7 | 26 |
| Media participaciones/imagen | 2,6 | 10,06 |
| Similitud embedding | 0,9684 | 0,9558 |
| Similitud fuentes (SSIM) | 0,7892 | 0,7584 |

v3 multiplica por 5 la cantidad de baricentros. El costo es una menor similitud media entre fuentes, esperable al exigir más pares por imagen y reutilizar fuentes.

### 3.5. Experimento similitud vs azar

| Emparejamiento | Similitud embedding | SSIM fuentes |
|:---|---:|---:|
| Por similitud (AlexNet) | 0,9823 | 0,8245 |
| Al azar | 0,9184 | 0,7167 |
| **Diferencia** | **+0,0639** [0,0498; 0,0800] | +0,1078 |

El emparejamiento por embeddings supera al azar de forma clara; el experimento es independiente del valor de `k` y por eso arroja las mismas cifras en v2 y v3.

---

## 4. Grid search de preprocesamiento

### 4.1. Protocolo por versiones

| Versión | Muestra | Semillas | Estrategia | Puntaje principal |
|:---|:---|:---:|:---|:---|
| v1/v2 | 10 imágenes, 2 pares, 3 clases | 1 | 1 ronda, `TOP_K=1` | SSIM, PSNR, BRISQUE y nitidez (pesos iguales) |
| v3 | 15 por clase (45), 6 grupos/iteración | 3 | 2 rondas, `TOP_K=2` | SSIM 0,35 · PSNR 0,15 · error nitidez 0,35 · BRISQUE 0 |
| v4 | **solo neumonía**, 32 imágenes (8 por rango), 12 pares/iteración | 2 | 1 ronda; **solo 8a/8b**; 2–7 congeladas | **`error_dens_rel` 0,50** · nitidez 0,20 · SSIM 0,10 · PSNR 0,05 · BRISQUE 0 |
| v5 (solo PA) | solo neumonía, 64 imágenes (16 por rango), 24 pares/iteración | 5 | 2 rondas en 8a; malla fina de `reg` | `error_dens_rel` 0,60 · nitidez 0,15 · SSIM 0,15 · PSNR 0,10 |

**Corrección importante de v3:** se detectó una colisión de índices de grupo entre clases. Tras corregirla y reevaluar los finalistas con 3 semillas × 18 pares, el ganador de **AP 224 cambió de la cfg 0 a la cfg 6**. PA 224, AP 64 y PA 64 conservaron la cfg 0 (salvo AP 64, donde ganó la cfg 1).

Resultado v3 corregido a 224×224:

| Vista | Ganadora | Score | SSIM vs fuentes | ΔSSIM vs euclidiano | Nitidez rel. | Tiempo (s) |
|:---|:---:|---:|---:|---:|---:|---:|
| AP | cfg 6 | 0,7601 | 0,8375 | −0,0344 | 0,9145 | 2,96 |
| PA | cfg 0 | 0,9956 | 0,8198 | −0,0714 | 0,9426 | 2,04 |

Los scores están normalizados dentro de cada corrida; **no son comparables entre AP y PA**.

### 4.2. Diseño de v4

Objetivo: corregir el exceso de suavizado observado a 224×224 (`dens_rel < 1`) y dejar de usar SSIM/PSNR contra las fuentes como criterio principal, porque favorecen por construcción al promedio euclidiano.

- **Solo `Lung Opacity`**.
- **AP y PA se ejecutan por separado** (`--vista AP`, `--vista PA`).
- **Cada par se forma dentro del mismo rango de edad** (`0-19`, `20-39`, `40-59`, `60+`).
- Muestra de **32 imágenes** (8 por rango), **12 pares por iteración** (round-robin entre rangos), **2 semillas** (42 y 43).
- **Etapas 2–7 congeladas** con `--partir-de results/gridsearch/v4_partida/<VISTA>.json` (AP cfg 6, PA cfg 0). **Solo se recorren 8a y 8b.**
- Verificación: **1.104 filas de pares evaluadas, 0 pares con rangos de edad distintos.**

Métrica nueva dominante:

- `dens(I) = (# píxeles de borde dentro de la máscara elíptica) / (# píxeles de la máscara)`.
- `dens_ref = Σ w_i · dens(fuente_i)`.
- `dens_rel = dens(sintética) / dens_ref`.
- `error_dens_rel = |dens_rel − 1|`.

Interpretación: `dens_rel ≈ 1` indica una sola anatomía dominante; `dens_rel >> 1` sugiere contornos duplicados; `dens_rel < 1` indica una imagen más suave que las fuentes.

### 4.3. Resultados v4 — etapa 8a (`reg`)

**AP**

| Iter. | `reg` | Cumple | Score | Cobertura | `dens_rel` | `error_dens_rel` | Nitidez rel. | Tiempo (s) |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| 2 | 0,005 | sí | 0,011 | 1,000 | 0,797 | 0,203 | 0,934 | 1,65 |
| 3 | 0,003 | sí | 0,525 | 0,958 | 0,847 | 0,153 | 0,954 | 2,72 |
| **4** | **0,002** | **sí** | **0,795** | **0,917** | **0,922** | **0,083** | **1,009** | **4,02** |
| 5 | 0,001 | sí | 0,765 | 0,750 | 1,040 | 0,054 | 1,069 | 8,07 |

**PA**

| Iter. | `reg` | Cumple | Score | Cobertura | `dens_rel` | `error_dens_rel` | Nitidez rel. | Tiempo (s) |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| 2 | 0,005 | sí | 0,332 | 1,000 | 0,804 | 0,229 | 0,947 | 2,08 |
| **3** | **0,003** | **sí** | **0,945** | **0,917** | **0,908** | **0,116** | **1,043** | **3,38** |
| 4 | 0,002 | sí | 0,538 | 0,875 | 1,071 | 0,137 | 1,156 | 5,07 |
| 5 | 0,001 | no | — | 0,250 | 1,279 | 0,279 | 1,309 | 9,08 |

En ambas vistas, bajar `reg` acerca `dens_rel` a 1. AP óptimo en 0,002; PA en 0,003 (con 0,002 ya se pasa de 1 y la nitidez sube a 1,16).

### 4.4. Resultados v4 — etapa 8b (CLAHE)

**AP** (padre `reg = 0,002`)

| `clahe_clip` | `clahe_grid` | Score | Cobertura | `dens_rel` | `error_dens_rel` | Nitidez rel. |
|---:|---:|---:|---:|---:|---:|---:|
| **1,5** | **4** | **0,820** | **0,917** | **0,962** | **0,053** | **1,003** |
| 1,0 | 4 | 0,641 | 0,833 | 0,945 | 0,067 | 1,011 |
| 0,5 | 4 | 0,557 | 0,792 | 0,933 | 0,077 | 1,022 |
| 1,5 | 8 | 0,480 | 0,958 | 0,933 | 0,073 | 1,004 |

**PA** (padre `reg = 0,003`)

| `clahe_clip` | `clahe_grid` | Score | Cobertura | `dens_rel` | `error_dens_rel` | Nitidez rel. |
|---:|---:|---:|---:|---:|---:|---:|
| **0,5** | **4** | **0,694** | **0,917** | **0,908** | **0,116** | **1,043** |
| 0,5 | 8 | 0,556 | 0,917 | 0,917 | 0,127 | 1,029 |
| 1,0 | 4 | 0,363 | 0,958 | 0,878 | 0,135 | 1,062 |

### 4.5. Configuración seleccionada por v4 vs configuración v3

| Vista | `reg` | CLAHE (clip/grid) | `dens_rel` | `error_dens_rel` | Nitidez rel. | SSIM | PSNR | Tiempo/par |
|:---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| **AP** | 0,003 → **0,002** | 1,0/8 → **1,5/4** | 0,850 → **0,958** | 0,150 → **0,056** | 0,942 → **0,986** | 0,854 → **0,859** | 23,00 → **23,26** | 2,73 → **4,02 s** |
| **PA** | 0,005 → **0,003** | 0,5/4 → **0,5/4** | 0,798 → **0,932** | 0,202 → **0,112** | 0,962 → **1,070** | 0,776 → **0,770** | 19,52 → **19,61** | 2,14 → **3,51 s** |

La nueva métrica **sí cambia la decisión**: en ambas vistas baja `reg`, sube `dens_rel` y mejora la nitidez relativa (en AP) sin sacrificar SSIM/PSNR. El costo es un baricentro más lento (AP +47 %, PA +64 %).

### 4.6. Refinamiento posterior v5 (solo PA)

Después de v4 se ejecutó un refinamiento de PA (`results/gridsearch/v5_PA/`) con malla fina de `reg` (0,0035 a 0,0016), ambas formulaciones (`debiased` y `estandar`), 64 imágenes, 24 pares y 5 semillas. Seleccionó:

- `reg = 0,0024`, CLAHE `1,0 / 4`.

**Este ajuste no se aplicó al lote final**, porque el lote se generó con la configuración v4 solicitada. Queda documentado como candidato para una próxima regeneración de PA.

### 4.7. Hiperparámetros analizados

La siguiente tabla resume los valores explorados y los ganadores. Los valores **fijos por diseño** no se optimizaron.

| Etapa | Parámetro | Valores explorados | Ganador AP | Ganador PA |
|:---:|:---|:---|:---:|:---:|
| 2 | `thr` | 0,02 · 0,03 · 0,05 · 0,08 | 0,05 | 0,05 |
| 2 | `margin` | 0,01 · 0,03 · 0,05 | 0,01 | 0,01 |
| 2 | `min_frac`, `max_trim`, `max_black_after`, `min_kept` | fijos | 0,02 · 0,10 · 0,15 · 0,35 | ídem |
| 3 | `umbral_sat` | 0,99 · 0,995 | 0,99 | **0,995** |
| 3 | `dilatacion` | 5 · 7 | 5 | 5 |
| 3 | `metodo` | telea · ns | telea | telea |
| 3 | `usar_tophat` | False · True | **False** | **True** |
| 3 | `tophat_umbral` | 0,25 · 0,35 | — | 0,25 |
| 3 | `area_max_frac`, `area_min_px`, `radio_inpaint`, `tophat_kernel`, `max_frac_mascara` | fijos | 0,005 · 3 · 5 · 15 · 0,02 | ídem |
| 4 | `tamano` | 224 · 64 (exploración secundaria) | **224** | **224** |
| 5 | `p_bajo` | 0,5 · 0,2 · 1,0 | 0,5 | 0,5 |
| 5 | `p_alto` | 99,5 · 99,8 · 99,0 | 99,5 | **99,8** |
| 5 | `ignorar_fondo` | False · True | **False** | **True** |
| 6 | `sigma` | 1,5 · 2,0 · 2,5 · 3,0 | **2,5** | **2,5** |
| 6 | `sigma` a 64×64 | 1,5 · 2,0 · 2,5 · 3,0 | 2,0 | 2,0 |
| 7 | `variante` | invertida · directa · gamma | **gamma** | **invertida** |
| 7 | `gamma` | 0,7 (solo con variante gamma) | 0,7 | 0,7 |
| 7 | `eps` | 1e-4 · 1e-3 | **1e-4** | **1e-3** |
| 7 | `mascara` | elipse · ninguna | **elipse** | **elipse** |
| 7 | `suavidad` | 0,08 · 0,15 | 0,08 | 0,08 |
| 7 | `cy`, `cx`, `ry`, `rx` | fijos | 0,5 · 0,5 · 0,46 · 0,42 | ídem |
| 8a | `reg` v2/v3 | 0,003 · 0,001 · 0,005 · 0,0005 | 0,003 | 0,005 |
| 8a | `reg` v4 | 0,005 · 0,003 · 0,002 · 0,001 | **0,002** | **0,003** |
| 8a | `reg` v5 (PA) | 0,0035 a 0,0016 (13 valores) | — | 0,0024 |
| 8a | `metodo` | sinkhorn · sinkhorn_log | sinkhorn | sinkhorn |
| 8a | `variante_bary` | debiased · estandar | **debiased** | **debiased** |
| 8a | `tamano_grupo` | fijo | 2 | 2 |
| 8a | `pesos` | uniformes · aleatorios | **aleatorios** | **aleatorios** |
| 8a | `peso_min` | fijo | 0,2 | 0,2 |
| 8a | `stop_thr`, `num_iter_max`, `stab_thr` | fijos | 1e-4 · 200.000 · POT | ídem |
| 8b | `escala_salida` | suma_pre · percentil | **suma_pre** | **suma_pre** |
| 8b | `clahe_clip` | 0,5 · 1,0 · 1,5 (v4) | **1,5** | **0,5** |
| 8b | `clahe_grid` | 4 · 8 | **4** | **4** |
| 8b | `percentil_escala` | fijo | 99,5 | 99,5 |

`sinkhorn_log` se descartó por costo/beneficio (resultados equivalentes a `sinkhorn` pero ~20× más lento).

### 4.8. Definición de métricas

| Métrica | Definición | Interpretación |
|:---|:---|:---|
| `SSIM_vs_fuentes` | SSIM medio entre la sintética y sus fuentes | Más alto = más parecida a las fuentes |
| `ΔSSIM vs euclidiano` | `SSIM(baricentro) − SSIM(promedio euclidiano)` | Negativo = el euclidiano se parece más a las fuentes |
| `PSNR_vs_fuentes` | PSNR medio contra las fuentes | Descriptivo |
| `BRISQUE_generada` | Calidad sin referencia (menor = mejor) | Descriptivo; no calibrado para RX |
| `nitidez_rel` | Nitidez de la sintética / nitidez de las fuentes | 1 = misma nitidez; <1 = más suave |
| `error_nitidez_rel` | `|nitidez_rel − 1|` | Menor = mejor |
| `dens_rel` | Densidad de bordes de la sintética / densidad de referencia | 1 = una anatomía dominante |
| `error_dens_rel` | `|dens_rel − 1|` | Menor = mejor |
| `cobertura_pares` | Fracción de pares evaluados con éxito | Restricción ≥ 0,75 |
| `tasa_valido` | Fracción de sintéticas válidas | Restricción ≥ 0,90 |
| `tasa_convergio` | Fracción de baricentros que convergieron | Restricción ≥ 0,50 |

---

## 5. Configuración final de producción (v4)

Implementada en `src/preprocessing/baricentro_pipeline/config.py` (`CFG_POR_VISTA`).

| Parámetro | AP | PA |
|:---|:---:|:---:|
| Etapa 7 — `variante` | gamma | invertida |
| Etapa 7 — `eps` | 1e-4 | 1e-3 |
| Etapa 7 — `mascara` | elipse | elipse |
| Etapa 8a — `reg` | **0,002** | **0,003** |
| Etapa 8a — `metodo` | sinkhorn | sinkhorn |
| Etapa 8a — `variante_bary` | debiased | debiased |
| Etapa 8a — `pesos` / `peso_min` | aleatorios / 0,2 | aleatorios / 0,2 |
| Etapa 8a — `stop_thr` / `num_iter_max` | 1e-4 / 200.000 | 1e-4 / 200.000 |
| Etapa 8b — `escala_salida` | suma_pre | suma_pre |
| Etapa 8b — `clahe_clip` | **1,5** | **0,5** |
| Etapa 8b — `clahe_grid` | **4** | **4** |

Las etapas 2–6 y la variante/eps del paso 7 son las ganadoras v3 (partida v4) y **coinciden con los registros en disco** de `step_2` a `step_7`; por eso no fue necesario re-preprocesar el dataset para generar el lote.

---

## 6. Lote sintético `lotes_v3_v4`

### 6.1. Generación

- **Manifiesto:** `data/processed/manifiesto_pares_v3.csv` (5.000 pares).
- **Salida:** `data/processed/lotes_v3_v4/` (imágenes y `.npy`); copia final de imágenes y registros en `resumen_lote_v3_v4/`.
- **Comando:** `bash scripts/run_lotes_v3_v4.sh` (AP y PA secuenciales en GPU).
- **Inicio:** 2026-12-07 00:03:17 · **Fin:** 2026-12-07 05:40:13.
- **Duración:** AP 4 h 32 min · PA 1 h 05 min · **total ≈ 5 h 37 min**.

| Vista | Pares solicitados | Generados | Errores | PNG | NPY |
|:---|---:|---:|---:|---:|---:|
| AP | 3.905 | **3.905** | 0 | 3.905 | 3.905 |
| PA | 1.095 | **1.095** | 0 | 1.095 | 1.095 |
| **Total** | **5.000** | **5.000** | **0** | **5.000** | **5.000** |

Todas las imágenes de salida son **224×224**, de una sola clase (`Lung Opacity`), con `suma_bary = 1,0`.

### 6.2. Métricas del lote (calculadas sobre los datos generados)

| Métrica | AP | PA |
|:---|---:|---:|
| Imágenes | 3.905 | 1.095 |
| Iteraciones Sinkhorn (media) | 348,6 | 292,9 |
| Iteraciones (mín–máx) | 109–529 | 139–439 |
| `frac_saturada` media | 3,0 × 10⁻⁶ | 6,2 × 10⁻⁶ |
| Intensidad media (0–1) | 0,406 | 0,436 |
| Desviación estándar media | 0,301 | 0,280 |
| Píxeles saturados (≥ 250/255) | 0,25 % | 0,052 % |
| Nitidez (varianza del laplaciano, uint8) | 6,71 (p10 6,07 · p90 7,18) | 5,55 (p10 4,85 · p90 6,43) |
| Tamaño PNG total | 83,3 MB | 25,7 MB |

La nitidez media del lote es coherente con la de las fuentes usadas en el grid search (AP ≈ 6,65; PA ≈ 5,42 en la muestra v4), es decir, `nitidez_rel ≈ 1,01` en AP y `≈ 1,02` en PA. La saturación es despreciable.

### 6.3. Distribución del lote

Por vista y nivel:

| Vista | Nivel 100 | Nivel 500 | Nivel 1.000 | Total |
|:---|---:|---:|---:|---:|
| AP | 351 | 1.614 | 1.940 | **3.905** |
| PA | 97 | 433 | 565 | **1.095** |
| **Total** | **448** | **2.047** | **2.505** | **5.000** |

Por vista y rango de edad:

| Vista | 0–19 | 20–39 | 40–59 | 60+ | Total |
|:---|---:|---:|---:|---:|---:|
| AP | 340 | 1.065 | 1.660 | 840 | **3.905** |
| PA | 110 | 320 | 355 | 310 | **1.095** |

### 6.4. Técnica aplicada

Cada imagen del lote es **un baricentro de Wasserstein *debiased*** calculado sobre dos distribuciones del paso 7:

1. Se cargan las dos distribuciones `.npy` del par (suma 1).
2. Se aplican los **pesos aleatorios del manifiesto** (en [0,2; 0,8], normalizados).
3. Se resuelve `ot.bregman.convolutional_barycenter2d_debiased` con `metodo="sinkhorn"`, en GPU, `reg = 0,002` (AP) / `0,003` (PA), `stop_thr = 1e-4`, `num_iter_max = 200.000`.
4. Se reescala la masa a intensidad con `escala_salida="suma_pre"` (usa la suma de masa previa guardada por el paso 7).
5. Se aplica CLAHE con `1,5 / 4` (AP) o `0,5 / 4` (PA).
6. Se guarda el PNG de 8 bits y el baricentro crudo `.npy`.

No se usó promedio euclidiano ni baricentro estándar en este lote.

---

## 7. Discusión y limitaciones

1. **v4 es una re-optimización parcial.** Las etapas 2–7 se congelaron en la partida v3; solo se repitieron 8a/8b. Por lo tanto, "v4" debe leerse como la versión v4 del ajuste de baricentro/CLAHE, no como un rediseño completo del preprocesamiento.
2. **Muestra pequeña.** v4 usó 32 imágenes, 12 pares por iteración y 2 semillas; v5 amplió a 64 imágenes, 24 pares y 5 semillas solo para PA. Los valores deben interpretarse como una adaptación robusta, no como un óptimo fino.
3. **`dens_rel` sigue por debajo de 1 en PA (0,932).** El baricentro PA todavía es algo más suave que las fuentes. El refinamiento v5 (`reg = 0,0024`) busca cerrar esa brecha, pero no se aplicó a este lote.
4. **SSIM/PSNR vs fuentes no son el criterio de decisión.** El promedio euclidiano se parece más a las fuentes por construcción (`ΔSSIM` negativo), pero puede duplicar contornos. Por eso v4 prioriza `dens_rel` y nitidez.
5. **Validación pendiente con el clasificador.** Este informe cubre la generación y sus métricas de imagen. El valor último de las sintéticas debe medirse por su aporte al entrenamiento y a la generalización del clasificador, no solo por similitud con las fuentes.
6. **Trazabilidad de rutas.** Las imágenes y los `registro_shard.csv` se movieron a `resumen_lote_v3_v4/`; los `.npy`, los `registro_shard.json` y el `estado_shards.csv` permanecen en `data/processed/lotes_v3_v4/`. El `estado_shards.csv` conserva las rutas antiguas de las imágenes en su columna `archivo_imagen`.

---

## 8. Reproducibilidad

```bash
# Manifiesto v2 (1.000 pares)
python src/preprocessing/generar_manifiesto_pares_v2.py

# Manifiesto v3 (5.000 pares, 5 por imagen)
python src/preprocessing/generar_manifiesto_pares_v3.py --pares-por-imagen 5

# Grid search v4 (solo 8a/8b, etapas 2-7 congeladas)
python scripts/preparar_partida_v4.py
python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
  --parametros parametros_grid_v4 --vista AP --etapas 8a 8b \
  --partir-de results/gridsearch/v4_partida/AP.json \
  --salida results/gridsearch/v4_AP
python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
  --parametros parametros_grid_v4 --vista PA --etapas 8a 8b \
  --partir-de results/gridsearch/v4_partida/PA.json \
  --salida results/gridsearch/v4_PA

# Lote final v3 + configuración v4
bash scripts/run_lotes_v3_v4.sh
```

---

## 9. Artefactos principales

| Contenido | Ruta |
|:---|:---|
| Manifiesto v2 | `data/processed/manifiesto_pares_v2.csv` |
| Reporte v2 | `data/processed/manifiesto_pares_v2_reporte.json` |
| Manifiesto v3 | `data/processed/manifiesto_pares_v3.csv` |
| Reporte v3 | `data/processed/manifiesto_pares_v3_reporte.json` |
| Experimento similitud vs azar | `data/processed/manifiesto_experimento_similitud_vs_azar_v3.csv` |
| Partida v4 | `results/gridsearch/v4_partida/AP.json` · `PA.json` |
| Corrida v4 AP | `results/gridsearch/v4_AP/` |
| Corrida v4 PA | `results/gridsearch/v4_PA/` |
| Informe v4 | `results/gridsearch/INFORME_V4_DENS_REL.md` |
| Re-puntuación v4 | `results/gridsearch/REPUNTUACION_V4.md` |
| Refinamiento v5 PA | `results/gridsearch/v5_PA/` |
| Configuración de producción | `src/preprocessing/baricentro_pipeline/config.py` |
| Lote sintético (imágenes y registros) | `resumen_lote_v3_v4/AP/` · `resumen_lote_v3_v4/PA/` |
| Baricentros crudos y metadatos | `data/processed/lotes_v3_v4/` |
| Estado global del lote | `data/processed/lotes_v3_v4/estado_shards.csv` |
| Logs del lote | `results/lotes_v3_v4_run.log` · `..._AP.log` · `..._PA.log` |
| Script del lote | `scripts/run_lotes_v3_v4.sh` |

---

*Fin del informe.*
