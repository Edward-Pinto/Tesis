# Mejores hiperparámetros del grid search

Documento de consulta rápida con la configuración ganadora del grid search de
preprocesamiento + baricentro de Wasserstein (tesis RSNA). Resume los
`mejores_parametros.json`, los `configs.json` y las reevaluaciones corregidas de
la v3 (2026-11-29). Las fuentes completas están en `results/gridsearch/`.

> **Resultado vigente:** tras corregir la colisión de índices de grupo entre
> clases (`results/gridsearch/CORRECCION_GRUPOS_V3.md`), se reevaluaron los
> finalistas con **3 semillas × 18 pares**. En AP 224 el ganador cambió de la
> cfg 0 a la **cfg 6**; en PA 224, AP 64 y PA 64 se mantuvo la cfg 0 (salvo
> AP 64, donde la ganadora corregida es la **cfg 1**).

---

## 1. Configuración recomendada (224×224, producción)

Estas son las dos configuraciones que usa el pipeline de producción
(`src/preprocessing/baricentro_pipeline/config.py`, `CFG_POR_VISTA`).

| Vista | Ganadora corregida | Score | SSIM vs fuentes | ΔSSIM vs euclidiano | Nitidez rel. | Tiempo (s) |
|:---|:---:|---:|---:|---:|---:|---:|
| **AP 224** | `cfg 6` | 0.7601 | 0.8375 | −0.0344 | 0.9145 | 2.96 |
| **PA 224** | `cfg 0` | 0.9956 | 0.8198 | −0.0714 | 0.9426 | 2.04 |

> El `score` está normalizado dentro de cada reevaluación: solo compara
> configuraciones de la misma corrida, no entre AP y PA. El ΔSSIM negativo
> (baricentro − promedio euclidiano) indica que el promedio euclidiano se parece
> más a las fuentes; la decisión final es clínica y está pendiente en
> `results/inspeccion_visual/INFORME_INSPECCION.md`.

### 1.1 AP 224 — cfg 6 (JSON completo)

```json
{
  "2": {"thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1, "size": null, "max_black_after": 0.15, "min_kept": 0.35},
  "3": {"umbral_sat": 0.99, "area_max_frac": 0.005, "area_min_px": 3, "dilatacion": 5, "radio_inpaint": 5, "metodo": "telea", "usar_tophat": false, "tophat_kernel": 15, "tophat_umbral": 0.25, "max_frac_mascara": 0.02},
  "4": {"tamano": 224},
  "5": {"p_bajo": 0.5, "p_alto": 99.5, "ignorar_fondo": false},
  "6": {"sigma": 2.5},
  "7": {"variante": "gamma", "gamma": 0.7, "eps": 0.0001, "mascara": "elipse", "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08},
  "8a": {"reg": 0.003, "reg_equivalente": false, "metodo": "sinkhorn", "variante_bary": "debiased", "tamano_grupo": 2, "pesos": "aleatorios", "peso_min": 0.2, "stop_thr": 0.0001, "num_iter_max": 200000, "stab_thr": null},
  "8b": {"escala_salida": "suma_pre", "percentil_escala": 99.5, "clahe_clip": 1.0, "clahe_grid": 8}
}
```

### 1.2 PA 224 — cfg 0 (JSON completo)

```json
{
  "2": {"thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1, "size": null, "max_black_after": 0.15, "min_kept": 0.35},
  "3": {"umbral_sat": 0.995, "area_max_frac": 0.005, "area_min_px": 3, "dilatacion": 5, "radio_inpaint": 5, "metodo": "telea", "usar_tophat": true, "tophat_kernel": 15, "tophat_umbral": 0.25, "max_frac_mascara": 0.02},
  "4": {"tamano": 224},
  "5": {"p_bajo": 0.5, "p_alto": 99.8, "ignorar_fondo": true},
  "6": {"sigma": 2.5},
  "7": {"variante": "invertida", "gamma": 0.7, "eps": 0.001, "mascara": "elipse", "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08},
  "8a": {"reg": 0.005, "reg_equivalente": false, "metodo": "sinkhorn", "variante_bary": "debiased", "tamano_grupo": 2, "pesos": "aleatorios", "peso_min": 0.2, "stop_thr": 0.0001, "num_iter_max": 200000, "stab_thr": null},
  "8b": {"escala_salida": "suma_pre", "percentil_escala": 99.5, "clahe_clip": 0.5, "clahe_grid": 4}
}
```

### 1.3 Diferencias principales entre AP y PA (224)

| Etapa | Parámetro | AP (cfg 6) | PA (cfg 0) |
|:---:|:---|:---:|:---:|
| 3 | `umbral_sat` | 0.99 | **0.995** |
| 3 | `usar_tophat` | false | **true** |
| 5 | `p_alto` | 99.5 | **99.8** |
| 5 | `ignorar_fondo` | false | **true** |
| 7 | `variante` | **gamma** | invertida |
| 7 | `eps` | 1e-4 | **1e-3** |
| 8a | `reg` | **0.003** | 0.005 |
| 8b | `clahe_clip` | **1.0** | 0.5 |
| 8b | `clahe_grid` | **8** | 4 |

El resto de los parámetros coincide: en las etapas 2, 4, 6, 8a y 8b la mayoría
quedó en el valor por defecto, porque la búsqueda por etapas con `TOP_K=1`
demostró que no había mejora estable al moverlos.

---

## 2. Configuración secundaria (64×64)

La exploración a 64×64 es una segunda resolución de la metodología, no la escala
principal. El `reg` óptimo a 224 no es válido a 64, por eso se reajustó.

| Vista | Ganadora corregida | Score | SSIM vs fuentes | ΔSSIM vs euclidiano | Nitidez rel. | Tiempo (s) |
|:---|:---:|---:|---:|---:|---:|---:|
| **AP 64** | `cfg 1` | 1.0000 | 0.7614 | −0.0624 | 1.0757 | 1.75 |
| **PA 64** | `cfg 0` | 0.5000 | 0.7863 | −0.0649 | 1.1359 | 0.96 |

### AP 64 — cfg 1

```json
{
  "2": {"thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1, "size": null, "max_black_after": 0.15, "min_kept": 0.35},
  "3": {"umbral_sat": 0.99, "area_max_frac": 0.005, "area_min_px": 3, "dilatacion": 5, "radio_inpaint": 5, "metodo": "telea", "usar_tophat": false, "tophat_kernel": 15, "tophat_umbral": 0.25, "max_frac_mascara": 0.02},
  "4": {"tamano": 64},
  "5": {"p_bajo": 0.5, "p_alto": 99.5, "ignorar_fondo": false},
  "6": {"sigma": 2.0},
  "7": {"variante": "invertida", "gamma": 0.7, "eps": 0.0001, "mascara": "elipse", "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08},
  "8a": {"reg": 0.003, "reg_equivalente": false, "metodo": "sinkhorn", "variante_bary": "debiased", "tamano_grupo": 2, "pesos": "aleatorios", "peso_min": 0.2, "stop_thr": 0.0001, "num_iter_max": 200000, "stab_thr": null},
  "8b": {"escala_salida": "suma_pre", "percentil_escala": 99.5, "clahe_clip": 1.0, "clahe_grid": 8}
}
```

### PA 64 — cfg 0

```json
{
  "2": {"thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1, "size": null, "max_black_after": 0.15, "min_kept": 0.35},
  "3": {"umbral_sat": 0.99, "area_max_frac": 0.005, "area_min_px": 3, "dilatacion": 5, "radio_inpaint": 5, "metodo": "telea", "usar_tophat": false, "tophat_kernel": 15, "tophat_umbral": 0.25, "max_frac_mascara": 0.02},
  "4": {"tamano": 64},
  "5": {"p_bajo": 0.5, "p_alto": 99.5, "ignorar_fondo": false},
  "6": {"sigma": 2.0},
  "7": {"variante": "invertida", "gamma": 0.7, "eps": 0.0001, "mascara": "elipse", "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08},
  "8a": {"reg": 0.005, "reg_equivalente": false, "metodo": "sinkhorn", "variante_bary": "debiased", "tamano_grupo": 2, "pesos": "aleatorios", "peso_min": 0.2, "stop_thr": 0.0001, "num_iter_max": 200000, "stab_thr": null},
  "8b": {"escala_salida": "suma_pre", "percentil_escala": 99.5, "clahe_clip": 1.0, "clahe_grid": 8}
}
```

---

## 3. Qué es cada hiperparámetro

El pipeline tiene 8 etapas numeradas. Cada bloque explica el significado físico
o numérico del parámetro y, cuando aplica, el valor ganador en AP/PA.

### Etapa 2 — Recorte de borde negro y reencuadre cuadrado (`crop_square.py`)

Detecta el contenido de la radiografía, elimina el marco negro y deja un
cuadrado. Los valores ganadores son los mismos en AP y PA.

| Parámetro | Valor | Qué significa |
|:---|:---:|:---|
| `thr` | 0.05 | Umbral de intensidad en [0,1] para considerar que una fila o columna "tiene contenido". Todo lo menor se trata como negro. |
| `min_frac` | 0.02 | Fracción mínima de píxeles con contenido que debe tener una fila/columna para contar en la caja de recorte. Evita que un píxel aislado estire el recorte. |
| `margin` | 0.01 | Margen extra (1 % del tamaño) alrededor de la caja detectada, para no cortar el borde anatómico. |
| `max_trim` | 0.10 | Tolerancia para recortar al lado menor en vez de rellenar. Si el lado corto es ≥ 90 % del largo, se recorta; si no, se rellena con ceros. |
| `size` | `null` | Si se indica un entero, el paso 2 reescala a N×N. Aquí queda en `null` porque el reescalado se hace en la etapa 4. |
| `max_black_after` | 0.15 | Umbral de alerta: si tras el recorte queda más de 15 % de píxeles negros, la imagen se marca para revisión. No filtra, solo audita. |
| `min_kept` | 0.35 | Umbral de alerta: si se conserva menos del 35 % del área original, el recorte se considera agresivo y se marca. |

### Etapa 3 — Inpainting de marcadores y texto (`inpainting_marcadores.py`)

Detecta letras, flechas, electrodos y otros marcadores saturados, y los rellena
con interpolación para que no se transporten como si fueran anatomía.

| Parámetro | AP | PA | Qué significa |
|:---|:---:|:---:|:---|
| `umbral_sat` | 0.99 | 0.995 | Umbral de saturación sobre la imagen normalizada a [0,1]. Los píxeles ≥ este valor son candidatos a marcador. PA exige un brillo algo mayor (0.995). |
| `area_max_frac` | 0.005 | 0.005 | Área máxima (fracción de la imagen, 0.5 %) de una componente conexa para tratarla como marcador. Regiones más grandes (hueso, prótesis) se descartan. |
| `area_min_px` | 3 | 3 | Área mínima en píxeles. Descarta ruido de 1–2 px. |
| `dilatacion` | 5 | 5 | Radio en píxeles de la dilatación morfológica de la máscara. Cubre el halo gris alrededor de las letras. |
| `radio_inpaint` | 5 | 5 | Radio de vecindad que usa `cv2.inpaint` para reconstruir la zona enmascarada. |
| `metodo` | telea | telea | Algoritmo de inpainting: `telea` (rápido, buen resultado en trazos finos) o `ns` (Navier–Stokes). |
| `usar_tophat` | false | true | Si se activa, además del umbral se detectan estructuras brillantes pequeñas con un top-hat morfológico. PA lo necesita; AP no. |
| `tophat_kernel` | 15 | 15 | Tamaño del elemento estructurante elíptico del top-hat. Solo se usa si `usar_tophat=true`. |
| `tophat_umbral` | 0.25 | 0.25 | Umbral sobre la respuesta del top-hat para añadir píxeles a la máscara. |
| `max_frac_mascara` | 0.02 | 0.02 | Si la máscara cubre más del 2 % de la imagen se considera un falso positivo: no se aplica inpainting y la imagen se marca `revisar`. |

### Etapa 4 — Reescalado (`reescalado_224.py`)

| Parámetro | AP / PA | Qué significa |
|:---|:---:|:---|
| `tamano` | 224 (o 64) | Resolución final N×N con interpolación `INTER_AREA`. A 224 se hace la corrida principal; 64 es la exploración de menor resolución. No se reestira el contraste, solo se cambia el tamaño. |

### Etapa 5 — Normalización por percentiles (`normalizacion_percentiles.py`)

Convierte cada imagen a [0,1] recortando los extremos de intensidad. Es un
estiramiento de contraste robusto a píxeles atípicos.

| Parámetro | AP | PA | Qué significa |
|:---|:---:|:---:|:---|
| `p_bajo` | 0.5 | 0.5 | Percentil inferior que se recorta a 0. |
| `p_alto` | 99.5 | 99.8 | Percentil superior que se recorta a 1. PA recorta un poco más alto, conservando algo más de brillo. |
| `ignorar_fondo` | false | true | Si es `true`, los percentiles se calculan solo sobre píxeles por encima del mínimo (ignora el relleno negro); el clip y el reescalado se aplican igual a toda la imagen. PA lo activa porque tiene más fondo negro. |

### Etapa 6 — Suavizado gaussiano (`suavizado_gaussiano.py`)

| Parámetro | AP / PA | Qué significa |
|:---|:---:|:---|
| `sigma` | 2.5 (224) · 2.0 (64) | Desviación estándar del núcleo gaussiano, en píxeles. Suaviza ruido de alta frecuencia y estabiliza Sinkhorn. Un sigma mayor borra bordes finos; el ganador a 224 fue 2.5 en ambas vistas. |

### Etapa 7 — Variante de masa y máscara (`masa_normalizacion.py`)

Convierte la imagen suavizada en una distribución de probabilidad (masa que
suma 1), que es lo que consume el baricentro.

| Parámetro | AP | PA | Qué significa |
|:---|:---:|:---:|:---|
| `variante` | gamma | invertida | Qué se interpreta como masa: `directa` → `m=x` (lo brillante pesa más); `invertida` → `m=1−x` (lo oscuro, el parénquima, pesa más); `gamma` → `m=x^gamma`. AP prefiere `gamma`; PA, `invertida`. |
| `gamma` | 0.7 | 0.7 | Exponente de la variante `gamma`. <1 aplana el contraste de la masa; >1 lo concentra. Solo se usa si `variante="gamma"`. |
| `eps` | 1e-4 | 1e-3 | Piso que se suma a la masa antes de normalizar. Garantiza que todos los píxeles tengan masa > 0 y evita ceros/underflow en el kernel de Sinkhorn. |
| `mascara` | elipse | elipse | Ventana central suave que concentra la masa en el tórax y reduce hombros, esquinas y bordes del campo. `ninguna` la desactiva. |
| `cy`, `cx` | 0.5, 0.5 | 0.5, 0.5 | Centro de la elipse en coordenadas normalizadas [0,1]. 0.5 es el centro de la imagen. |
| `ry`, `rx` | 0.46, 0.42 | 0.46, 0.42 | Radios vertical y horizontal de la elipse como fracción de la altura y el ancho. |
| `suavidad` | 0.08 | 0.08 | Anchura de la transición logística del borde de la elipse. Valores pequeños = borde más duro; grandes = transición más suave. |

### Etapa 8a — Baricentro de Wasserstein (`baricentro_pipeline/`)

Calcula el baricentro de un grupo de imágenes (la "imagen nueva") resolviendo
transporte óptimo con regularización entrópica.

| Parámetro | AP | PA | Qué significa |
|:---|:---:|:---:|:---|
| `reg` | 0.003 | 0.005 | Regularización entrópica. Valores grandes → baricentro más suave/desenfocado y convergencia más rápida; valores pequeños → más nítido pero más inestable y lento. Depende de la escala del costo y de la resolución. |
| `reg_equivalente` | false | false | Si es `true`, `reg` se define a 224 y se escala a otra resolución como `reg·(224/res)²`, para mantener el mismo desenfoque efectivo. Aquí se dejó `false` porque el `reg` ya se reajustó en cada escala. |
| `metodo` | sinkhorn | sinkhorn | Algoritmo iterativo de Sinkhorn. `sinkhorn_log` es más estable con `reg` bajo pero mucho más lento; se descartó por costo/beneficio. |
| `variante_bary` | debiased | debiased | Formulación del baricentro. `debiased` corrige el sesgo de desenfoque que introduce `reg`; fue la ganadora en las cuatro corridas. |
| `tamano_grupo` | 2 | 2 | Número de imágenes fuente que se promedian por baricentro. |
| `pesos` | aleatorios | aleatorios | Peso de cada fuente dentro del grupo: `uniformes` (todas pesan igual) o `aleatorios` (pesos aleatorios que suman 1). Los aleatorios generan más variedad y ganaron. |
| `peso_min` | 0.2 | 0.2 | Peso mínimo de cada fuente cuando `pesos="aleatorios"`. Evita que un baricentro sea casi una copia de una sola imagen. |
| `stop_thr` | 1e-4 | 1e-4 | Umbral de convergencia: se detiene cuando el cambio relativo entre iteraciones es menor que este valor. |
| `num_iter_max` | 200000 | 200000 | Tope de iteraciones. En la práctica Sinkhorn converge mucho antes; el tope solo evita bucles infinitos. |
| `stab_thr` | null | null | Umbral de estabilización numérica del solver. `null` usa el valor por defecto de POT. |

### Etapa 8b — Posprocesamiento y CLAHE (`postproceso.py`)

Devuelve el baricentro (una distribución) a una imagen de intensidad
comparable con las reales y aplica ecualización adaptativa.

| Parámetro | AP | PA | Qué significa |
|:---|:---:|:---:|:---|
| `escala_salida` | suma_pre | suma_pre | Cómo se reescala la masa a intensidad. `suma_pre` usa la suma de la masa antes de normalizar (guardada por el paso 7), menos `eps`; `percentil` divide por el percentil 99.5 del baricentro (alternativa si falta el registro). |
| `percentil_escala` | 99.5 | 99.5 | Percentil usado solo si `escala_salida="percentil"`. |
| `clahe_clip` | 1.0 | 0.5 | Límite de contraste de CLAHE (`clipLimit`). Más alto = más contraste local y más ruido amplificado. |
| `clahe_grid` | 8 | 4 | Tamaño de la rejilla de CLAHE: `grid×grid` baldosas. Rejillas más pequeñas realzan estructuras locales; más grandes dan un efecto más global. |

---

## 4. Cómo se eligieron (protocolo)

- **Búsqueda por etapas** en orden 2 → 3 → 4 → 5 → 6 → 7 → 8a → 8b, con
  `TOP_K=1` y una ronda en la v2/v3; los finalistas se reevaluaron con
  3 semillas × 18 pares.
- **Muestra:** imágenes de `particion == "train"`, sin `val_reservada`, con las
  tres clases. Nunca se usó test.
- **Comparación por pares:** todas las configuraciones de una etapa usan los
  mismos pares y los mismos pesos.
- **Restricciones duras:** tasa de válidos ≥ 0.90, convergencia ≥ 0.50,
  cobertura de pares ≥ 0.75, `SSIM` contra cada fuente < 0.95 y nitidez relativa
  entre 0.7 y 1.5.
- **Puntaje:** combinación normalizada de `SSIM_vs_fuentes` (+), `PSNR_vs_fuentes`
  (+), `error_nitidez_rel` (−) y `BRISQUE_generada` (−). En la reevaluación final
  los pesos fueron 0.35 / 0.15 / 0.35 / 0.00 (BRISQUE solo descriptivo), y se
  incluyó el promedio euclidiano como referencia.

### Métricas de la tabla

- **SSIM vs fuentes:** similitud estructural media entre el baricentro y las
  imágenes que lo generaron. Más alto = más parecido.
- **ΔSSIM vs euclidiano:** `SSIM(baricentro, fuentes) − SSIM(promedio euclidiano, fuentes)`.
  Negativo significa que el promedio euclidiano es más parecido a las fuentes.
- **Nitidez rel.:** nitidez del baricentro dividida por la nitidez de las fuentes.
  1.0 = misma nitidez; <1 = más suave; >1 = más filoso/ruidoso.
- **Score:** puntaje normalizado interno de la reevaluación. No es comparable
  entre corridas.

---

## 5. Advertencias

- **El ganador de AP 224 depende de la corrección.** La v3 original daba cfg 0;
  con el índice de grupo corregido gana cfg 6. Si se cita la v3 sin la
  corrección, se cita un resultado contaminado.
- **Los `score` de 64 no se comparan con los de 224.** Cada reevaluación
  normaliza dentro de su propia corrida.
- **El ΔSSIM es negativo en las cuatro ganadoras.** Que el baricentro sea
  "mejor" no está decidido solo por estas métricas: falta la inspección visual
  clínica (`results/inspeccion_visual/`).
- **No se rehicieron las 357 iteraciones completas.** La reevaluación cubre la
  ganadora, la baseline y los sobrevivientes de la última ronda de cada etapa.
- **`results/gridsearch/MEJORES_HIPERPARAMETROS.md`** contiene el mismo resumen
  con más detalle histórico (incluye la grilla v2). Este archivo es la versión
  de raíz, pensada para consulta rápida.

## 6. Dónde están las fuentes

| Contenido | Ruta |
|:---|:---|
| Configs corregidas AP/PA 224 | `results/gridsearch/reevaluacion_v3_AP_finalistas/configs.json` · `..._PA_finalistas/configs.json` |
| Configs corregidas AP/PA 64 | `results/gridsearch/reevaluacion_v3_AP_64_finalistas/configs.json` · `..._PA_64_finalistas/configs.json` |
| Tablas de score | `resumen_configs.csv` e `informe.md` en cada carpeta de reevaluación |
| Configs de producción | `src/preprocessing/baricentro_pipeline/config.py` (`CFG_POR_VISTA`) |
| Corrección de grupos | `results/gridsearch/CORRECCION_GRUPOS_V3.md` |
| Resumen consolidado previo | `results/gridsearch/MEJORES_HIPERPARAMETROS.md` |

## 7. Candidato v4 (2026-12-05, pendiente de aprobación)

Repetición de solo 8a/8b con `dens_rel` como criterio principal y muestra de
`Lung Opacity` con pares del mismo rango de edad. **No reemplaza aún** la
configuración de producción: se lleva a la reunión del 2026-12-07.

| Vista | `reg` | CLAHE (clip, grid) | `dens_rel` (v3 → v4) | `error_dens_rel` (v3 → v4) |
|:---:|---:|:---:|---:|---:|
| **AP 224** | 0.003 → **0.002** | (1.0, 8) → **(1.5, 4)** | 0.850 → **0.958** | 0.150 → **0.056** |
| **PA 224** | 0.005 → **0.003** | (0.5, 4) → **(0.5, 4)** | 0.798 → **0.932** | 0.202 → **0.112** |

Detalle, tablas por etapa y comando de reproducción:
`results/gridsearch/INFORME_V4_DENS_REL.md`. Corridas:
`results/gridsearch/v4_AP/` y `results/gridsearch/v4_PA/`.

