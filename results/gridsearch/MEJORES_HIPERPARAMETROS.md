# Mejores hiperparámetros del grid search

Documento consolidado generado a partir de los archivos `mejores_parametros.json` de cada corrida
y de las reevaluaciones corregidas de la v3. Rutas relativas a `E:\Tesis`. No reemplaza a los JSON
originales: solo los resume en un único lugar.

## Resultados finales (grid search v3 corregido)

Fuente: carpetas `reevaluacion_v3_{AP,PA[,64]}_finalistas/`. Se corrigió la colisión de índices
de grupos entre clases (ver `CORRECCION_GRUPOS_V3.md`) y se reevaluaron la ganadora v3, la
baseline y los sobrevivientes de la última ronda de cada etapa: 3 semillas × 18 pares por
configuración, con caché nueva. **No se rehicieron las 357 iteraciones completas.**

| Corrida | Ganador v3 | Ganador corregido | ¿Cambió? | Score | SSIM fuentes | ΔSSIM vs euclid | Nitidez rel |
|---|---:|---:|:---:|---:|---:|---:|---:|
| `corrida_v3_AP` (AP 224) | cfg 0 | **cfg 6** | sí | 0.7601 | 0.8375 | −0.0344 | 0.914 |
| `corrida_v3_PA` (PA 224) | cfg 0 | cfg 0 | no | 0.9956 | 0.8198 | −0.0714 | 0.943 |
| `corrida_v3_AP_64` (AP 64) | cfg 0 | **cfg 1** | sí | 1.0000 | 0.7614 | −0.0624 | 1.076 |
| `corrida_v3_PA_64` (PA 64) | cfg 0 | cfg 0 | no | 0.5000 | 0.7863 | −0.0649 | 1.136 |

> El `score` está normalizado dentro de cada reevaluación: solo es comparable entre
> configuraciones de la misma fila, no entre corridas. El ΔSSIM (baricentro − euclidiano) es
> negativo en las cuatro ganadoras: el promedio euclidiano es más similar a las fuentes. Esto
> no decide por sí solo el criterio clínico; ver `results/inspeccion_visual/INFORME_INSPECCION.md`.

### Configuración ganadora corregida — AP 224 (cfg 6)

```json
{"2": {"thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1, "size": null, "max_black_after": 0.15, "min_kept": 0.35}, "3": {"umbral_sat": 0.99, "area_max_frac": 0.005, "area_min_px": 3, "dilatacion": 5, "radio_inpaint": 5, "metodo": "telea", "usar_tophat": false, "tophat_kernel": 15, "tophat_umbral": 0.25, "max_frac_mascara": 0.02}, "4": {"tamano": 224}, "5": {"p_bajo": 0.5, "p_alto": 99.5, "ignorar_fondo": false}, "6": {"sigma": 2.5}, "7": {"variante": "gamma", "gamma": 0.7, "eps": 0.0001, "mascara": "elipse", "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08}, "8a": {"reg": 0.003, "reg_equivalente": false, "metodo": "sinkhorn", "variante_bary": "debiased", "tamano_grupo": 2, "pesos": "aleatorios", "peso_min": 0.2, "stop_thr": 0.0001, "num_iter_max": 200000, "stab_thr": null}, "8b": {"escala_salida": "suma_pre", "percentil_escala": 99.5, "clahe_clip": 1.0, "clahe_grid": 8}}
```

### Configuración ganadora corregida — PA 224 (cfg 0)

```json
{"2": {"thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1, "size": null, "max_black_after": 0.15, "min_kept": 0.35}, "3": {"umbral_sat": 0.995, "area_max_frac": 0.005, "area_min_px": 3, "dilatacion": 5, "radio_inpaint": 5, "metodo": "telea", "usar_tophat": true, "tophat_kernel": 15, "tophat_umbral": 0.25, "max_frac_mascara": 0.02}, "4": {"tamano": 224}, "5": {"p_bajo": 0.5, "p_alto": 99.8, "ignorar_fondo": true}, "6": {"sigma": 2.5}, "7": {"variante": "invertida", "gamma": 0.7, "eps": 0.001, "mascara": "elipse", "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08}, "8a": {"reg": 0.005, "reg_equivalente": false, "metodo": "sinkhorn", "variante_bary": "debiased", "tamano_grupo": 2, "pesos": "aleatorios", "peso_min": 0.2, "stop_thr": 0.0001, "num_iter_max": 200000, "stab_thr": null}, "8b": {"escala_salida": "suma_pre", "percentil_escala": 99.5, "clahe_clip": 0.5, "clahe_grid": 4}}
```

### Configuración ganadora corregida — AP 64 (cfg 1)

```json
{"2": {"thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1, "size": null, "max_black_after": 0.15, "min_kept": 0.35}, "3": {"umbral_sat": 0.99, "area_max_frac": 0.005, "area_min_px": 3, "dilatacion": 5, "radio_inpaint": 5, "metodo": "telea", "usar_tophat": false, "tophat_kernel": 15, "tophat_umbral": 0.25, "max_frac_mascara": 0.02}, "4": {"tamano": 64}, "5": {"p_bajo": 0.5, "p_alto": 99.5, "ignorar_fondo": false}, "6": {"sigma": 2.0}, "7": {"variante": "invertida", "gamma": 0.7, "eps": 0.0001, "mascara": "elipse", "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08}, "8a": {"reg": 0.003, "reg_equivalente": false, "metodo": "sinkhorn", "variante_bary": "debiased", "tamano_grupo": 2, "pesos": "aleatorios", "peso_min": 0.2, "stop_thr": 0.0001, "num_iter_max": 200000, "stab_thr": null}, "8b": {"escala_salida": "suma_pre", "percentil_escala": 99.5, "clahe_clip": 1.0, "clahe_grid": 8}}
```

### Configuración ganadora corregida — PA 64 (cfg 0)

```json
{"2": {"thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1, "size": null, "max_black_after": 0.15, "min_kept": 0.35}, "3": {"umbral_sat": 0.99, "area_max_frac": 0.005, "area_min_px": 3, "dilatacion": 5, "radio_inpaint": 5, "metodo": "telea", "usar_tophat": false, "tophat_kernel": 15, "tophat_umbral": 0.25, "max_frac_mascara": 0.02}, "4": {"tamano": 64}, "5": {"p_bajo": 0.5, "p_alto": 99.5, "ignorar_fondo": false}, "6": {"sigma": 2.0}, "7": {"variante": "invertida", "gamma": 0.7, "eps": 0.0001, "mascara": "elipse", "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08}, "8a": {"reg": 0.005, "reg_equivalente": false, "metodo": "sinkhorn", "variante_bary": "debiased", "tamano_grupo": 2, "pesos": "aleatorios", "peso_min": 0.2, "stop_thr": 0.0001, "num_iter_max": 200000, "stab_thr": null}, "8b": {"escala_salida": "suma_pre", "percentil_escala": 99.5, "clahe_clip": 1.0, "clahe_grid": 8}}
```

Las tablas completas de configuraciones evaluadas están en `resumen_configs.csv` y `informe.md`
de cada carpeta `reevaluacion_v3_*_finalistas/`. Los `id`s de cfg referencian `configs.json`.

## Resultados finales (corrida 2, grilla v2)

Fuente: `results/gridsearch/corrida_v2_AP/mejores_parametros.json` y
`results/gridsearch/corrida_v2_PA/mejores_parametros.json` (idénticos a las copias en
`archivo_corridas_v2_final_20261121_010608/`).

Protocolo: muestra de 10 imágenes, semilla 42, 2 pares por iteración, 224×224, backend GPU,
BRISQUE activo. Puntaje = `+SSIM_vs_fuentes +PSNR_vs_fuentes -BRISQUE_generada -error_nitidez_rel`,
con restricciones de tasa de válidos ≥ 0.90, convergencia ≥ 0.50 y cobertura de pares ≥ 0.75.
Búsqueda por etapas (TOP_K=1, 1 ronda).

### Cambios respecto del baseline

| Etapa | Parámetro | AP (mejor) | PA (mejor) | Baseline |
|---|---|---|---|---|
| 2 | `thr` | **0.08** | 0.05 | 0.05 |
| 3 | `dilatacion` | **7** | 5 | 5 |
| 3 | `metodo` | **ns** | telea | telea |
| 3 | `usar_tophat` | **True** | **True** | False |
| 3 | `tophat_umbral` | **0.35** | 0.25 | 0.25 |
| 3 | `umbral_sat` | 0.99 | **0.995** | 0.99 |
| 5 | `p_alto` | **99.8** | **99.8** | 99.5 |
| 6 | `sigma` | **3.0** | **3.0** | 2.0 |
| 7 | `variante` | invertida | invertida | invertida |
| 7 | `mascara` | elipse | elipse | elipse |
| 7 | `eps` | 0.0001 | **0.001** | 0.0001 |
| 7 | `suavidad` | 0.08 | **0.15** | 0.08 |
| 8a | `metodo` | sinkhorn | sinkhorn | sinkhorn |
| 8a | `reg` | 0.003 | **0.001** | 0.003 |
| 8a | `pesos` | **aleatorios** | **aleatorios** | uniformes |
| 8b | `clahe_clip` | **0.5** | **0.5** | 1.0 |
| 8b | `clahe_grid` | **4** | 8 | 8 |

Etapas 4 (`tamano=224`) y 8b (`escala_salida=suma_pre`, `percentil_escala=99.5`) sin cambios.
El resto de los parámetros de cada etapa se mantuvieron en sus valores por defecto.

### Configuración completa — AP

```json
{
  "2": {"thr": 0.08, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1, "size": null, "max_black_after": 0.15, "min_kept": 0.35},
  "3": {"umbral_sat": 0.99, "area_max_frac": 0.005, "area_min_px": 3, "dilatacion": 7, "radio_inpaint": 5, "metodo": "ns", "usar_tophat": true, "tophat_kernel": 15, "tophat_umbral": 0.35, "max_frac_mascara": 0.02},
  "4": {"tamano": 224},
  "5": {"p_bajo": 0.5, "p_alto": 99.8, "ignorar_fondo": false},
  "6": {"sigma": 3.0},
  "7": {"variante": "invertida", "gamma": 0.7, "eps": 0.0001, "mascara": "elipse", "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.08},
  "8a": {"reg": 0.003, "reg_equivalente": false, "metodo": "sinkhorn", "tamano_grupo": 2, "pesos": "aleatorios", "peso_min": 0.2, "stop_thr": 0.0001, "num_iter_max": 200000, "stab_thr": null},
  "8b": {"escala_salida": "suma_pre", "percentil_escala": 99.5, "clahe_clip": 0.5, "clahe_grid": 4}
}
```

### Configuración completa — PA

```json
{
  "2": {"thr": 0.05, "min_frac": 0.02, "margin": 0.01, "max_trim": 0.1, "size": null, "max_black_after": 0.15, "min_kept": 0.35},
  "3": {"umbral_sat": 0.995, "area_max_frac": 0.005, "area_min_px": 3, "dilatacion": 5, "radio_inpaint": 5, "metodo": "telea", "usar_tophat": true, "tophat_kernel": 15, "tophat_umbral": 0.25, "max_frac_mascara": 0.02},
  "4": {"tamano": 224},
  "5": {"p_bajo": 0.5, "p_alto": 99.8, "ignorar_fondo": false},
  "6": {"sigma": 3.0},
  "7": {"variante": "invertida", "gamma": 0.7, "eps": 0.001, "mascara": "elipse", "cy": 0.5, "cx": 0.5, "ry": 0.46, "rx": 0.42, "suavidad": 0.15},
  "8a": {"reg": 0.001, "reg_equivalente": false, "metodo": "sinkhorn", "tamano_grupo": 2, "pesos": "aleatorios", "peso_min": 0.2, "stop_thr": 0.0001, "num_iter_max": 200000, "stab_thr": null},
  "8b": {"escala_salida": "suma_pre", "percentil_escala": 99.5, "clahe_clip": 0.5, "clahe_grid": 8}
}
```

### Métricas de la mejor configuración

| Métrica | AP (mejor / baseline) | PA (mejor / baseline) |
|---|---:|---:|
| SSIM vs fuentes | 0.9197 / 0.8609 | 0.7791 / 0.6789 |
| PSNR vs fuentes | 25.94 / 23.84 | 21.69 / 18.78 |
| BRISQUE generada | 83.91 / 76.00 | 47.61 / 67.86 |
| Nitidez relativa | 0.9916 / 0.9187 | 2.9668 / 1.2067 |
| Error nitidez rel. | 0.0085 / 0.0848 | 1.0875 / 0.2745 |
| Tiempo (s) | 3.47 / 3.32 | 13.33 / 3.85 |
| Iteraciones | 269 / 274 | 1064 / 319 |

> La mejor configuración PA reduce BRISQUE pero eleva la nitidez relativa (2.97); en AP el SSIM
> es mayor que en PA. No son valores comparables entre vistas sin el mismo protocolo de evaluación.

## Corrida 1 (histórica, grilla original)

Fuente: `results/gridsearch/verificacion_csv/mejores_parametros.json` (AP, 49 iteraciones).
Fue superada por la corrida 2 AP en SSIM vs fuentes (0.8609 → 0.9197).

| Etapa | Mejor |
|---|---|
| 2 | `thr=0.05`, `margin=0.01` (defaults) |
| 3 | `dilatacion=5`, `umbral_sat=0.99` |
| 4 | `tamano=224` |
| 5 | `p_bajo=0.5`, `p_alto=99.5` |
| 6 | `sigma=2.0` |
| 7 | `variante=invertida`, `mascara=elipse`, `eps=1e-4` |
| 8a | `metodo=sinkhorn`, `reg=0.003`, `pesos=uniformes` |
| 8b | `clahe_clip=1.0`, `clahe_grid=8`, `escala_salida=suma_pre` |

## Cómo aplicar los resultados

```bash
python src/preprocessing/run_all.py --desde-gridsearch results/gridsearch/corrida_v2_AP
python src/preprocessing/run_all.py --desde-gridsearch results/gridsearch/corrida_v2_PA
```

Los archivos de origen (`mejores_parametros.json`, `comandos_mejor_config.txt`, `resumenes/` y
`gridsearch.log`) siguen en cada carpeta de corrida. Para detalles de rutas y respaldos, ver
`INDICE_RESULTADOS.md`.
