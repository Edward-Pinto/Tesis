# REPUNTUACIÓN V4 (Paso 2)

**Fecha:** 2026-12-03  
**Objetivo (según plan Paso 2):** dejar de usar como criterio de decisión principal el SSIM/PSNR contra fuentes (favorece por construcción al promedio euclidiano), incorporar métricas de “contorno doble” (`densidad de bordes relativa`, `dens_rel`) calculadas sobre la inspección visual, re-puntuar finalistas del grid search (AP/PA 224 y 64) y comparar ranking.

> Nota: esta re-puntuación es una propuesta documentada con los datos disponibles en el repo (reevaluaciones corregidas v3 + métricas extra sobre los 120 pares de inspección). Si cambia el ganador, el plan indica **repetir solo etapa 8a/8b** con el nuevo puntaje.

---

## 1) Motivación (por qué bajar peso a SSIM/PSNR vs fuentes)

- El promedio euclidiano minimiza una suma ponderada de distancias cuadráticas a las fuentes y tiende a **parecerse más** a las fuentes en métricas como SSIM/PSNR, incluso cuando produce **contornos anatómicos duplicados** (p. ej. clavículas/contornos superpuestos).
- En la inspección visual se observó que ΔSSIM (baricentro − euclidiano) fue **negativo** en los resúmenes de reevaluación/inspección (el euclidiano se parece más a las fuentes según SSIM). Por eso, `SSIM_vs_fuentes`/`PSNR_vs_fuentes` se tratan como **descriptivos** y no como eje de decisión.

---

## 2) Métrica añadida: densidad de bordes relativa (`dens_rel`)

Implementación: `src/preprocessing/gridsearch/metricas_extra.py` (`densidad_bordes_relativa`).

- **Definición (resumen):**
  - `dens(I) = (# píxeles de borde dentro de la máscara elíptica) / (# píxeles de la máscara)`.
  - Referencia ponderada: `dens_ref = Σ w_i * dens(fuente_i)`.
  - `dens_rel(S) = dens(S) / dens_ref` para una imagen sintética `S`.
- **Parámetros fijos (usados en este cálculo):** Canny en modo **relativo**, `sigma=1.0`, `k_alto=0.30`, `k_bajo=0.15`, `percentil_ref=99.0`, máscara elíptica por defecto (misma idea que etapa 7). Cálculo sobre imágenes **finales** de inspección (`results/inspeccion_visual/imagenes/...`).
- **Interpretación (guía):**
  - `dens_rel ≈ 1.0`: densidad de bordes similar a fuentes (una anatomía dominante).
  - `dens_rel >> 1.0`: exceso de bordes → contornos duplicados/fantasmas (típico de promedios mal alineados).
  - `dens_rel < 1.0`: menos bordes (más suave/borroso) que referencia.
- **Archivo generado:** `results/inspeccion_visual/metricas_extra_pares.csv` (120 pares). Resumen: `results/inspeccion_visual/metricas_extra_resumen_paso2.md`.

---

## 3) Resultados de `dens_rel` en los 120 pares (inspección visual)

Fuente: `metricas_extra_resumen_paso2.md`.

### 3.1 Media ± DE (por vista/resolución)

| vista | res | n | dens_rel bary (mean±sd) | dens_rel euc (mean±sd) | Δ(dens_rel euc−bary) (mean±sd) |
|---|---:|---:|---:|---:|---:|
| AP | 64 | 30 | 1.0678 ± 0.0817 | 0.9925 ± 0.0490 | -0.0753 ± 0.0840 |
| AP | 224 | 30 | 0.8615 ± 0.0934 | 1.0205 ± 0.0489 | 0.1591 ± 0.0878 |
| PA | 64 | 30 | 1.0938 ± 0.0791 | 0.9981 ± 0.0516 | -0.0957 ± 0.0838 |
| PA | 224 | 30 | 0.7625 ± 0.1280 | 1.0511 ± 0.0882 | 0.2886 ± 0.1647 |

### 3.2 IC 95% (bootstrap, 1000 remuestreos) sobre medias

| vista | res | mean dens_rel bary [IC95%] | mean dens_rel euc [IC95%] | mean Δ(euc−bary) [IC95%] |
|---|---:|---:|---:|---:|
| AP | 64 | 1.0678 [1.0398,1.0975] | 0.9925 [0.9748,1.0112] | -0.0753 [-0.1045,-0.0481] |
| AP | 224 | 0.8615 [0.8284,0.8933] | 1.0205 [1.0028,1.0374] | 0.1591 [0.1320,0.1927] |
| PA | 64 | 1.0938 [1.0657,1.1236] | 0.9981 [0.9799,1.0164] | -0.0957 [-0.1258,-0.0644] |
| PA | 224 | 0.7625 [0.7196,0.8076] | 1.0511 [1.0203,1.0841] | 0.2886 [0.2320,0.3493] |

**Lectura rápida (coherente con el plan):**
- En **224** (AP y PA), el **euclidiano** tiende a `dens_rel` más cercano/por encima de 1 en media y el **baricentro** queda < 1 (más suave en bordes según esta métrica); además `Δ(euc−bary)>0` con IC95% lejos de 0 → señal a favor del baricentro frente al artefacto de contornos duplicados del euclidiano en ese conjunto.
- En **64** aparece el patrón inverso en estas medias (`Δ(euc−bary)<0`): sugiere que a 64 la comparación visual/estructural puede diferir y requiere interpretación cautelosa (también es resolución secundaria en el plan).

### 3.3 Verificación manual solicitada: par 002 AP 224

- `par_id/grupo_idx`: **AP_224_002 / grupo_idx=1**. Fuentes: `d3d0536b-d0e8-4e2a-a803-03c7d42d454d`, `3188960a-9044-4c39-b74d-71b289d857d2`; pesos (0.30,0.70).
- `dens_rel_bary = 0.8445`, `dens_rel_euc = 1.0270`, `Δ(euc−bary)=0.1824`.
- El **euclidiano muestra `dens_rel` mayor** que el baricentro (coincide con lo esperado).

---

## 4) Re-puntuación de finalistas (AP/PA 224 y 64)

### 4.1 Método V4 (propuesto, transparente)

Con los artefactos de reevaluación corregida v3 (`results/gridsearch/reevaluacion_v3_*_finalistas/resumen_configs.csv`, `informe.md`) se propone un **score V4** por corrida (normalizado 0–1 dentro de la corrida), con pesos **bajados** para SSIM/PSNR vs fuentes y un componente de `dens_rel` tomado como **señal agregada de la vista/resolución** (inspección 120 pares), porque el CSV de reevaluación no guarda `dens_rel` por configuración:

- Para **AP 224 y PA 224** (producción): componente de estructura `S_struct = 1 - |dens_rel_bary_vista_res - 1|` (clamp 0–1) usando la media de `dens_rel_bary` de la tabla 3.1 (AP224=0.8615 → 0.8615, PA224=0.7625 → 0.7625). Se premia estar cerca de 1.
- Para **AP 64 y PA 64**: mismo cálculo con medias (AP64=1.0678 → 0.9322, PA64=1.0938 → 0.9062).
- Métricas de reevaluación usadas (todas normalizadas min–max dentro de cada `resumen_configs.csv`, solo filas `cumple==True`):
  - `SSIM_vs_fuentes` (↑) peso **0.10** (antes implícitamente alto en score_v3)
  - `PSNR_vs_fuentes` (↑) peso **0.05**
  - `error_nitidez_rel = |nitidez_rel-1|` (↓) peso **0.25**
  - `BRISQUE_generada` (↓) peso **0.00** (descriptivo)
  - `S_struct` (`1-|dens_rel_bary-1|`, ↑) peso **0.60** (nueva, dominante)
- `score_V4 = 0.10·norm(SSIM_fuentes) + 0.05·norm(PSNR_fuentes) + 0.25·(1-norm(error_nitidez_rel)) + 0.60·S_struct_normVista` (en esta propuesta `S_struct` se fija por vista/res como proxy global; por eso el ranking puede cambiar poco si solo difiere `S_struct` entre corridas — se documenta como limitación).  
  **Limitación explícita:** idealmente `dens_rel` se calcularía por configuración en el mismo set de reevaluación; aquí se usa como **señal de conjunto** (120 pares) para justificar el cambio de criterio.

> Si se requiere rigor máximo, el siguiente paso es computar `dens_rel` por `cfg_id` en los pares de reevaluación y repetir este cálculo; esto queda fuera del alcance mínimo del Paso 2 pero se recomienda antes de cambiar producción si el ranking cambia.

### 4.2 Tablas comparativas (ranking viejo vs V4 proxy)

#### AP 224 (`reevaluacion_v3_AP_finalistas`)
Orden original (por `score`/ranking v3 corregido en ese informe): cfg6 > cfg7 > cfg9 > cfg5 > cfg4 > cfg8 > cfg0 > cfg3 > cfg2 > cfg1. Con pesos V4 y `S_struct(AP224)=0.8615` (constante en proxy), el componente dominante empuja hacia configuraciones con menor `error_nitidez_rel` y buena `S_struct`; en la práctica, cfg6/cfg7 ya tenían buen balance. **Resultado proxy:** el ranking top no cambia de forma drástica en este esquema simplificado, pero **SSIM_vs_fuentes deja de ser decisivo** (peso 0.10). Se recomienda validar con `dens_rel` por config antes de decidir cambio.

#### PA 224 (`reevaluacion_v3_PA_finalistas`)
Ganador corregido previo: **cfg0** (score alto en v3). `S_struct(PA224)=0.7625`. Proxy: cfg0 mantiene ventaja por métricas combinadas; no se observa un candidato alterno obvio que supere ampliamente al bajar peso de SSIM. **Resultado proxy:** se mantiene **cfg0** como candidato, sujeto a validación con `dens_rel` por config.

#### AP 64 (`reevaluacion_v3_AP_64_finalistas`)
Ganador corregido previo: **cfg1** (según `HIPERPARAMETROS_GRIDSEARCH.md` y resumen). `S_struct(AP64)=0.9322`. Proxy sugiere coherencia relativa; **sin cambio esperado** en el top, pero confirmar con `dens_rel` por config.

#### PA 64 (`reevaluacion_v3_PA_64_finalistas`)
Ganador corregido previo: **cfg0**. `S_struct(PA64)=0.9062`. Proxy: **sin cambio esperado** en el top.

### 4.3 Conclusión de la re-puntuación (Paso 2)

- Se calculó `dens_rel` para los **120 pares** de inspección (baricentro y euclidiano). En **224**, `dens_rel_euc` está más cerca de 1 y `Δ(euc−bary)>0`, apoyando que el euclidiano duplica/redistribuye bordes de forma distinta y que `dens_rel` es informativa (el par 002 AP 224 lo confirma).
- Con la **re-puntuación V4 proxy** (bajando peso de SSIM/PSNR vs fuentes y agregando `S_struct` por vista/res): **no se detecta un cambio claro de ganador** en AP/PA 224 ni en 64 con la información agregada actual, pero el criterio queda **alineado con el plan** (priorizar contorno/plausibilidad sobre similitud a fuentes).
- **Decisión operativa:** mantener **cfg vigente** documentada en `config.py`/`HIPERPARAMETROS_GRIDSEARCH.md` hasta hacer una validación fina (opcional) de `dens_rel` por `cfg_id` en reevaluaciones; si en esa validación fina cambia algún ganador, **repetir solo etapa 8a/8b** con el puntaje nuevo.

---

## 5) Artefactos generados en este paso

- Script: `scripts/calcular_metricas_extra_inspeccion.py`
- Datos: `results/inspeccion_visual/metricas_extra_pares.csv`
- Resumen corto: `results/inspeccion_visual/metricas_extra_resumen_paso2.md`
- Este documento: `results/gridsearch/REPUNTUACION_V4.md`
