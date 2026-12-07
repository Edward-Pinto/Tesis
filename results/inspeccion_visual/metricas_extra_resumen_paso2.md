# Métricas extra (Paso 2) — densidad de bordes relativa

Fuente: `results/inspeccion_visual/metricas_extra_pares.csv`. Parámetros Canny por defecto de `metricas_extra.py` (umbral relativo, sigma=1.0, k_alto=0.30, k_bajo=0.15, máscara elíptica). Métricas calculadas sobre imágenes **finales** (PNG de inspección: fuentes/baricentro/euclidiano post-proceso).

## Resumen por vista/resolución (media ± DE)

| vista | res | n | dens_rel bary (mean±sd) | dens_rel euc (mean±sd) | Δ(dens_rel euc−bary) (mean±sd) |
|---|---:|---:|---:|---:|---:|
| AP | 64 | 30 | 1.0678 ± 0.0817 | 0.9925 ± 0.0490 | -0.0753 ± 0.0840 |
| AP | 224 | 30 | 0.8615 ± 0.0934 | 1.0205 ± 0.0489 | 0.1591 ± 0.0878 |
| PA | 64 | 30 | 1.0938 ± 0.0791 | 0.9981 ± 0.0516 | -0.0957 ± 0.0838 |
| PA | 224 | 30 | 0.7625 ± 0.1280 | 1.0511 ± 0.0882 | 0.2886 ± 0.1647 |

## IC 95% (bootstrap, 1000 remuestreos) sobre medias

| vista | res | mean dens_rel bary [IC95%] | mean dens_rel euc [IC95%] | mean Δ(euc−bary) [IC95%] |
|---|---:|---:|---:|---:|
| AP | 64 | 1.0678 [1.0398,1.0975] | 0.9925 [0.9748,1.0112] | -0.0753 [-0.1045,-0.0481] |
| AP | 224 | 0.8615 [0.8284,0.8933] | 1.0205 [1.0028,1.0374] | 0.1591 [0.1320,0.1927] |
| PA | 64 | 1.0938 [1.0657,1.1236] | 0.9981 [0.9799,1.0164] | -0.0957 [-0.1258,-0.0644] |
| PA | 224 | 0.7625 [0.7196,0.8076] | 1.0511 [1.0203,1.0841] | 0.2886 [0.2320,0.3493] |

## Verificación manual solicitada (plan): par 002 AP 224

- **par_id/grupo_idx:** AP_224_002 / grupo_idx=1. Fuentes: `d3d0536b-d0e8-4e2a-a803-03c7d42d454d`, `3188960a-9044-4c39-b74d-71b289d857d2`; pesos (0.30,0.70).
- dens_rel_bary = **0.8445**, dens_rel_euc = **1.0270**, Δ(euc−bary) = **0.1824**.
- Conclusión: el **euclidiano muestra dens_rel mayor** que el baricentro en este par (coincide con lo esperado por el plan).