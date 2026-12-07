# Análisis por terciles (Paso 3) — similitud entre fuentes

Definición: `sim_fuentes_ab = SSIM(fuenteA_paso7, fuenteB_paso7)` (normalizado [0,1]). Terciles globales sobre 120 pares.

Métricas reportadas:
- `Δdens_rel = dens_rel_euc - dens_rel_bary` (de `metricas_extra_pares.csv`).
- `ΔSSIM_bary−euc_vs_fuentes` = columna `delta_SSIM_vs_euclid_ref` de `pares.csv` (si está disponible).

IC 95% por bootstrap (1000 remuestreos, seed=0) sobre la media.

| Tercil | n | sim_fuentes_ab mean [IC95%] | mean Δdens_rel(euc−bary) [IC95%] | mean ΔSSIM(bary−euc vs fuentes) [IC95%] |
|---|---:|---:|---:|---:|
| T1_baja_sim | 40 | 0.5476 [0.5269,0.5677] | 0.1113 [0.0380,0.1968] | -0.0681 [-0.0773,-0.0591] |
| T2_media_sim | 40 | 0.6801 [0.6704,0.6907] | 0.0472 [-0.0000,0.0996] | -0.0605 [-0.0741,-0.0485] |
| T3_alta_sim | 40 | 0.7993 [0.7868,0.8137] | 0.0490 [0.0048,0.0913] | -0.0373 [-0.0492,-0.0267] |

## Por vista/resolución (resumen rápido)

- AP 64: mean Δdens_rel=-0.0753 [-0.1037,-0.0461] (n=30)
- AP 224: mean Δdens_rel=0.1591 [0.1303,0.1910] (n=30)
- PA 64: mean Δdens_rel=-0.0957 [-0.1264,-0.0668] (n=30)
- PA 224: mean Δdens_rel=0.2886 [0.2316,0.3477] (n=30)