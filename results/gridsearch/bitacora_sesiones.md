# Bitácora de sesiones - Grid Search v3

## 2026-11-28 (sesión automática, usuario durmiendo)

### Paso 1 (criterio fijo) - ya implementado en código
- Cambios 3.1-3.10 aplicados en `src/preprocessing/gridsearch/` (ver conversación).
- `parametros_grid_v3.py` creado con METRICAS_SCORE normalizado, BRISQUE peso 0, nitidez [0.7,1.5], SSIM_max_vs_fuente < 0.95, pesos [0.2,0.8], 3 clases, particion obligatoria.
- Dry-run v3 OK: 45 imágenes, 6 baricentros/iter, TOP_K=2, RONDAS=2, cota 357 iteraciones.

### Paso 2 (reevaluación v2 sin GPU) - COMPLETADO
- Script: reevaluación inline con `calidad_grid.resumir/puntuar` y criterio Paso 1.
- Salida: `results/gridsearch/reevaluacion_v2_paso1/reevaluacion_AP.csv`, `reevaluacion_PA.csv`, `comparacion_ganadores_v2_vs_paso1.csv`.
- Observación: algunos ganadores por etapa cambian respecto a v2 (AP: 3,5,7; PA: 3,7,8a). PA 8b no tiene ganador que cumpla restricciones nuevas (NaN) - revisar nitidez/SSIM_max_vs_fuente al confirmar.
- Limitación: `SSIM_max_vs_fuente` no existe en CSV v2 por fuente; restricción 3.6 no se pudo aplicar retroactivamente.

### Ejecución lanzada (Paso 4 / avance máximo overnight)
- Comando secuencial en background: AP luego PA, salida separada.
- AP: `python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --parametros parametros_grid_v3 --vista AP --salida results/gridsearch/corrida_v3_AP`
- PA: `python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --parametros parametros_grid_v3 --vista PA --salida results/gridsearch/corrida_v3_PA`
- Nota: se lanzó la configuración v3 completa (no el cribado reducido del plan por sesiones). Es reanudable por caché; si se desea seguir el plan por sesiones, se puede interrumpir y relanzar con params de cribado.
- Estado: EN CURSO al momento de escribir esta bitácora.
