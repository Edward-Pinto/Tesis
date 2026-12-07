# Decisiones del proyecto (registro)

## 2026-12-02 — Paso 1 (congelar estado actual)
- Fecha: 2026-12-02 (miércoles). Reunión con director: 2026-12-07 (lunes).
- Estado de partida (referencia): partición, manifiesto (versión anterior), preprocesamiento a 224×224, grid search v3 corregido y GPU funcionando. Generación por lotes **en pausa**.
- Respaldos realizados (copia, no mover):
  - `results/gridsearch/` -> `results/_backup_2026-12-02_gridsearch_inspeccion_visual/gridsearch/`
  - `results/inspeccion_visual/` -> `results/_backup_2026-12-02_gridsearch_inspeccion_visual/inspeccion_visual/`
- Regla: **no se regenera** `data/processed/particion.csv`.
- Configuración vigente (producción, 224×224) según `src/preprocessing/baricentro_pipeline/config.py` (`CFG_POR_VISTA`) y `HIPERPARAMETROS_GRIDSEARCH.md`:
  - **AP 224 (cfg 6)**: `step7='gamma'`, `gamma=0.7`, `eps=1e-4`, `mascara='elipse'`, `reg=0.003`, `metodo='sinkhorn'`, `variante_bary='debiased'`, `pesos='aleatorios'`, `peso_min=0.2`, `escala_salida='suma_pre'`, `clahe_clip=1.0`, `clahe_grid=8`. Ruta paso 7: `data/processed/Final_preprocessed/step_7/gamma/AP/datos` (junto a `registro/`).
  - **PA 224 (cfg 0)**: `step7='invertida'`, `gamma=0.7`, `eps=1e-3`, `mascara='elipse'`, `reg=0.005`, `metodo='sinkhorn'`, `variante_bary='debiased'`, `pesos='aleatorios'`, `peso_min=0.2`, `escala_salida='suma_pre'`, `clahe_clip=0.5`, `clahe_grid=4`. Ruta paso 7: `data/processed/Final_preprocessed/step_7/invertida/PA/datos` (junto a `registro/`).
- Verificación (Paso 1): los valores anteriores coinciden con `HIPERPARAMETROS_GRIDSEARCH.md` (sección 1). Nota: en `config.py` el comentario indica AP usa `step7='gamma'` con `eps=1e-4` (cfg 6) y el AP viejo `eps=1e-3` quedó archivado como referencia histórica.
- Pendiente a confirmar en disco (acción si difiere): el `step_7` de AP en disco debe corresponder a cfg 6 (`eps=0.0001`, `reg=0.003`). Si no corresponde, rehacer solo el paso 7 de AP antes de generar (según plan).  
  - **Estado en esta fecha (2026-12-02):** no se inspeccionó el contenido del directorio `data/processed/Final_preprocessed/step_7/gamma/AP/datos` ni se verificó hashes de archivos en esta sesión; queda como verificación pendiente (Verificación Paso 1 abierta).

## 2026-12-04 — Pasos 5 y 6 (edad unificada y manifiesto v2 solo neumonía)

- Fecha: 2026-12-04 (jueves). Reunión con director: 2026-12-07 (lunes).
- **Paso 5 (edades).** Se unificaron los intervalos de edad a cuatro grupos: `0-19`, `20-39`, `40-59`, `60+`. El último grupo fusiona los antiguos `60-79` y `80+` porque el número de casos de `80+` era demasiado bajo para emparejar por edad sin perder casi todos los pares. Se regeneraron `data/processed/edades_pacientes.csv`, `results/conteos_edad_vista.md`, `src/preprocessing/generar_manifiesto_pares.py` y el plan.
- **Paso 6 (manifiesto v2).** Se agrega `src/preprocessing/generar_manifiesto_pares_v2.py`, que genera `data/processed/manifiesto_pares_v2.csv`:
  - Solo `Lung Opacity`; solo `train` con `val_reservada == False`; mismo `vista` y mismo `grupo_edad` dentro de cada par; pesos en `[0,2; 0,8]`; pares únicos; niveles anidados `N = 100, 500, 1000` con cuota acumulativa (1 par por imagen elegible, proporción 1:1).
  - **Emparejamiento por vecino más cercano.** Se usa la imagen de intensidad final (masa → `masa_a_intensidad` con `suma_pre` → `clahe_comun` por vista) y se extraen embeddings de 4096 dimensiones con **AlexNet preentrenada en ImageNet** (`torchvision.models.alexnet`, capa `classifier[0:2]`, L2-normalizados). La similitud es el coseno entre embeddings. Se eligió AlexNet (y no ResNet50) porque sus pesos ya están cacheados en la máquina y permiten trabajar sin conexión; el pipeline queda parametrizado para cambiar de red.
  - Se agregan las columnas `grupo_edad`, `similitud_fuentes` (SSIM entre las distribuciones `.npy` de las fuentes, misma definición del análisis por terciles), `similitud_embedding` (coseno usado para emparejar) y `esquema`.
  - Resultado: **1.000 pares** (N=100: 99, N=500: 401, N=1000: 500; acumulados 99 / 500 / 1.000). El único déficit está en N=100, PA `0-19` (2 imágenes → 1 par máximo); se recupera en N=500. Cero errores de verificación. El máximo de participaciones de una misma imagen es 7, por relajación del tope de diversidad cuando la celda es pequeña.
  - El manifiesto anterior `data/processed/manifiesto_pares.csv` **no se toca** (2.998 pares, todas las clases).
- **Experimento 30 similitud vs 30 azar.** `data/processed/manifiesto_experimento_similitud_vs_azar.csv`: 30 pares por similitud y 30 al azar, cada par al azar comparte celda (`vista × grupo_edad`) y pesos con su par por similitud. Media de similitud de embedding: 0,9823 (similitud) vs 0,9184 (azar); diferencia apareada 0,0639 (IC 95% 0,0498–0,08). SSIM de fuentes: 0,8245 vs 0,7167. La inspección ciega y las métricas del paso 2 sobre ambos brazos quedan pendientes para la reunión.
- **Reportes.** `results/manifiesto_pares_v2.md` y `data/processed/manifiesto_pares_v2_reporte.json`. Cache de embeddings: `data/processed/embeddings_alexnet_lung_opacity.npz`.
- **Nota.** El manifiesto v2 está listo para generar sintéticas; para ello `generar_sinteticas_lotes.py` debe invocarse con `--manifiesto data/processed/manifiesto_pares_v2.csv` (su valor por defecto sigue siendo el manifiesto anterior).

## 2026-12-05 — Repetición de 8a/8b con `dens_rel` y muestra por edad (v4)

- Fecha: 2026-12-05 (viernes). Reunión con director: 2026-12-07 (lunes).
- **Motivo.** Cerrar la limitación de `REPUNTUACION_V4.md`: `dens_rel` se usaba solo como señal agregada por vista/resolución. Ahora se calcula por configuración y entra al puntaje.
- **Métrica.** `calidad_grid.evaluar_posproceso` calcula `dens_rel_generada`, `dens_rel_euclid`, `dens_ref`, `delta_dens_rel_vs_euclid` y `error_dens_rel = |dens_rel_generada − 1|`, con el mismo detector para baricentro y euclidiano (`metricas_extra`: Canny relativo, `sigma=1.0`, `k_alto=0.30`, `k_bajo=0.15`, máscara elíptica).
- **Muestra.** Nuevo modo `MUESTRA_POR_EDAD`: solo `Lung Opacity`, solo `train` sin `val_reservada`, y cada par dentro del mismo `intervalo_edad`; AP y PA se corren por separado. Muestra v4: 32 imágenes (8 por rango `0-19/20-39/40-59/60+`), 12 pares por iteración, semillas 42 y 43. Verificación: 0 de 1.104 pares con rangos de edad distintos.
- **Puntaje v4.** Pesos: `error_dens_rel` 0.50, `error_nitidez_rel` 0.20, `SSIM_vs_fuentes` 0.10, `PSNR_vs_fuentes` 0.05, `BRISQUE` 0.00. Las etapas 2-7 se congelan con `--partir-de` en las ganadoras corregidas v3 (AP cfg 6, PA cfg 0) y solo se recorren 8a/8b.
- **Desempate corregido.** El umbral entre semillas ahora usa desviaciones normalizadas por el rango de cada métrica y ponderadas como en el score, no unidades crudas. Antes, una std de PSNR (~1.4) declaraba empate contra un `score` 0–1 y podía devolver la configuración cacheada; en PA elegía `reg=0.005` en lugar de `0.003`.
- **Resultado AP.** `reg=0.002`, `clahe_clip=1.5`, `clahe_grid=4` (antes 0.003 / 1.0 / 8). `dens_rel` 0.850→0.958; `error_dens_rel` 0.150→0.056; `nitidez_rel` 0.942→0.986; SSIM 0.854→0.859; PSNR 23.00→23.26.
- **Resultado PA.** `reg=0.003`, `clahe_clip=0.5`, `clahe_grid=4` (antes 0.005 / 0.5 / 4). `dens_rel` 0.798→0.932; `error_dens_rel` 0.202→0.112; `nitidez_rel` 0.962→1.070; SSIM 0.776→0.770; PSNR 19.52→19.61.
- **Costo.** Baricentro 2.73→4.02 s (AP) y 2.14→3.51 s (PA) por par a 224×224. Corrida completa (con caché): ~8 min AP y ~10 min PA.
- **Lectura.** `dens_rel` cambia la decisión y favorece `reg` menor en ambas vistas. En PA el baricentro sigue algo suave (`dens_rel` 0.932); el óptimo estaría entre `reg=0.002` y `0.003`. La malla es gruesa y la muestra chica: es una adaptación, no un óptimo fino.
- **Reporte.** `results/gridsearch/INFORME_V4_DENS_REL.md`. Artefactos en `results/gridsearch/v4_AP/`, `results/gridsearch/v4_PA/` y `results/gridsearch/v4_partida/`.
- **Pendiente.** Decidir en la reunión si se adopta `reg=0.002` (AP) y `0.003` (PA) para producción, y si conviene un refinamiento de `reg` alrededor de 0.0025 en PA.
- **No se tocó** `data/processed/manifiesto_pares.csv` (2.998 filas, 2026-12-01); los entregables del Paso 6 siguen intactos (v2 con 1.000 pares).

