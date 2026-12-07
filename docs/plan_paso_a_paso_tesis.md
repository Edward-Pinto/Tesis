# Plan paso a paso — Baricentros de Wasserstein en radiografías de tórax (RSNA)

**Fecha de elaboración:** miércoles 2 de diciembre de 2026
**Reunión con el director:** lunes 7 de diciembre de 2026
**Estado de partida:** partición, manifiesto (versión anterior), preprocesamiento a 224×224, grid search v3 corregido y GPU funcionando. Generación por lotes **en pausa**.

---

## 0. Qué cambió con la retroalimentación del profe

| Observación | Consecuencia práctica |
|---|---|
| El SSIM contra las fuentes favorece por construcción al promedio euclidiano | Hay que cambiar el criterio de comparación y re-puntuar los finalistas |
| El baricentro pierde más cuando las fuentes se parecen poco | Hay que emparejar por similitud (sección 9.3 del plan de ajuste) y probarlo |
| Inspección visual ciega antes del 7 de diciembre | Paneles sin rótulo, orden aleatorio, llenar `pares.csv` |
| Pendiente del 23 de noviembre: agrupar por edad y generar solo para neumonía | Rehacer el manifiesto de pares |

**Regla de oro:** no se genera nada a escala hasta cerrar los pasos 1 a 5. El script de shards que ya está diseñado se reutiliza sin cambios de fondo.

---

## Mapa general

| Fase | Pasos | Cuándo |
|---|---|---|
| A. Preparar la reunión | 1 a 6 | 2 al 6 de dic |
| B. Reunión | 7 | 7 de dic |
| C. Generación | 8 a 11 | Después de la reunión |
| D. Entrenamiento y evaluación | 12 a 15 | Después de C |
| E. Cierre | 16 a 17 | Final |

---

# FASE A — Preparar la reunión del 7 de diciembre

## Paso 1. Congelar el estado actual (30 min)

**Qué hacer**
1. Respaldar `results/gridsearch/` y `results/inspeccion_visual/` (copiar, no mover).
2. Anotar en `docs/decisiones.md` la fecha, la configuración vigente (AP 224 cfg 6, PA 224 cfg 0) y que `particion.csv` no se regenera.
3. Confirmar que el `step_7` de AP en disco corresponde a la cfg 6 (`eps=0.0001`, `reg=0.003`). Si no, rehacer solo el paso 7 de AP antes de generar (ya lo habían identificado).

**Verificación:** el hash de configuración de AP y PA en `config.py` coincide con `HIPERPARAMETROS_GRIDSEARCH.md`.

---

## Paso 2. Nuevas métricas que sí castigan el contorno doble (medio día)

**Por qué:** el promedio euclidiano minimiza la suma ponderada de distancias cuadráticas a las fuentes, y el SSIM contra las fuentes se comporta de forma cercana a esa lógica. No sirve para decidir entre las dos técnicas. Sirve solo como dato descriptivo.

**Métricas a implementar** (en `src/preprocessing/gridsearch/metricas_extra.py`):

1. **Densidad de bordes relativa**
   - Mapa de bordes de la sintética y de cada fuente (gradiente o Canny con umbral fijo, el mismo para todas).
   - `dens_rel = densidad_bordes(sintética) / promedio ponderado(densidad_bordes(fuentes))`.
   - Interpretación: cerca de 1 = una sola anatomía; claramente mayor que 1 = estructuras duplicadas.
2. **Segmentación anatómica** (opcional, si da el tiempo)
   - Segmentador preentrenado de tórax (por ejemplo `torchxrayvision`; verifiquen qué estructuras trae y cómo descarga los pesos).
   - Contar componentes conexas y área de clavículas y campos pulmonares en fuentes y sintéticas.
3. **Realismo frente a las reales**
   - Más adelante, el AUC real-vs-sintética del paso 10.

**Qué hacer con ellas**
1. Calcular las métricas para los **120 pares de la inspección**, para baricentro y euclidiano.
2. **Re-puntuar los finalistas** del grid search (AP/PA 224 y 64) agregando estas métricas y bajando el peso del SSIM y PSNR contra fuentes.
3. Comparar el ranking nuevo con el vigente.
   - Si el ganador no cambia: se documenta y se sigue.
   - Si cambia (por ejemplo gana un `reg` menor): repetir solo la etapa 8a/8b con el puntaje nuevo.

**Verificación:** una tabla con `dens_rel` baricentro vs euclidiano, por vista, con media, desviación e intervalo de confianza. Revisar a mano el par 002 de AP 224: el euclidiano debe mostrar `dens_rel` alto.

**Entregable clave:** `results/gridsearch/REPUNTUACION_V4.md`.

**Implementación (2026-12-05).** Se repitieron solo las etapas 8a/8b con `dens_rel` por configuración (`error_dens_rel` con peso 0.50) sobre una muestra de `Lung Opacity` con pares del mismo rango de edad y vistas separadas. Resultado: AP `reg=0.002` + CLAHE `1.5/4` y PA `reg=0.003` + CLAHE `0.5/4`, con `dens_rel` 0.850→0.958 (AP) y 0.798→0.932 (PA). Detalle en `results/gridsearch/INFORME_V4_DENS_REL.md`; candidato pendiente de aprobación en la reunión del 2026-12-07.

---

## Paso 3. Análisis por tercil con intervalos (2 h)

**Qué hacer**
1. Calcular la similitud entre las dos fuentes de cada par (por ejemplo SSIM entre fuentes ya preprocesadas).
2. Dividir los 120 pares en terciles de similitud.
3. En cada tercil calcular ΔSSIM y también Δ`dens_rel` (baricentro − euclidiano).
4. Intervalos de confianza por bootstrap (1.000 remuestreos) en cada tercil.

**Cómo leerlo**
- La brecha de ΔSSIM crece cuando las fuentes difieren, pero eso también lo predice el sesgo del SSIM. No concluir que el baricentro "falla" solo por eso.
- Si Δ`dens_rel` favorece al baricentro en todos los terciles, es un argumento mucho más sólido.

**Entregable:** tabla y figura de terciles en `results/inspeccion_visual/`.

---

## Paso 4. Inspección visual ciega (1 a 2 días)

### 4.1 Construcción de los paneles

Script `src/inspeccion/crear_paneles_ciegos.py`:

1. Leer los 120 pares y sus imágenes (fuente A, fuente B, baricentro, euclidiano).
2. Para cada par, asignar al azar cuál es X y cuál es Y (semilla fija).
3. Panel: **Fuente A | Fuente B | X | Y**, sin ningún rótulo que revele el método.
4. Nombres anonimizados (`panel_001.png` …) y orden barajado.
5. Guardar la **clave** (`clave.csv`: panel → par, qué es X, qué es Y) en un archivo aparte que nadie abre hasta terminar.
6. Agregar unos 10 paneles repetidos con X e Y intercambiados, para medir la consistencia de quien califica.

### 4.2 Calificación

- **Cada integrante califica por separado**, sin conversar durante la calificación.
- Usar las columnas que ya trae `pares.csv`. Si faltan, agregar:

| Columna | Valores |
|---|---|
| `panel` | id anónimo |
| `preferida` | X / Y / empate |
| `contorno_doble_X`, `contorno_doble_Y` | 0 / 1 |
| `anatomia_plausible_X`, `anatomia_plausible_Y` | 1 a 3 |
| `artefactos` | ninguno / halo / ruido / borde duplicado / otro |
| `comentario` | texto libre |

- Criterios sugeridos: costillas, silueta cardiaca, diafragma, clavículas, bordes duplicados, halos, ruido amplificado.

### 4.3 Análisis

1. Abrir la clave y desanonimizar.
2. Tasa de preferencia por baricentro, euclidiano y empate (con intervalo de confianza).
3. Acuerdo entre los dos calificadores (kappa de Cohen) y consistencia en los paneles repetidos.
4. Tasa de contorno doble por método.
5. Resultado por vista (AP y PA) y por tercil de similitud.

**Aclaración para el documento:** es una inspección preliminar **no clínica**. La validación clínica queda fuera del alcance.

**Entregable:** `pares.csv` lleno, `clave.csv` y un resumen en `results/inspeccion_visual/RESULTADOS_CIEGOS.md`.

---

## Paso 5. Edad, vista y rango de edad (medio día)

**Qué hacer**
1. Leer los encabezados DICOM de las 26.684 imágenes sin cargar los píxeles.

```python
import pydicom, pandas as pd
from pathlib import Path

filas = []
for p in Path("data/raw/stage_2_train_images").glob("*.dcm"):
    ds = pydicom.dcmread(p, stop_before_pixels=True)
    filas.append({
        "patientId": p.stem,
        "edad": ds.get("PatientAge"),
        "sexo": ds.get("PatientSex"),
        "vista": ds.get("ViewPosition"),
    })
pd.DataFrame(filas).to_csv("data/processed/metadatos_dicom.csv", index=False)
```

2. Limpiar edades (convertir a entero y descartar valores imposibles o ausentes).
3. Definir rangos de edad mirando los conteos reales. Rangos definitivos: `0-19`, `20-39`, `40-59`, `60+` (se fusionaron `60-79` y `80+` en un único `60+` para evitar celdas pequeñas, especialmente en PA).
4. Tabla de conteos **vista × rango de edad** para `Lung Opacity`, solo en `train` y con `val_reservada == False`, y también restringida a `rango_clase <= 100`, `<= 500` y `<= 1000`.
5. Si alguna celda queda con muy pocas imágenes (por ejemplo menos de 10 a N=100), fusionar rangos adyacentes.

**Verificación:** el cruce con `particion.csv` no pierde ni duplica pacientes.

**Entregable:** `metadatos_dicom.csv` y `results/conteos_edad_vista.md`.

---

## Paso 6. Nuevo manifiesto de pares: solo neumonía, por edad y por similitud (1 día)

**Reglas**
1. Solo clase `Lung Opacity` (neumonía, a confirmar con el director).
2. Mismo `vista` y mismo rango de edad dentro de cada par.
3. Solo `train` y `val_reservada == False`. Nunca prueba ni validación reservada.
4. Pesos en [0,2; 0,8]; un par no se repite; niveles anidados por `rango_clase` (`nivel_n` y `rango_max`).
5. Dentro de cada celda (vista × edad), **emparejar por vecino más cercano** en el espacio de características de una red preentrenada (por ejemplo embeddings de ResNet50) o por similitud de máscara pulmonar.
6. Agregar al manifiesto: `grupo_edad`, `similitud_fuentes` y `esquema` (`similitud` o `azar`).

**Experimento pequeño de emparejamiento (para el profe)**
- 30 pares por similitud contra 30 pares al azar, con **los mismos pesos y la misma celda**.
- Inspección ciega y métricas del paso 2 sobre ambos grupos.
- Pregunta que responde: ¿emparejar por similitud mejora `dens_rel`, plausibilidad y preferencia?

**Cálculo de tamaño**
- Contar cuántos pares de `Lung Opacity` caben por nivel (N = 100, 500, 1000) con proporción 1:1. El total será una fracción de los 2.998 anteriores y la generación será más corta (el tiempo por par fue de unos 2 a 3,5 s en la GTX 1650).

**Entregable:** `data/processed/manifiesto_pares_v2.csv` (el anterior se conserva sin tocar).

**Implementación (2026-12-04).** Generado con `src/preprocessing/generar_manifiesto_pares_v2.py`. Emparejamiento por coseno entre embeddings AlexNet (pesos ImageNet, capa `classifier[0:2]`) de la imagen de intensidad final (masa → intensidad → CLAHE por vista); se añaden `grupo_edad`, `similitud_fuentes` (SSIM entre fuentes), `similitud_embedding` y `esquema`. Total: 1.000 pares (N=100: 99, N=500: 401, N=1000: 500; el déficit de 1 par en N=100 corresponde a PA 0-19 con solo 2 imágenes y se recupera en N=500). El experimento 30 similitud vs 30 azar quedó en `data/processed/manifiesto_experimento_similitud_vs_azar.csv`; el reporte en `results/manifiesto_pares_v2.md` y `data/processed/manifiesto_pares_v2_reporte.json`.

---

# FASE B — Reunión

## Paso 7. Reunión con el director (lunes 7 de diciembre)

**Llevar**
1. El argumento del SSIM (por qué no discrimina) y la re-puntuación de finalistas.
2. Resultados de la inspección ciega con intervalos y acuerdo entre calificadores.
3. Terciles con intervalos, y el experimento similitud vs azar.
4. Conteos por edad y vista, y el borrador del nuevo manifiesto.

**Preguntas para cerrar**
1. ¿"Neumonía" es la clase `Lung Opacity`?
2. ¿El clasificador sigue siendo de 3 clases, o pasa a ser binario (neumonía / no neumonía)? Esto afecta F1 y Recall y el cambio 7 del anteproyecto.
3. Si solo se aumenta `Lung Opacity`: el aumento tradicional (B) y el euclidiano (E) también se aplican solo a esa clase y hasta el mismo número total de imágenes.
4. Rangos de edad definitivos.
5. Valores de N y número de semillas.
6. ¿Se adopta la validación 60/10/30 (`val_reservada`)?
7. Criterio de paso: ¿qué resultado de la inspección permite escalar?

**Registrar** las decisiones en `docs/decisiones.md` con fecha.

---

# FASE C — Generación (después de la reunión)

## Paso 8. Cerrar configuración de producción

1. Aplicar la re-puntuación (si cambió algún finalista, actualizar `CFG_POR_VISTA`).
2. Fijar por vista (224):

| Parámetro | AP 224 | PA 224 |
|---|---|---|
| `step_7` | gamma / AP | invertida / PA |
| `reg` | 0,003 | 0,005 |
| `variante_bary` | debiased | debiased |
| `metodo` | sinkhorn | sinkhorn |
| `escala_salida` | suma_pre | suma_pre |
| CLAHE | clip 1,0, grid 8 | clip 0,5, grid 4 |

3. Para respetar el CLAHE de cada vista: llamar a `masa_a_intensidad()` y luego `clahe_comun(x, clip, grid)`, sin usar el CLAHE global de `config.py`.
4. Fijar iteraciones: `numItermax=300`, `stopThr=0` (la diferencia con la versión convergida fue de ~1e-7 en la prueba).

## Paso 9. Script de generación por shards

Crear `src/preprocessing/generar_sinteticas_lotes.py`:

1. Leer `manifiesto_pares_v2.csv` y filtrar pendientes (estado **derivado** de los shards existentes; no reescribir el manifiesto).
2. Mapear vista a carpeta de `step_7`.
3. Calcular el baricentro, aplicar posproceso y CLAHE por vista.
4. Guardar `data/processed/sinteticas/shard_XXXX.npz` con: imágenes `uint8`, `pair_id`, `img_a`, `img_b`, `clase`, `vista`, `grupo_edad`, `nivel_n`, pesos, tiempo, iteraciones, error de marginales, suma, parámetros y **hash de configuración**.
5. Idempotente: si el shard existe y el hash coincide, se omite.
6. Escribir `manifiesto.json` de la corrida (POT, torch, CUDA, configuración, tiempos, errores).
7. Política de shards: por nivel (N=100 primero) para poder entrenar el nivel pequeño sin esperar a los demás.

**Orden de arranque**
1. Shard de prueba de 32 a 64 pares.
2. Comprobar que un par del shard coincide con el cálculo individual (tolerancia pequeña).
3. Si coincide, generar el nivel N=100 completo y seguir con 500 y 1000.

## Paso 10. Control de calidad automático

Descartar y registrar si:
- hay NaN o infinitos;
- el error de marginales supera el umbral;
- la nitidez relativa está fuera de [0,7; 1,5];
- el SSIM con alguna fuente supera 0,95 (copia);
- el rango de intensidad es anómalo;
- `dens_rel` supera un umbral definido con los resultados del paso 2.

**Reportar** la tasa de descarte por vista y rango de edad (si pasa de 10 a 15 %, revisar parámetros).

**Prueba real vs sintética:** clasificador sencillo; si el AUC ronda 1,0, las sintéticas tienen un "estilo" que el clasificador podría usar como atajo.

## Paso 11. Medición de costo computacional

Es el objetivo específico 1:
1. Tiempo por baricentro a 224×224 (ya medido en la prueba real).
2. Rehacer la cadena a 64×64 con su configuración (AP 64 cfg 1, PA 64 cfg 0) y medir tiempos con repeticiones.
3. Tabla de tiempo vs resolución con media y desviación.

> El 64×64 completo no existe todavía: lo que hay en `results/gridsearch/.../work` es solo la muestra del grid search.

---

# FASE D — Entrenamiento y evaluación

## Paso 12. Exportar reales y armar las versiones

**Antes de exportar reales, corregir `exportar_reales.py`:**
- filtrar por `particion` (no `split`);
- aplicar el CLAHE de cada vista, no el global.

**Regla:** reales y sintéticas pasan por la misma cadena final.

**Versiones por cada N:**

| Versión | Contenido |
|---|---|
| A. Sin aumento | Solo las N reales |
| B. Tradicional | Reales + transformaciones hasta igualar el total de C |
| C. Wasserstein | Reales + baricentros |
| D. Combinado | Baricentros como base + transformaciones tradicionales |
| E. Referencia | Reales + promedio euclidiano |

**Regla:** B, C, D y E con el **mismo número total** de imágenes de entrenamiento y aplicando el aumento a la misma clase.

## Paso 13. Entrenamiento

1. ResNet50 (o EfficientNet-B0) con pesos de ImageNet y ajuste fino.
2. Entrada: replicar a 3 canales y normalizar con media y desviación de ImageNet.
3. Hiperparámetros idénticos en todas las versiones; parada temprana sobre validación (`val_reservada`), nunca sobre prueba.
4. Pesos de clase o muestreo balanceado, igual en todas.
5. 3 semillas por configuración si es viable.
6. Registrar todo en MLflow y guardar predicciones en `results/predicciones/<version>_n<N>_seed<S>.csv`.

## Paso 14. Evaluación

1. Métricas en prueba: exactitud, F1 y Recall (macro y por clase; decir cuál promedio se usa y destacar `Lung Opacity`).
2. Bootstrap (1.000 a 2.000 remuestreos) para intervalos de confianza.
3. McNemar entre cada par de versiones, con corrección por comparaciones múltiples (Holm).
4. Tablas por N con métrica, intervalo y p corregido.
5. Curva de métrica vs N por versión (resultado central del escenario de escasez).
6. Brecha entrenamiento-validación para hablar de sobreajuste.

## Paso 15. Análisis de resultados

1. Responder la pregunta central: ¿mejora el baricentro frente al aumento tradicional?
2. Si las diferencias no son significativas, reportarlo con intervalos y conclusiones prudentes.
3. Discutir por qué el baricentro puede ser mejor o peor, usando inspección visual, `dens_rel`, AUC real-vs-sintética y el efecto del emparejamiento.

---

# FASE E — Cierre

## Paso 16. Actualizar el anteproyecto

Cambios pendientes (de la tabla de 15 cambios del plan de ajuste), más los nuevos:

| # | Cambio |
|---|---|
| 1 | Dataset: 26.684 imágenes etiquetadas (no 30.000) |
| 2 | Fase 1: partición 70/30 por `patientId` y validación separada |
| 3 | Fase 2: tres versiones aumentadas + control sin aumento + referencia euclidiana |
| 4 | Escenario de escasez (N por clase) e igualdad de imágenes entre versiones |
| 5 | Pesos en [0,2; 0,8]; emparejamiento por clase, vista, **rango de edad** y **similitud** |
| 6 | Subfase de preprocesamiento (etapas 2 a 8b) y regla de misma cadena para reales y sintéticas |
| 7 | Recall y F1 en 3 clases (o binario, según decisión del director) |
| 8 | McNemar con corrección de Holm |
| 9 | Objetivo 1: costo a 64×64 y 224×224, reajuste de `reg` |
| 10 | Objetivo 4: comparar también con euclidiano y sin aumento |
| 11 | Cronograma con las nuevas actividades |
| 12 | Referencia [22]: autores (Barkat et al.) coherentes con el texto |
| 13 | Referencia [15]: aclarar que es de imágenes 3D y se cita solo como antecedente de difusión |
| 14 | Limitaciones: muestra pequeña para el preprocesamiento, una sola base de datos, sin validación clínica |
| 15 | Palabras clave en español alineadas con el abstract |
| 16 (nuevo) | Justificar por qué el SSIM contra fuentes no se usa como criterio de decisión |
| 17 (nuevo) | Describir el alcance "solo neumonía" y la agrupación por edad |

## Paso 17. Lista de verificación final

- [ ] Estado actual respaldado y decisiones registradas
- [ ] Métricas de contorno doble implementadas y finalistas re-puntuados
- [ ] Terciles con intervalos de confianza
- [ ] Inspección ciega completa, con clave guardada aparte y acuerdo entre calificadores
- [ ] Metadatos DICOM extraídos y rangos de edad definidos
- [ ] Manifiesto v2 (solo `Lung Opacity`, vista + edad + similitud, sin prueba ni validación reservada)
- [ ] Experimento similitud vs azar documentado
- [ ] Reunión del 7 de diciembre y decisiones registradas
- [ ] Script de shards idempotente con hash de configuración
- [ ] Un par del shard coincide con el cálculo individual
- [ ] Control de calidad y tasa de descarte reportadas
- [ ] Tiempos a 64×64 y 224×224
- [ ] `exportar_reales.py` corregido
- [ ] Versiones B a E con el mismo número total de imágenes
- [ ] Entrenamiento con hiperparámetros idénticos y semillas en MLflow
- [ ] Bootstrap, McNemar con Holm y curvas por N
- [ ] Anteproyecto actualizado

---

## Riesgos y respuesta

| Riesgo | Qué hacer |
|---|---|
| El baricentro no supera al euclidiano en la inspección ciega | Revisar `reg`, sigma y emparejamiento; si persiste, reportarlo con honestidad (es un resultado válido) |
| Pocas imágenes por celda de edad a N=100 | Fusionar rangos de edad o relajar la similitud dentro de la vista |
| Aumentar solo una clase confunde técnica con rebalanceo | Aplicar el tradicional y el euclidiano a la misma clase y hasta el mismo total |
| El clasificador distingue reales de sintéticas con facilidad | Revisar la cadena de preprocesamiento y la distribución de intensidades |
| Tiempo de cómputo alto | Reducir proporción de sintéticas, limitar N y documentarlo como parte del costo |
| Diferencias no significativas | Reportar intervalos y conclusiones prudentes |
