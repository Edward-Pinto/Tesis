# Plan paso a paso: ajuste del flujo al anteproyecto

Para analisis de este documento, fue creado tomando de base estos dos documentos:
- E:\Tesis\results\gridsearch\INDICE_RESULTADOS.md
- E:\Tesis\results\gridsearch\INFORME_FLUJO.md

Baricentros de Wasserstein para aumento de datos en radiografías de tórax (RSNA) · Noviembre de 2026

## 1. Cómo usar este documento

Cada paso indica **qué hacer**, **qué cambiar respecto a lo que ya tienes** y **cómo verificar que quedó bien**. Están en el orden en que deben ejecutarse. El orden importa: el split va primero, el preprocesamiento después y el baricentro al final, y solo sobre entrenamiento.

**Actualización: dos decisiones en dos tiempos.** El split base 70/30 se hace ahora. La validación (esquema 60/10/30) y los tamaños de escasez N se deciden con el director cuando los datos y los baricentros estén listos, y se aplican al entrenar. Para no regenerar nada después, el split lleva dos columnas, `val_reservada` y `rango_clase`, y cada par del manifiesto guarda el rango de sus imágenes (secciones 2.1, 3.5, 4.4 y 9).

**Orden general:**

1. Congelar decisiones de diseño
2. Hacer el split (prueba, validación, entrenamiento)
3. Definir el escenario de escasez (submuestreo)
4. Corregir el criterio del grid search
5. Repetir el grid search con la muestra y el puntaje corregidos
6. Inspección visual de baricentros
7. Preprocesar todas las imágenes con la misma cadena
8. Construir el manifiesto de pares
9. Generar baricentros por lotes
10. Control de calidad de las sintéticas
11. Armar las cuatro versiones del conjunto de entrenamiento
12. Entrenar los modelos
13. Evaluar y comparar
14. Actualizar el documento del anteproyecto

---

## 2. Paso 0 · Congelar decisiones de diseño

Antes de tocar código, deja escritas estas decisiones (en un archivo `docs/decisiones.md` o en el README). Varias requieren confirmación con tu director.

| Decisión | Valor recomendado | Por qué |
| --- | --- | --- |
| Fuente de datos | Solo `stage_2_train_images/` (26,684 imágenes con etiqueta) | La carpeta `stage_2_test_images/` no tiene etiquetas públicas |
| Unidad de partición | `patientId` | Evita que un paciente quede en dos particiones |
| Proporciones | 70% entrenamiento / 30% prueba, y validación tomada del entrenamiento | Tu anteproyecto no contempla validación y la necesitas |
| Semilla global | 42 (la misma del grid search) | Reproducibilidad |
| Escenario de escasez | Submuestreo a N imágenes por clase (por ejemplo 100, 500 y 1,000) | La pregunta de investigación habla de datos escasos y 18,700 imágenes no lo son |
| Resoluciones | 64×64 y 224×224 | Lo exige el objetivo específico 1 |
| Comparaciones | Sin aumento, tradicional, Wasserstein, combinado, más una referencia de promedio euclidiano | La referencia euclidiana respalda tu argumento central |
| Pesos del baricentro | Restringidos a [0.2, 0.8] | Evita copias casi idénticas de una fuente |

**Verificación:** director informado y de acuerdo con el submuestreo y la validación, porque afectan el alcance.

### 2.1 Decisiones que se toman en dos tiempos

El split 70/30 y la generación de baricentros no dependen de la validación ni de N, siempre que el split deje preparado lo que cada decisión necesitaría.

| Decisión | Se hace ahora | Se decide con el director | Mecanismo que evita rehacer trabajo |
| --- | --- | --- | --- |
| Escasez (N por clase) | Orden aleatorio fijo de las imágenes dentro de cada clase | Valores de N y número de semillas | Columna `rango_clase` |
| Validación (60/10/30) | Reserva estratificada del 10-15% del entrenamiento, excluida de la generación | Si se adopta, su tamaño y si es fija o por subconjunto | Columna `val_reservada` |

Si el director aprueba ambas, solo se filtra. Si rechaza la validación, las imágenes reservadas vuelven al entrenamiento (se les asigna un `rango_clase` al final, sin alterar los subconjuntos ya definidos) y solo se pierde una fracción pequeña de candidatas para el baricentro. Si rechaza el submuestreo, `rango_clase` no se usa; en ese caso hay que cambiar la redacción del problema y del objetivo general, que hablan de escasez.

---

## 3. Paso 1 · Split (el siguiente paso real)

### 3.1 Qué hacer

1. Leer `stage_2_detailed_class_info.csv` y quedarte con **una fila por `patientId`**. En RSNA hay filas repetidas por paciente porque cada caja delimitadora genera una fila. La etiqueta de clase es única por paciente.
2. Verificar que cada paciente tenga una sola clase (`Normal`, `No Lung Opacity / Not Normal`, `Lung Opacity`).
3. Hacer el split 70/30 **estratificado por clase**, con semilla 42. Como hay una fila por paciente, la estratificación ya cumple la agrupación.
4. Del 70% de entrenamiento, marcar una validación reservada (10-15%), también estratificada. No es definitiva: depende de la decisión con el director (sección 2.1) y, mientras tanto, no se usa para generar baricentros.
5. Guardar un único CSV con `patientId`, clase y partición.

### 3.2 Cambios respecto a lo que tienes

- **Crear** `data/processed/particion.csv`. Hoy no existe, y por eso el grid search tomó imágenes de todas las carpetas.
- **No usar** `stage_2_test_images/`.
- **Agregar** la columna `particion` con valores `train` y `test` (split base 70/30), más `val_reservada` y `rango_clase` (sección 3.5). La partición `val` definitiva se crea solo si el director aprueba el esquema 60/10/30.

### 3.3 Esquema sugerido

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
df = (pd.read_csv('data/raw/stage_2_detailed_class_info.csv')
        .drop_duplicates('patientId'))

# Split base 70/30
train, test = train_test_split(
    df, test_size=0.30, stratify=df['class'], random_state=SEED)
train = train.assign(particion='train')
test = test.assign(particion='test', val_reservada=False, rango_clase=-1)

# Validación reservada (decisión 2, pendiente con el director)
_, val_idx = train_test_split(
    train.index, test_size=0.15, stratify=train['class'], random_state=SEED)
train['val_reservada'] = train.index.isin(val_idx)

# Rango aleatorio dentro de cada clase (decisión 1, pendiente)
rng = np.random.default_rng(SEED)
train['rango_clase'] = -1
for _, g in train[~train['val_reservada']].groupby('class'):
    train.loc[g.index, 'rango_clase'] = rng.permutation(len(g)) + 1

pd.concat([train, test]).to_csv('data/processed/particion.csv', index=False)
```

### 3.4 Verificaciones

- La intersección de `patientId` entre particiones es vacía.
- Las proporciones de clase son casi iguales en las tres particiones.
- La suma de las tres es igual al número de pacientes únicos.
- El CSV queda guardado y **nunca se vuelve a generar** (si se regenera, cambian los modelos).

### 3.5 Columnas que mantienen abiertas las dos decisiones

Estas dos columnas no cuestan nada ahora y evitan regenerar baricentros después.

- **`val_reservada` (verdadero o falso):** 10-15% del entrenamiento, estratificado por clase y con semilla fija. Mientras no haya decisión, esas imágenes no entran a ningún par ni a ninguna submuestra.
- **`rango_clase` (1, 2, 3…):** permutación aleatoria con semilla fija dentro de cada clase del entrenamiento, sin contar la validación reservada. El subconjunto de N por clase es `rango_clase <= N`, y los subconjuntos quedan anidados.
- **Prueba:** `val_reservada` falso y `rango_clase` = -1. Nunca entra a un par.

**Verificaciones:**

- Las imágenes con `val_reservada` verdadero no tienen rango (valor -1).
- Dentro de cada clase, los rangos van de 1 a su número de imágenes sin repetir.
- El CSV y la semilla no se regeneran. Si se regeneran, cambian los subconjuntos.

---

## 4. Paso 2 · Escenario de escasez

### 4.1 Qué hacer

1. Definir los tamaños de entrenamiento: por ejemplo 100, 500 y 1,000 imágenes por clase.
2. Para cada tamaño, tomar un submuestreo **anidado** (el de 100 está contenido en el de 500, y este en el de 1,000), con semilla fija, y guardar sus IDs en `data/processed/subsets/n{N}_seed{S}.csv`.
3. Si alguna clase tiene menos imágenes que N, usar todas y registrarlo.
4. Repetir con 3 semillas distintas si el tiempo lo permite (esto da variabilidad real a tus intervalos).

### 4.2 Cambios

- **Agregar** el tamaño de entrenamiento como factor del diseño experimental.
- **Mantener** prueba y validación completas, idénticas para todos.

### 4.3 Verificación

Las sintéticas de cada tamaño solo se construirán con imágenes de ese subconjunto. Si generas con las 18,000 y entrenas con 500 por clase, hay fuga de información.

### 4.4 Cómo se aplaza la elección de N

Hasta definir N, no generes los archivos `subsets/n{N}_seed{S}.csv` del punto 4.1: basta con `rango_clase`. El subconjunto de tamaño N es el filtro `rango_clase <= N`.

Para que un solo manifiesto de pares sirva para varios N, los pares se generan por niveles:

1. Define una lista provisional de niveles (por ejemplo 100, 500 y 1,000).
2. Para cada nivel, genera pares solo con imágenes de `rango_clase <= nivel` hasta completar la cuota de ese nivel (proporción 1:1 o 2:1 sobre N reales por clase), sin repetir los pares de los niveles anteriores.
3. Cada par guarda su `nivel_n` y su `rango_max`. Para el tamaño N se usan los pares con `nivel_n <= N`.
4. Si el director cambia los valores de N, se agregan niveles nuevos y se reutilizan los pares ya generados.

Para varias semillas de submuestreo, agrega una columna de rango por semilla (`rango_clase_s2`, `rango_clase_s3`) y genera los pares de cada una por separado, para no mezclar subconjuntos.

Comprueba que el N más pequeño tenga pares suficientes: 100 imágenes por clase permiten hasta 4,950 pares distintos, de sobra para una proporción 1:1 o 2:1.

---

## 5. Paso 3 · Corregir el criterio del grid search

Aplica estos cambios uno por uno en `src/preprocessing/gridsearch/`.

### Cambio 3.1 · Normalizar las métricas del puntaje

- **Problema:** SSIM (0-1), PSNR (~20 dB), BRISQUE (~50-80) y error de nitidez se suman sin normalizar, así que PSNR y BRISQUE dominan.
- **Cambio:** dentro de cada etapa, convertir cada métrica a z-score o a min-max entre las iteraciones evaluadas, y combinar con pesos explícitos.
- **Ejemplo de pesos:** SSIM 0.35, PSNR 0.15, error de nitidez 0.35, BRISQUE 0.05 o 0.
- **Registrar** los pesos en `manifiesto.json`.

### Cambio 3.2 · Quitar o reducir BRISQUE

- **Problema:** BRISQUE está calibrado para imágenes naturales. Tu propio informe muestra que el de las fuentes pasó de 68.8 a 82.1 solo por el preprocesamiento.
- **Cambio:** peso 0 o muy bajo. Reportarlo como métrica descriptiva, no de decisión.

### Cambio 3.3 · Penalizar la nitidez excesiva en ambos sentidos

- **Problema:** la configuración PA quedó con nitidez relativa 2.97 y aun así ganó.
- **Cambio:** usar |nitidez_rel − 1| con tope. Una nitidez 3 veces mayor debe penalizar tanto como una 3 veces menor. Agregar una **restricción dura**: nitidez relativa entre 0.7 y 1.5.

### Cambio 3.4 · Añadir la referencia del promedio euclidiano

- **Cambio:** para cada par, calcular también el promedio píxel a píxel con los mismos pesos y las mismas métricas.
- **Agregar** columnas `*_euclidiano` y un delta baricentro − euclidiano.
- **Uso:** si el baricentro no supera al promedio en estructura y nitidez, el argumento de la tesis se debilita y debes saberlo ahora.

### Cambio 3.5 · Restringir los pesos

- **Problema:** con pesos aleatorios cerca de 0 o 1, la salida es casi una fuente y el SSIM sube artificialmente.
- **Cambio:** muestrear los pesos de una distribución uniforme en [0.2, 0.8] y quitar `pesos` de los parámetros que decide el puntaje. Es una decisión de diseño, no de optimización.
- **Registrar** el peso usado en cada par.

### Cambio 3.6 · Penalizar el parecido excesivo a una fuente

- **Cambio:** agregar una restricción: SSIM contra cualquiera de las fuentes menor que 0.95. Un baricentro que es una copia no aporta diversidad.

### Cambio 3.7 · Más imágenes, más semillas, más rondas

- **Cambio:** pasar de 10 imágenes a 30-50, **solo de la partición `train`** (usa `particion.csv`), con 3 semillas.
- **Reportar** media y desviación estándar por configuración.
- **Aceptar** un ganador solo si supera al segundo por más que la desviación; si no, quedarse con el más barato.
- **Subir** `TOP_K` a 2 o 3 y hacer 2 rondas, porque sigma, `reg` y `eps` interactúan.

### Cambio 3.8 · Hacer que el script use `particion.csv`

- **Cambio:** el grid search debe filtrar por `particion == 'train'` y `val_reservada == False`, y fallar con un error claro si `particion.csv` no existe. Hoy solo emite una advertencia.

### Cambio 3.9 · Muestrear las tres clases

- **Problema:** se ajustó solo con `Neumonia`.
- **Cambio:** incluir imágenes de las tres clases (por ejemplo 10-15 de cada una) y evaluar cada clase por separado. Si los mejores parámetros difieren por clase, decidir si usar un valor común o uno por clase.

### Cambio 3.10 · Reajustar `reg` para 64×64

- **Problema:** la regularización depende de la escala del costo y de la resolución. Lo óptimo a 224 no es válido a 64.
- **Cambio:** repetir al menos las etapas 8a y 8b con resolución 64. Si no hay tiempo, declararlo como limitación.

---

## 6. Paso 4 · Repetir el grid search

1. Hacer respaldo de `results/gridsearch/` actual (no borrar nada).
2. Ejecutar la grilla con los cambios 3.1 a 3.10, una corrida para AP y otra para PA.
3. Comparar los nuevos mejores parámetros con los de v2. Si cambian mucho, esa diferencia es evidencia de que el puntaje anterior era frágil.
4. Guardar los resultados en `results/gridsearch/corrida_v3_AP` y `corrida_v3_PA`.
5. Actualizar el índice de resultados con las nuevas tablas.

**Verificación:** el ganador de cada etapa supera al segundo por un margen mayor que la desviación entre semillas.

---

## 7. Paso 5 · Inspección visual (obligatoria antes de escalar)

1. Generar 30 baricentros AP y 30 PA con la mejor configuración de la v3.
2. Para cada uno, hacer una figura con: fuente A, fuente B, baricentro, promedio euclidiano.
3. Revisar con tu director (idealmente con alguien con criterio clínico) y marcar:
   - estructuras anatómicas conservadas (costillas, silueta cardiaca, diafragma);
   - artefactos (halos, ruido amplificado, bordes duplicados);
   - si la sintética parece una radiografía plausible.
4. Guardar las figuras en `results/inspeccion_visual/`. Sirven además como figuras de la tesis.

**Criterio de paso:** la mayoría de los baricentros se ven claramente mejor que el promedio euclidiano y sin artefactos. Si no, volver al Paso 4.

---

## 8. Paso 6 · Preprocesar con la misma cadena (etapas 2-7)

### 8.1 Qué hacer

Aplicar las etapas 2 a 7 a **todas** las imágenes de las tres particiones (train, val y test).

### 8.2 Cambios

- **Revisar cada etapa:** si opera por imagen (umbral, dilatación, percentiles, sigma), es seguro aplicarla a todo. Si alguna usa estadísticas globales (media, desviación, percentiles del dataset), ajústala **solo con train** y aplica esos valores al resto.
- **Confirmar el sigma:** si el suavizado (sigma = 3) solo se usa para calcular la masa de transporte, está bien. Si se guarda en la imagen que verá el clasificador, pierdes detalle diagnóstico. Separa ambos casos en el código.
- **Misma cadena para reales y sintéticas.** Las etapas de salida (8b: CLAHE, escala) deben aplicarse **igual** a las imágenes reales y a las sintéticas. Si solo las sintéticas pasan por CLAHE, el clasificador aprende el estilo, no la patología.

### 8.3 Verificación

- Mismo tamaño, rango y tipo de dato en las tres particiones.
- Histogramas de intensidad de reales y sintéticas comparables.

---

## 9. Paso 7 · Manifiesto de pares

### 9.1 Qué hacer

Antes de calcular ningún baricentro, generar un CSV `data/processed/manifiesto_pares.csv` con una fila por par:

`pair_id, img_a, img_b, rango_a, rango_b, rango_max, nivel_n, clase, vista, peso_a, peso_b, semilla_par, estado`

### 9.2 Reglas

- Pares siempre de la **misma clase y la misma vista** (AP con AP, PA con PA).
- Imágenes **solo del entrenamiento y con `val_reservada` falso**. Nunca de prueba ni de validación reservada.
- Cada par guarda `rango_a`, `rango_b`, `rango_max` y `nivel_n`. El par es válido para el tamaño N si `nivel_n <= N` (sección 4.4).
- Pesos en [0.2, 0.8].
- Un par no se repite.
- Cantidad de sintéticas por nivel: 1:1 o 2:1 respecto a las N reales de cada clase. Fija esa proporción y úsala en todos los experimentos.

### 9.3 Mejora recomendada: emparejar por similitud

Mezclar al azar dos tórax de tamaños muy distintos genera anatomías poco plausibles. Empareja con vecinos cercanos (por ejemplo, vecinos en el espacio de características de la red preentrenada o por forma de la máscara pulmonar), como hace LAMBO. Compara después ambos esquemas en un experimento pequeño.

---

## 10. Paso 8 · Generación del baricentro por lotes

### 10.1 Diseño

1. Leer el manifiesto y dividirlo en **shards** de tamaño fijo (por ejemplo 256 pares).
2. Para cada shard, calcular los baricentros en un lote en GPU (Sinkhorn con el kernel gaussiano separable, en torch).
3. Escribir cada shard a `data/processed/sinteticas/shard_0001.npz` con las imágenes, los `pair_id` y las métricas de control.
4. **Idempotencia:** si el shard ya existe y está completo, omitirlo. Así puedes reanudar tras una interrupción.
5. Registrar tiempo por baricentro a 64×64 y a 224×224 (insumo del objetivo específico 1).

### 10.2 Cambios respecto al flujo actual

- Dejar de iterar par por par con convergencia propia. En lote, usar un **número fijo de iteraciones** y guardar el error de marginales final por par.
- Guardar `.npz` por shard en lugar de miles de PNG.
- Registrar la semilla de cada par para reproducir cualquier imagen.
- Registrar el dispositivo, la versión de POT/torch y la configuración usada en un `manifiesto.json` por corrida.

### 10.3 Verificación

Un shard calculado en lote debe coincidir (dentro de tolerancia) con el cálculo individual de la misma pareja.

---

## 11. Paso 9 · Control de calidad automático

Para cada sintética, descartar y registrar si:

- contiene NaN o infinitos;
- la masa no se conserva (error de marginales sobre un umbral);
- la nitidez relativa queda fuera de [0.7, 1.5];
- el SSIM contra alguna fuente supera 0.95 (copia);
- el rango de intensidad es anómalo.

Reportar la **tasa de descarte** por clase y por vista. Si pasa de 10-15%, revisar parámetros.

**Prueba adicional recomendada:** entrenar un clasificador sencillo real-vs-sintética. Si su AUC ronda 1.0, las sintéticas tienen un "estilo" detectable y el clasificador de patología podría aprender el atajo.

---

## 12. Paso 10 · Armar las cuatro versiones (más la referencia)

Para cada tamaño N de escasez, construir:

| Versión | Contenido |
| --- | --- |
| A. Sin aumento | Solo las N reales por clase |
| B. Tradicional | Reales más transformaciones (rotación hasta 15°, volteo horizontal, brillo/contraste, recorte y redimensionamiento) hasta igualar el número de imágenes de C |
| C. Wasserstein | Reales más baricentros |
| D. Combinado | Baricentros como base, más transformaciones tradicionales |
| E. Referencia | Reales más promedio euclidiano (recomendado, aunque no esté en el anteproyecto) |

**Regla importante:** B, C, D y E deben tener **el mismo número total de imágenes de entrenamiento**. Si no, comparas cantidad de datos y no la técnica.

Aplica el aumento tradicional de forma **dinámica** (en cada época, con `torchvision.transforms`) o estática, pero igual en todas las versiones. Documenta cuál elegiste.

**Con las decisiones ya tomadas:** las versiones A-E se arman para cada N con las reales de `rango_clase <= N` y las sintéticas de los pares con `nivel_n <= N`. Si se aprueba la validación, esa partición es `val_reservada` y el entrenamiento queda en 60%. Si no, esas imágenes se reincorporan al entrenamiento y solo se rehacen los filtros.

---

## 13. Paso 11 · Entrenamiento

Antes de entrenar, la decisión sobre validación y tamaños N debe estar cerrada con el director y el anteproyecto actualizado (cambios 2 y 4 de la sección 15). La parada temprana y la elección de época usan solo `val_reservada`; la prueba no se toca.

1. Arquitectura: ResNet50 (o EfficientNet-B0) con pesos de ImageNet y ajuste fino.
2. Entrada: replicar el canal de la radiografía a 3 canales y normalizar con la media y desviación de ImageNet.
3. Hiperparámetros idénticos en todas las versiones: tasa de aprendizaje, optimizador, tamaño de lote, épocas máximas, parada temprana sobre **validación**.
4. Semillas fijas, y 3 semillas por configuración si es viable.
5. Pérdida con pesos de clase o muestreo balanceado, porque RSNA está desbalanceado (aplícalo igual en todas las versiones).
6. Registrar todo en MLflow: configuración, curvas de entrenamiento y validación, mejor época.
7. Guardar el checkpoint de la mejor época por validación y las predicciones sobre prueba (`results/predicciones/<version>_n<N>_seed<S>.csv`).

**Verificación:** la brecha entre pérdida de entrenamiento y validación te permite hablar de sobreajuste (Fase 5 del anteproyecto).

---

## 14. Paso 12 · Evaluación y comparación

1. Calcular en prueba: exactitud, F1 macro y por clase, y sensibilidad (Recall) macro y por clase. En tres clases debes decir cuál promedio usas.
2. **Bootstrap** sobre el conjunto de prueba (por ejemplo 1,000-2,000 remuestreos) para los intervalos de confianza de cada métrica.
3. **McNemar** entre cada par de versiones, sobre aciertos y errores por muestra.
4. Con 5 versiones hay 10 comparaciones por tamaño N: aplicar **corrección por comparaciones múltiples** (Holm o Bonferroni) y reportar los p corregidos.
5. Tablas finales por tamaño N, con métrica, intervalo y p corregido.
6. Curva de métrica contra tamaño N para cada versión. Este es el resultado central del escenario de escasez.
7. Si hay varias semillas, reportar media y desviación entre semillas además del bootstrap.

---

## 15. Paso 13 · Cambios que debes hacer en el documento del anteproyecto

Estas son las inconsistencias entre el anteproyecto y lo que realmente vas a hacer. Edítalas una a una (en acuerdo con tu director).

| # | Sección | Qué dice hoy | Qué debe decir |
| --- | --- | --- | --- |
| 1 | Alcance, dataset | "30,000 imágenes" | 26,684 imágenes etiquetadas en `stage_2_train_images` (tu informe de entorno lo verificó) |
| 2 | Metodología, Fase 1 | Partición 70% / 30% | 70% / 30%, con validación separada del entrenamiento y partición por `patientId` |
| 3 | Metodología, Fase 2 | "Se generarán tres versiones aumentadas" | Tres versiones aumentadas más el control sin aumento (cuatro configuraciones), y la referencia con promedio euclidiano si la incluyes |
| 4 | Metodología / Alcance | No hay submuestreo | Describir el escenario de escasez (tamaños N por clase) y la igualdad del número de imágenes entre versiones |
| 5 | Metodología, Fase 2b | Selección de pesos "uniformes o aleatorios" | Pesos aleatorios en [0.2, 0.8], y emparejamiento de la misma clase y vista |
| 6 | Metodología | No hay preprocesamiento | Añadir una fase o subfase de preprocesamiento (etapas 2-8b), con su ajuste por grid search, vistas AP y PA, y la regla de misma cadena para reales y sintéticas |
| 7 | Metodología, Fase 4 | Recall "de neumonía" | Definir Recall y F1 en tres clases (macro y por clase). La métrica "neumonía vs. no" requeriría agrupar clases, y eso debe decirse |
| 8 | Metodología, Fase 4 | McNemar por pares | Agregar la corrección por comparaciones múltiples (Holm) |
| 9 | Objetivo específico 1 | Costo medido a 64×64 y 224×224 | Mantener, y añadir que el ajuste de `reg` se repite a 64×64 |
| 10 | Objetivo específico 4 | Comparar con el tradicional | Comparar también con el promedio euclidiano y con el control sin aumento |
| 11 | Cronograma | 13 actividades | Añadir: split, submuestreo, grid search v3, inspección visual y control de calidad |
| 12 | Referencias | En el estado del arte aparece "Hussain et al. (2025)" y la referencia [22] es de Barkat et al. | Corregir el nombre de los autores para que coincida con la referencia |
| 13 | Referencias | [15] es un trabajo de difusión en imágenes 3D, y el anteproyecto excluye imágenes 3D | Aclarar que se cita solo como antecedente de modelos de difusión, o reemplazarlo por uno en 2D |
| 14 | Metodología, limitaciones | No se mencionan | Añadir limitaciones: ajuste del preprocesamiento con muestra pequeña, una sola base de datos, y ausencia de validación clínica |
| 15 | Palabras clave del resumen en español | Faltan "Optimal transport" y "Wasserstein barycenter" | Alinear con el abstract en inglés |

Los cambios 2 y 4 se redactan en el anteproyecto cuando el director confirme las decisiones de la sección 2.1. Hasta entonces quedan como borrador, con la validación como reserva en el split base.

---

## 16. Lista de verificación final

- [ ] `particion.csv` creado, sin pacientes repetidos entre particiones
- [ ] Subconjuntos de escasez anidados y guardados
- [ ] Puntaje del grid search normalizado, sin BRISQUE dominante
- [ ] Restricciones de nitidez y de similitud a la fuente activas
- [ ] Referencia euclidiana calculada
- [ ] Grid search v3 con muestra de train, 3 clases, 3 semillas
- [ ] Inspección visual hecha y archivada
- [ ] Misma cadena de preprocesamiento para reales y sintéticas
- [ ] Manifiesto de pares con pesos en [0.2, 0.8]
- [ ] Generación por lotes idempotente y con tiempos registrados
- [ ] Control de calidad y tasa de descarte reportadas
- [ ] Versiones B-E con el mismo número de imágenes
- [ ] Hiperparámetros idénticos y semillas registradas en MLflow
- [ ] Bootstrap, McNemar con corrección y curvas por tamaño N
- [ ] Anteproyecto actualizado con los 15 cambios de la tabla
- [ ] `particion.csv` con `val_reservada` y `rango_clase`, verificados y sin regenerar
- [ ] Manifiesto de pares con `rango_max` y `nivel_n`, sin imágenes de prueba ni de validación reservada
- [ ] Reunión con el director: confirmar validación 60/10/30 y valores de N antes de entrenar

## 17. Riesgos y qué hacer si ocurren

- **El baricentro no supera al promedio euclidiano en la inspección visual.** Revisar sigma, `reg` y el emparejamiento. Si persiste, es un resultado válido que se reporta honestamente.
- **El clasificador distingue reales de sintéticas con facilidad.** Revisar la cadena de preprocesamiento y la distribución de intensidades.
- **El tiempo de cómputo a 224×224 es demasiado alto.** Reducir la proporción de sintéticas, usar solo N pequeños o limitar iteraciones. Documentarlo como parte del costo.
- **Las diferencias entre versiones no son significativas.** Es un resultado legítimo. Reporta intervalos y conclusiones prudentes, y evita afirmar mejoras que los datos no respaldan.
