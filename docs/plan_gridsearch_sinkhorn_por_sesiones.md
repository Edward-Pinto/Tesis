# Plan del grid search con Sinkhorn: recortes de tiempo y ejecución por sesiones

Baricentros de Wasserstein para aumento de datos en radiografías de tórax (RSNA) · Noviembre de 2026

## 1. Objetivo y reglas

Dejar el grid search funcionando en horas y no en días, usando Sinkhorn, generando pocos baricentros durante la búsqueda y repartiendo el trabajo en varias sesiones.

- **Método:** Sinkhorn. La variante estándar es la base, y la variante *debiased* se evalúa solo entre los finalistas de la etapa 8a.
- **Qué genera imágenes en el grid search:** solo los baricentros de cada evaluación (iteraciones × pares), que se descartan después. La generación masiva para el dataset ocurre una sola vez, en la fase de generación por lotes, con la configuración ganadora.
- **Qué no se recorta:** el criterio de puntaje, el control de fuga de datos y las tres clases.
- **Qué no sé y debes verificar:** se marca con **[Verificar]** en cada paso.

## 2. Dónde se va el tiempo

En v2, la etapa 8a tomaba unos 25 s por iteración con 2 pares. Las etapas 2 a 7 tomaban 10 a 18 s por iteración, y la 8b casi nada porque reutiliza los baricentros de 8a. Por eso los recortes apuntan sobre todo a 8a.

## 3. Orden de los pasos

1. Dejar fijo lo que no se recorta
2. Reevaluar v2 sin usar GPU
3. Medir tiempo real
4. Reducir la grilla de 8a
5. Congelar etapas estables
6. Cribado barato (por sesiones)
7. Finalistas de 8a: estándar contra debiased
8. Confirmación de finalistas
9. Exploración a 64×64
10. Reglas para trabajar por sesiones
11. Lista de verificación

---

## 4. Paso 1 · Dejar fijo lo que no se recorta

Son cambios de criterio con costo de cómputo casi nulo. Deben estar implementados antes de cualquier corrida nueva.

- Puntaje normalizado por etapa (z-score o min-max) con pesos explícitos registrados en `manifiesto.json`.
- BRISQUE con peso 0 o muy bajo (solo descriptivo).
- Nitidez penalizada en ambos sentidos (|nitidez_rel − 1|) y restricción dura entre 0.7 y 1.5.
- Referencia del promedio euclidiano con las mismas métricas y los mismos pesos.
- Pesos del baricentro muestreados en [0.2, 0.8] y fuera de los parámetros que decide el puntaje.
- Restricción de SSIM contra cada fuente menor que 0.95.
- Muestra solo de `particion == 'train'` y `val_reservada == False`, con las tres clases. El script debe fallar si `particion.csv` no existe.

**Verificación:** una corrida de prueba de 2 iteraciones escribe en el CSV las columnas nuevas (puntaje normalizado, `*_euclidiano`, peso usado) sin errores.

---

## 5. Paso 2 · Reevaluar v2 sin usar GPU

Los CSV por iteración de v2 (AP y PA) ya guardan SSIM, PSNR, BRISQUE y nitidez crudos.

1. Cargar los 97 + 97 CSV por iteración.
2. Recalcular el puntaje con el criterio del Paso 1.
3. Comparar los ganadores por etapa con los de v2.

**Cómo se interpreta:**

- Si los ganadores no cambian, el criterio viejo no estaba sesgando esas etapas y puedes reducir la búsqueda con más confianza.
- Si cambian, ya sabes qué etapas hay que volver a explorar.
- Como v2 se calculó con Sinkhorn estándar, esta reevaluación es válida también para 8a, con una excepción: v2 dejaba `pesos` como parámetro de búsqueda y ahora quedan fijos en [0.2, 0.8].

---

## 6. Paso 3 · Medir tiempo real

Antes de planificar sesiones, mide:

1. Lanzar 10-20 iteraciones reales de una vista:

```bash
python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --parametros parametros_grid_v3 --vista AP --salida results/gridsearch/corrida_v3_AP
```

2. Anotar segundos por iteración por etapa (columna `segundos_iteracion` en los CSV).
3. Anotar por separado el tiempo de 8a con Sinkhorn estándar y con debiased (el debiased cuesta algo más por iteración, pero no sé cuánto en tu equipo).
4. Extrapolar al número total de iteraciones de cada paso siguiente.

**Presupuesto de ejemplo para 8a (aproximado):** con tus cifras de v2 (unos 12 s por baricentro), 6 combinaciones × 4 pares ≈ 5 minutos por vista en el cribado. Con otros valores de `reg` la convergencia cambia, así que reemplaza esta cuenta por tus mediciones.

**Verificación:** una tabla con segundos por iteración por etapa y el total extrapolado.

---

## 7. Paso 4 · Reducir la grilla de 8a

Con `pesos` fijos en [0.2, 0.8], lo que queda por explorar es `reg` y la variante (estándar o debiased).

| Parámetro | Valores del cribado |
| --- | --- |
| `reg` | 3 valores (por ejemplo 0.001, 0.003 y uno mayor para el 8a rápido) |
| Variante | Solo estándar en el cribado |
| `pesos` | Fijos (no entran a la grilla) |

Con 3 valores de `reg` son 3 combinaciones, no 16. El debiased entra después, solo con los finalistas (Paso 7).

**Tolerancia de Sinkhorn más laxa en el cribado.** Subir el umbral de parada acorta cada evaluación. En tus pruebas con `sinkhorn_log`, bajar el máximo de iteraciones no ayudó porque convergía antes del límite, así que lo que podría ayudar es el umbral y no el tope. **[Verificar]** cuánto se gana y que el ranking de configuraciones no cambie al volver a la tolerancia normal en la confirmación.

---

## 8. Paso 5 · Congelar etapas estables

Entre corridas y entre vistas hubo parámetros que siempre ganaron igual. Déjalos fijos:

| Parámetro | Valor fijo |
| --- | --- |
| Etapa 4 `tamano` | 224 (para la corrida de 224×224) |
| Etapa 7 `variante` | `invertida` |
| Etapa 7 `mascara` | `elipse` |
| Etapa 8b `escala_salida` | `suma_pre` |

Vuelve a explorar solo las etapas donde AP y PA difirieron: la etapa 3 (dilatación, umbral de saturación, top-hat), el sigma de la etapa 6, y `reg` en 8a.

---

## 9. Paso 6 · Cribado barato (por sesiones)

Descarta lo claramente malo con el menor costo posible.

| Parámetro | Valor |
| --- | --- |
| Imágenes | unas 20 de entrenamiento, las tres clases |
| Pares por evaluación | 2 o 3 (como en v2) |
| Semillas | 1 |
| Rondas | 1 |
| `TOP_K` | 3 por etapa |
| Comparación | **por pares:** los mismos pares y los mismos pesos para todas las configuraciones |
| 8a fijo para las etapas 2 a 7 | un `reg` mayor, que converge más rápido |

El 8a barato solo necesita ser consistente entre configuraciones durante las etapas 2 a 7, porque el `reg` fino se decide al final.

**Cálculo por lotes en GPU.** Si el código del baricentro permite procesar todos los pares de una evaluación a la vez en lugar de uno por uno, el ahorro puede ser grande. **[Verificar]** si tu implementación actual lo soporta antes de contar con ello.

**Verificación:** cada etapa deja al menos 3 finalistas que cumplen las restricciones de validez (válidos ≥ 0.90, cobertura de pares ≥ 0.75).

---

## 10. Paso 7 · Finalistas de 8a: estándar contra debiased

El baricentro *debiased* sigue siendo Sinkhorn, pero minimiza la suma ponderada de divergencias de Sinkhorn en vez del costo regularizado, lo que reduce el desenfoque que introduce `reg`. Cuesta algo más por iteración, por eso solo entra aquí.

1. Tomar los 2 o 3 mejores valores de `reg` del cribado.
2. Evaluar cada uno con la variante estándar y con la debiased, con los mismos pares y los mismos pesos.
3. Comparar con el criterio del Paso 1, y mirar en particular la nitidez relativa y la diferencia contra el promedio euclidiano.
4. Revisar visualmente unos 10 pares por variante, lado a lado con las fuentes.

**[Verificar]** el nombre de la función en tu versión instalada de POT (`pip show pot`). Creo que corresponde a `ot.bregman.convolutional_barycenter2d_debiased`, pero no lo he confirmado.

**Regla de decisión:** adoptar el debiased solo si mejora el puntaje o la nitidez de forma visible y su costo extra es aceptable. Si la diferencia está dentro del ruido, quedarse con el estándar, que es más barato.

**Verificación:** una tabla con `reg`, variante, puntaje, nitidez y tiempo por baricentro.

---

## 11. Paso 8 · Confirmación de finalistas

Solo los 2 o 3 finalistas por etapa, con el ruido ya controlado:

| Parámetro | Valor |
| --- | --- |
| Imágenes | 30-50 de entrenamiento, las tres clases |
| Pares por evaluación | 6 a 18, según el tiempo medido en el Paso 3 |
| Semillas | 3 |
| Rondas | 2 solo para etapas con parámetros que interactúan (sigma y `reg`); 1 para el resto |
| `TOP_K` | 2 solo en esas etapas |
| Tolerancia de Sinkhorn | la normal (no la laxa del cribado) |
| Aceptación | un ganador solo si supera al segundo por más que la desviación entre semillas; si no, el más barato |

Guardar en `results/gridsearch/corrida_v3_AP` y `corrida_v3_PA`, dejando intactos los resultados de v2.

**Verificación:** `mejores_parametros.json` de cada vista con media y desviación por configuración, y un `comparacion_baseline_vs_mejor.csv` que incluya la referencia euclidiana.

---

## 12. Paso 9 · Exploración a 64×64

La regularización depende de la escala del costo y de la resolución, así que el `reg` óptimo a 224 no es válido a 64.

1. Explorar `reg` (y la variante ganadora del Paso 7) a 64×64 con el protocolo del cribado.
2. Confirmar en 224 los 2 o 3 valores más prometedores.
3. Si no hay tiempo, documentarlo como limitación en el anteproyecto.

---

## 13. Paso 10 · Reglas para trabajar por sesiones

El runner reutiliza el caché si relanzas el mismo comando, así que se puede pausar y reanudar. Para que funcione bien:

- **Divide por etapa y por vista.** Por ejemplo: sesión 1, AP etapas 2 a 5; sesión 2, AP etapas 6 y 7; sesión 3, AP etapa 8a; luego lo mismo para PA, cada una con su `--salida`.
- **No cambies la muestra, la semilla ni la configuración entre sesiones.** El caché usa el hash de muestra más configuración, así que cambiar cualquiera de esos datos lo invalida y recalcula todo.
- **No borres `_cache_eval/`.** Haz respaldo de los resultados parciales antes de modificar la grilla, como hiciste con el respaldo parcial de AP.
- **Registra al final de cada sesión** qué etapas terminaron, el tiempo real y los finalistas, en un archivo `results/gridsearch/bitacora_sesiones.md`.
- **Etapas ya terminadas:** **[Verificar]** si el script permite correr solo ciertas etapas. Si no lo permite, comenta las etapas ya terminadas en el archivo de grilla y deja fijos sus mejores valores.

Un reparto razonable de sesiones, para ajustar con los tiempos medidos:

| Sesión | Contenido | Vista |
| --- | --- | --- |
| 1 | Pasos 1 y 2 (criterio y reevaluación de v2, sin GPU) | — |
| 2 | Paso 3 (medición de 10-20 iteraciones) | AP |
| 3 | Cribado de etapas 2 a 5 | AP |
| 4 | Cribado de etapas 6 y 7 | AP |
| 5 | Cribado de 8a y finalistas estándar contra debiased | AP |
| 6 a 8 | Lo mismo que 3 a 5 | PA |
| 9 | Confirmación de finalistas | AP |
| 10 | Confirmación de finalistas | PA |
| 11 | Exploración a 64×64 | AP y PA |

---

## 14. Qué recortes se aplican

| # | Recorte | Dónde |
| --- | --- | --- |
| 1 | Reevaluar v2 sin GPU | Paso 2 |
| 2 | Congelar etapas estables | Paso 5 |
| 3 | Búsqueda en dos fases (cribado y confirmación) | Pasos 6 y 8 |
| 4 | Comparar por pares | Paso 6 |
| 5 | 8a rápido mientras se ajustan las etapas 2 a 7 | Pasos 4 y 6 |
| 6 | Cálculo por lotes en GPU | Paso 6 (**[Verificar]** si el código lo soporta) |
| 7 | Explorar a 64×64 y confirmar a 224 | Paso 9 |
| 8 | Sin segunda ronda ni `TOP_K=2` salvo donde interactúan | Paso 8 |
| 9 | Pocos pares en el cribado | Paso 6 |
| 10 | Grilla de 8a reducida y debiased solo con finalistas | Pasos 4 y 7 |
| 11 | Tolerancia de Sinkhorn más laxa en el cribado | Paso 4 (**[Verificar]**) |
| 12 | Trabajo por sesiones con caché | Paso 10 |

---

## 15. Cambios a reflejar en el anteproyecto y en el plan

- **Marco teórico:** se mantiene la sección de regularización entrópica y de iteraciones de Sinkhorn. Si se adopta el debiased, agregar la divergencia de Sinkhorn y su referencia (Janati, Cuturi y Gramfort, 2020).
- **Objetivo específico 1:** los parámetros de generación incluyen `reg` y, si aplica, la variante estándar o debiased.
- **Metodología, Fase 2b:** indicar el método exacto (Sinkhorn estándar o debiased) y que el ajuste de parámetros se hizo con un grid search por etapas, en dos fases y por sesiones.
- **Limitaciones:** si el ajuste a 64×64 no se completa, declararlo.
- **Plan paso a paso:** el cambio 3.10 (reajustar `reg` a 64×64) se mantiene y corresponde al Paso 9 de este documento.

---

## 16. Lista de verificación

- [ ] Criterio de puntaje nuevo implementado y registrado en `manifiesto.json`
- [ ] Muestra solo de entrenamiento y sin `val_reservada`, con las tres clases
- [ ] Reevaluación de v2 hecha y comparada
- [ ] Tiempo real medido por etapa, y por variante en 8a
- [ ] Grilla de 8a reducida (`reg` con 3 valores, `pesos` fijos)
- [ ] Etapas estables congeladas
- [ ] Cribado por sesiones terminado con al menos 3 finalistas por etapa
- [ ] Comparación estándar contra debiased hecha y decidida
- [ ] Nombre de la función debiased confirmado en tu versión de POT
- [ ] Confirmación con 3 semillas y regla de aceptación aplicada
- [ ] Resultados guardados en `corrida_v3_AP` y `corrida_v3_PA`
- [ ] Exploración a 64×64 hecha o documentada como limitación
- [ ] Bitácora de sesiones al día y caché respaldado
- [ ] Anteproyecto actualizado según la sección 15
