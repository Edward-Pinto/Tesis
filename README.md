# Tesis — Baricentros de Wasserstein para imágenes sintéticas de tórax

Generación de radiografías sintéticas de tórax mediante **baricentros de Wasserstein**
sobre distribuciones de masa, a partir del dataset **RSNA Pneumonia Detection Challenge**.
El repositorio reúne el código, los manifiestos de pares, la configuración ganadora del
grid search y los **dos lotes sintéticos entregables v4**: 1.761 baricentros a 224×224 y
los mismos 1.761 a 64×64, en [`lotes/`](lotes/).

> **Documento principal:** [`Informe_Baricentro.md`](Informe_Baricentro.md) — metodología,
> hiperparámetros analizados, resultados y métricas del lote.

---

## Contenido del repositorio

```
Tesis/
├── README.md
├── Informe_Baricentro.md          # informe consolidado para el evaluador
├── requirements.txt
├── src/                           # pipelines y preprocesamiento
│   ├── preprocessing/             # etapas 2-8, manifiestos y grid search
│   │   ├── baricentro_pipeline/   # etapa 8a/8b (baricentro + posproceso)
│   │   └── gridsearch/            # grillas v1-v5 y criterios de puntaje
│   ├── pipelines/                 # pipelines históricos (Wasserstein clásico/debiased)
│   ├── evaluation/                # conversión DICOM→PNG y métricas de calidad
│   └── validation/                # benchmark y visualizador
├── scripts/                       # runners de lotes v3, v4 (224/64) y partida v4
├── docs/                          # planes de ajuste e hiperparámetros
├── data/processed/                # SOLO metadatos y manifiestos
│   ├── manifiesto_pares_v2.csv · v3 · v4
│   ├── manifiesto_pares_v*_reporte.json
│   ├── manifiesto_experimento_similitud_vs_azar*.csv
│   ├── particion.csv
│   ├── edades_pacientes.csv
│   └── lotes_v3_v4/               # metadatos del lote histórico v3+v4
├── results/
│   ├── gridsearch/                # informes, configuraciones y resúmenes v3-v5
│   ├── inspeccion_visual/         # estudio ciego y métricas de inspección
│   └── manifiesto_pares_v2.md · manifiesto_pares_v3.md
└── lotes/                         # ENTREGABLES v4 (ver lotes/README.md)
    ├── README.md
    ├── manifiesto_lotes.json
    ├── resumen_lotes.csv
    ├── checksums_sha256.csv
    ├── reporte_verificacion.json
    ├── config/                    # configuración ganadora v4 (AP/PA)
    ├── scripts/verificar_lotes.py
    ├── lotes_v4/                  # 224×224: 1.390 PNG+NPY AP, 371 PA
    └── lotes_v4_64px/             # 64×64: mismos pares, otra resolución
```

### Lo que **no** se versiona

Por tamaño, quedan fuera de Git:

- `data/raw/` (DICOM originales de RSNA) y `data/processed/Final_preprocessed/`
  (92.285 distribuciones `.npy` de las etapas 2-7), incluida la variante
  `Final_preprocessed_64px/`.
- El lote histórico `lotes_v3_v4` completo: **5.000 PNG + 5.000 `.npy`**. En el repo va
  únicamente su registro de metadatos en `data/processed/lotes_v3_v4/`.
- `embeddings_alexnet_lung_opacity.npz` (15 MB, regenerable con el código).
- Cachés, `__pycache__`, logs de ejecución, backups y archivos comprimidos.

Los **lotes entregables v4 sí están versionados** en `lotes/` (≈375 MiB + ≈34 MiB).
El lote histórico completo se distribuye por un enlace externo:
**<pendiente: enlace a Drive/Zenodo/GitHub Release del lote `lotes_v3_v4`>**.

---

## Requisitos

- Python 3.10 o superior.
- GPU NVIDIA opcional (el baricentro usa `ot`/PyTorch; en CPU funciona pero es más lento).
- Dependencias: `pip install -r requirements.txt`.

Los datos de RSNA deben descargarse aparte desde Kaggle
(*RSNA Pneumonia Detection Challenge*) y ubicarse en `data/raw/rsna/`, con la estructura
que esperan los scripts de `src/preprocessing/`.

---

## Pipeline

| Etapa | Script | Función |
|:---:|:---|:---|
| 2 | `crop_square.py` | Recorte de borde negro y reencuadre cuadrado |
| 3 | `inpainting_marcadores.py` | Eliminación de marcadores y letras |
| 4 | `reescalado_224.py` | Reescalado a 224×224 |
| 5 | `normalizacion_percentiles.py` | Normalización robusta por percentiles |
| 6 | `suavizado_gaussiano.py` | Suavizado gaussiano |
| 7 | `masa_normalizacion.py` | Conversión a distribución de masa (suma 1) |
| 8a | `baricentro_pipeline/` | Baricentro de Wasserstein ***debiased*** del par |
| 8b | `postproceso.py` | Masa → intensidad (`suma_pre`) + CLAHE |

Cada par se forma **dentro de la misma vista** (AP/PA) y del **mismo rango de edad**
(`0-19`, `20-39`, `40-59`, `60+`), usando solo la clase `Lung Opacity` de `train`
con `val_reservada == False`.

---

## Reproducción

```bash
# 1. Manifiestos de pares
python src/preprocessing/generar_manifiesto_pares_v2.py
python src/preprocessing/generar_manifiesto_pares_v3.py --pares-por-imagen 5

# 2. Partida v4 (congela etapas 2-7 con los ganadores v3)
python scripts/preparar_partida_v4.py

# 3. Grid search v4 (solo 8a/8b, AP y PA por separado)
python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
  --parametros parametros_grid_v4 --vista AP --etapas 8a 8b \
  --partir-de results/gridsearch/v4_partida/AP.json \
  --salida results/gridsearch/v4_AP
python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py \
  --parametros parametros_grid_v4 --vista PA --etapas 8a 8b \
  --partir-de results/gridsearch/v4_partida/PA.json \
  --salida results/gridsearch/v4_PA

# 4. Lote histórico v3 + configuración v4 (5.000 pares, no versionado)
bash scripts/run_lotes_v3_v4.sh

# 5. Lotes entregables v4 (1.761 pares cada uno, versionados en lotes/)
#    5a. 224×224
bash scripts/run_lotes_v4.sh
#    5b. 64×64 (prepara paso 7 a 64 px y genera AP/PA)
python scripts/run_lotes_v4_64px.py
```

Las rutas de los scripts están ancladas a la raíz del proyecto, así que funcionan desde
cualquier carpeta de trabajo.

---

## Aumentación y clasificación

Experimento final: se entrena el **mismo** clasificador (transfer learning, ResNet50 o
EfficientNet-B0) sobre cuatro versiones del conjunto de entrenamiento y se evalúa en un
test fijo de imágenes reales. Solo cambia el aumento:

| Versión | Entrenamiento |
|:---|:---|
| `base` | radiografías reales de train, sin aumento |
| `tradicional` | base + N imágenes con aumento clásico (rotación, zoom, recorte, brillo/contraste) de `Lung Opacity` |
| `baricentro` | base + N baricentros de Wasserstein (`lotes/lotes_v4`) |
| `combinado` | base + N baricentros con las mismas transformaciones clásicas |

Las tres versiones aumentadas usan **exactamente el mismo N** de imágenes sintéticas
(por defecto, el mínimo disponible entre ellas). `val` y `test` son fijos y solo contienen
imágenes reales. `construir_datasets.py` aborta si alguna imagen sintética proviene de una
radiografía de test o de la reserva de validación (verificación de fuga de datos).

### De dónde salen las imágenes

| Entrada | Origen | Parámetro |
|:---|:---|:---|
| Radiografías reales (PNG) | carpeta que deja `src/evaluation/convertir_dicom_a_png.py`; archivos `<patientId>.png`, se buscan también en subcarpetas (`AP/`, `PA/`) | `--png-dir` (aumentación) y `--reales` (manifiestos) |
| Baricentros de Wasserstein | `lotes/lotes_v4/**/imagenes/*.png` (224×224) o `lotes/lotes_v4_64px/` | `--entrada-png` / `--baricentros` |
| Partición train/val/test | `data/processed/particion.csv` | `--particion` |
| Pares (verificación de fuga) | `data/processed/manifiesto_pares_v4.csv` | `--pares` |

No se pasan DICOM: todo parte de PNG. Usa **una sola resolución por corrida** (no mezcles
`lotes_v4` y `lotes_v4_64px`: comparten los mismos `pair_id`). Para 64 px, pasa
`--tamano 64` a `classic_augmentation.py` y a `entrenar.py`, y usa PNG reales de 64 px.

### Dónde se guardan las imágenes y resultados nuevos

| Qué | Ruta |
|:---|:---|
| Imágenes aumentadas (versión `tradicional`) | `data/modelo/aumentadas_ros/imagenes/*.png` + `manifiesto.csv` + `config.json` |
| Imágenes aumentadas (versión `combinado`) | `data/modelo/aumentadas_combinado/imagenes/*.png` + `manifiesto.csv` + `config.json` |
| Manifiestos de las 4 versiones | `data/modelo/manifiestos/` → `base_train.csv`, `tradicional_train.csv`, `baricentro_train.csv`, `combinado_train.csv`, `val.csv`, `test.csv`, `resumen.json` |
| Corridas de entrenamiento | `resultados/modelo/<version>_<arq>_<esquema>_s<semilla>/` → `config.json`, `historial.csv`, `mejor.pt`, `metricas.json`, `predicciones_test.csv` |
| Comparación final | `resultados/modelo/comparacion/` → `metricas_ic.csv`, `mcnemar.csv`, `comparacion.md` |

La versión `baricentro` no genera imágenes nuevas: usa directamente los PNG de `lotes/`.
Las imágenes aumentadas llevan el nombre `aug_<n>_<origen>.png`; `origen` es el
`patientId` (modo `ros`) o el `pair_id` (modo `combinado`), y el `manifiesto.csv` guarda los
parámetros de cada transformación. `data/modelo/` y `resultados/modelo/` no se versionan
(añádelos a `.gitignore`).

### Comandos

Desde la raíz del proyecto:

```bash
# 1. Aumentación clásica sobre radiografías reales (versión tradicional)
python src/augmentation/classic_augmentation.py --modo ros \
    --png-dir <carpeta_png_reales> \
    --igualar-con lotes/lotes_v4 \
    --salida data/modelo/aumentadas_ros

# 2. Aumentación clásica sobre los baricentros (versión combinado)
python src/augmentation/classic_augmentation.py --modo combinado \
    --entrada-png lotes/lotes_v4 \
    --salida data/modelo/aumentadas_combinado

# 3. Manifiestos de las 4 versiones (+ verificación de fuga)
python src/augmentation/construir_datasets.py --reales <carpeta_png_reales>

# 4. Prueba rápida (pocos datos, sin descargar pesos)
python src/modelo/entrenar.py --version base --humo --sin-preentrenar

# 5. Entrenamiento: una corrida por versión (misma semilla e hiperparámetros)
python src/modelo/entrenar.py --version base        --arquitectura resnet50 --esquema binario
python src/modelo/entrenar.py --version tradicional --arquitectura resnet50 --esquema binario
python src/modelo/entrenar.py --version baricentro  --arquitectura resnet50 --esquema binario
python src/modelo/entrenar.py --version combinado   --arquitectura resnet50 --esquema binario

# 6. Comparación: IC 95 % por bootstrap y McNemar exacto con corrección de Holm
python src/modelo/comparar.py resultados/modelo/base_* resultados/modelo/tradicional_* \
    resultados/modelo/baricentro_* resultados/modelo/combinado_* \
    --salida resultados/modelo/comparacion
```

Opciones útiles: `--n` (número de sintéticas), `--semilla`, `--flip` (permite volteo
horizontal, desactivado por defecto porque invierte la anatomía), `--ecualizar` (modo `ros`),
`--esquema 3clases`, `--arquitectura efficientnet_b0`, `--sobrescribir` para regenerar una
carpeta de aumentación existente.

Dependencias adicionales: `torch`, `torchvision`, `scipy`, `opencv-python`, `pandas`
(añadir a `requirements.txt`; `tabulate` es opcional para las tablas en Markdown).


---

## Resultados principales

### Manifiestos

| Métrica | v2 | v3 |
|:---|---:|---:|
| Pares | 1.000 | **5.000** |
| Imágenes usadas | 770 | 994 |
| Máx. participaciones/imagen | 7 | 26 |
| Similitud embedding (coseno) | 0,9684 | 0,9558 |
| Similitud fuentes (SSIM) | 0,7892 | 0,7584 |

### Configuración ganadora v4 (224×224)

| Vista | `reg` (8a) | CLAHE (clip/grid) | `dens_rel` | `error_dens_rel` |
|:---:|---:|:---:|---:|---:|
| **AP** | **0,002** | **1,5 / 4** | 0,958 | 0,056 |
| **PA** | **0,003** | **0,5 / 4** | 0,932 | 0,112 |

### Lote `lotes_v3_v4`

| Vista | Pares | Errores | PNG | NPY |
|:---|---:|---:|---:|---:|
| AP | 3.905 | 0 | 3.905 | 3.905 |
| PA | 1.095 | 0 | 1.095 | 1.095 |
| **Total** | **5.000** | **0** | **5.000** | **5.000** |

Todas las salidas son 224×224, con `suma_bary = 1,0`. Duración total ≈ 5 h 37 min
(GPU GTX 1650). El detalle de métricas (nitidez, saturación, iteraciones Sinkhorn y
distribución por edad/nivel) está en `Informe_Baricentro.md` §6. Este lote histórico
**no** está versionado; ver el enlace externo en la sección anterior.

### Lotes entregables v4 (versionados)

| Lote | Vista | Pares | Errores | PNG | NPY | Resolución |
|:---|:---|---:|---:|---:|---:|:---:|
| `lotes/lotes_v4` | AP | 1.390 | 0 | 1.390 | 1.390 | 224×224 |
| `lotes/lotes_v4` | PA | 371 | 0 | 371 | 371 | 224×224 |
| `lotes/lotes_v4_64px` | AP | 1.390 | 0 | 1.390 | 1.390 | 64×64 |
| `lotes/lotes_v4_64px` | PA | 371 | 0 | 371 | 371 | 64×64 |

Ambos lotes usan el **mismo manifiesto** (`manifiesto_pares_v4.csv`, 1.761 pares) y la
misma configuración 8a/8b; solo cambia la resolución de las distribuciones de entrada.
Todas las filas de ambos registros están en `estado = ok` y todos los NPY suman 1,0.
Guía completa, formatos y verificación: [`lotes/README.md`](lotes/README.md).

---

## Verificación de los entregables

Los lotes incluyen un verificador que no requiere GPU ni el dataset original:

```bash
python lotes/scripts/verificar_lotes.py --resumen --checksums --verificar-checksums
```

Comprueba la correspondencia 1:1 entre registro, PNG y NPY, la resolución de las
imágenes, `shape`/`dtype`/suma de las distribuciones y los SHA-256 publicados en
`lotes/checksums_sha256.csv`.

---

## Trazabilidad

- Los **lotes entregables v4** viven en `lotes/` con su propio `README.md`,
  `manifiesto_lotes.json`, `resumen_lotes.csv`, `reporte_verificacion.json` y
  `checksums_sha256.csv`. Sus registros (`estado_shards.csv`) conservan las rutas
  originales de generación (`data/processed/lotes_v4/...` y
  `data/processed/lotes_v4_64px/...`); en el repositorio el contenido está bajo
  `lotes/<lote>/...` y **el nombre de archivo coincide exactamente**.
- `data/processed/lotes_v3_v4/estado_shards.csv` conserva las rutas originales de las
  imágenes del lote histórico (`data/processed/lotes_v3_v4/...`) aunque ese lote no esté
  en el repo.
- Las configuraciones exactas de cada corrida están en `results/gridsearch/v4_*/mejores_parametros.json`
  y `configs.json`, con copia en `lotes/config/`.
- Los informes metodológicos están en `docs/` y `results/gridsearch/*.md`.

---

## Uso académico

Proyecto de tesis. Los datos de RSNA se rigen por su licencia original de Kaggle; este
repositorio incluye código, metadatos y los lotes sintéticos v4 (224×224 y 64×64) con
fines de evaluación académica.
