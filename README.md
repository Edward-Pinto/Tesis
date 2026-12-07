# Tesis — Baricentros de Wasserstein para imágenes sintéticas de tórax

Generación de radiografías sintéticas de tórax mediante **baricentros de Wasserstein**
sobre distribuciones de masa, a partir del dataset **RSNA Pneumonia Detection Challenge**.
El repositorio reúne el código, los manifiestos de pares, la configuración ganadora del
grid search y una muestra del lote sintético generado.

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
│   ├── preprocessing/             # etapas 2-7, manifiestos y grid search
│   │   ├── baricentro_pipeline/   # etapa 8a/8b (baricentro + posproceso)
│   │   └── gridsearch/            # grillas v1-v5 y criterios de puntaje
│   ├── pipelines/                 # pipelines históricos (Wasserstein clásico/debiased)
│   ├── evaluation/                # conversión DICOM→PNG y métricas de calidad
│   └── validation/                # benchmark y visualizador
├── scripts/                       # runners del lote y de la partida v4
├── docs/                          # planes de ajuste e hiperparámetros
├── data/processed/                # SOLO metadatos y manifiestos
│   ├── manifiesto_pares_v2.csv
│   ├── manifiesto_pares_v3.csv
│   ├── manifiesto_pares_v*_reporte.json
│   ├── manifiesto_experimento_similitud_vs_azar*.csv
│   ├── particion.csv
│   ├── edades_pacientes.csv
│   └── lotes_v3_v4/
│       ├── estado_shards.csv          # métricas por par del lote
│       ├── registro_shard_AP.csv
│       └── registro_shard_PA.csv
├── results/
│   ├── gridsearch/                # informes, configuraciones y resúmenes v3-v5
│   ├── inspeccion_visual/         # estudio ciego y métricas de inspección
│   └── manifiesto_pares_v2.md · manifiesto_pares_v3.md
└── muestra/                       # muestra curada del lote (ver más abajo)
    ├── muestra.csv
    ├── imagenes/AP/               # 8 PNG (2 por rango de edad)
    ├── imagenes/PA/               # 8 PNG
    └── contactos/                 # hojas de contacto AP/PA
```

### Lo que **no** se versiona

Por tamaño, quedan fuera de Git:

- `data/raw/` (DICOM originales de RSNA) y `data/processed/Final_preprocessed/`
  (92.285 distribuciones `.npy` de las etapas 2-7).
- El lote sintético completo: **5.000 PNG + 5.000 `.npy`** (~119 MB solo en imágenes).
  En el repo va únicamente la muestra curada de `muestra/`.
- `embeddings_alexnet_lung_opacity.npz` (15 MB, regenerable con el código).
- Cachés, `__pycache__`, logs de ejecución, backups y archivos comprimidos.

El lote completo se distribuye por un enlace externo:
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

# 4. Lote sintético v3 + configuración v4
bash scripts/run_lotes_v3_v4.sh
```

Las rutas de los scripts están ancladas a la raíz del proyecto, así que funcionan desde
cualquier carpeta de trabajo.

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
distribución por edad/nivel) está en `Informe_Baricentro.md` §6.

---

## Muestra visual

`muestra/` contiene una selección reproducible del lote:

- **16 PNG** (2 por vista × 4 rangos de edad; uno del nivel 500 y otro del 1000).
- **`muestra.csv`** con la trazabilidad de cada archivo: `pair_id`, nivel, iteraciones
  de Sinkhorn, saturación y configuración (`reg`, CLAHE).
- **Hojas de contacto** AP/PA con 30 baricentros cada una, para inspección visual rápida.

La muestra no reemplaza al lote completo; solo permite verificar formato, calidad y
correspondencia con las métricas reportadas.

---

## Trazabilidad

- `data/processed/lotes_v3_v4/estado_shards.csv` conserva las rutas originales de las
  imágenes (`data/processed/lotes_v3_v4/...`) aunque el lote completo no esté en el repo;
  el nombre de archivo coincide con el de `muestra/imagenes/`.
- Las configuraciones exactas de cada corrida están en `results/gridsearch/v4_*/mejores_parametros.json`
  y `configs.json`.
- Los informes metodológicos están en `docs/` y `results/gridsearch/*.md`.

---

## Uso académico

Proyecto de tesis. Los datos de RSNA se rigen por su licencia original de Kaggle; este
repositorio solo incluye código, metadatos y una muestra sintética reducida con fines
de revisión.
