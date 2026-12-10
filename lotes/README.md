# Lotes entregables v4 — baricentros de Wasserstein

Esta carpeta contiene los **dos lotes sintéticos entregables** del proyecto, ambos generados
con la configuración ganadora **v4** y el mismo manifiesto de pares:

| Lote | Carpeta | Resolución | Pares | AP | PA | Tamaño |
|:---|:---|---:|---:|---:|---:|---:|
| v4 · 224 px | [`lotes_v4/`](lotes_v4/) | 224×224 | **1.761** | 1.390 | 371 | 375,1 MiB |
| v4 · 64 px | [`lotes_v4_64px/`](lotes_v4_64px/) | 64×64 | **1.761** | 1.390 | 371 | 33,8 MiB |

Cada lote contiene **1.761 imágenes PNG + 1.761 distribuciones NPY**, sin errores
(`estado = ok` en las 1.761 filas de cada registro). Los dos lotes comparten exactamente
los mismos `pair_id` y la misma configuración de las etapas 8a/8b; **solo cambia la
resolución** de las distribuciones de entrada. No son subconjuntos entre sí.

- Dataset de origen: **RSNA Pneumonia Detection Challenge**, clase `Lung Opacity`, split `train`.
- Manifiesto: [`data/processed/manifiesto_pares_v4.csv`](../data/processed/manifiesto_pares_v4.csv)
  (1.761 pares, semilla 42, emparejamiento por similitud, máximo una participación por imagen).
- Metadatos máquina-legibles: [`manifiesto_lotes.json`](manifiesto_lotes.json).
- Resumen tabular: [`resumen_lotes.csv`](resumen_lotes.csv).
- Verificación e integridad: [`reporte_verificacion.json`](reporte_verificacion.json) y
  [`checksums_sha256.csv`](checksums_sha256.csv).

---

## 1. Estructura

```
lotes/
├── README.md                      # este documento
├── manifiesto_lotes.json          # resumen estructurado de ambos lotes
├── resumen_lotes.csv              # una fila por lote y vista
├── checksums_sha256.csv           # SHA-256 de todos los archivos
├── reporte_verificacion.json      # resultado de la verificación automática
├── config/                        # configuración ganadora v4 (copia de results/gridsearch)
│   ├── v4_AP_mejores_parametros.json
│   ├── v4_PA_mejores_parametros.json
│   ├── v4_partida_AP.json
│   └── v4_partida_PA.json
├── scripts/
│   └── verificar_lotes.py         # verificador de integridad (no requiere GPU)
├── lotes_v4/
│   ├── estado_shards.csv          # registro global: una fila por par
│   ├── AP/shard_0001/
│   │   ├── imagenes/              # 1.390 PNG 224×224
│   │   ├── baricentros_npy/       # 1.390 NPY float32 (224, 224)
│   │   ├── registro_shard.csv
│   │   └── registro_shard.json
│   └── PA/shard_0001/             # 371 PNG + 371 NPY
│       ├── imagenes/
│       ├── baricentros_npy/
│       ├── registro_shard.csv
│       └── registro_shard.json
└── lotes_v4_64px/                 # misma estructura, 64×64
    ├── estado_shards.csv
    ├── AP/shard_0001/
    └── PA/shard_0001/
```

### Formatos

| Archivo | Formato | Contenido |
|:---|:---|:---|
| `imagenes/<pair_id>.png` | PNG RGB | Imagen sintética postprocesada (masa → intensidad con escala `suma_pre` + CLAHE). |
| `baricentros_npy/<pair_id>.npy` | NumPy `float32` | Distribución de masa del baricentro de Wasserstein. Shape `(224, 224)` o `(64, 64)`; suma exacta `1.0`. |
| `estado_shards.csv` | CSV | Registro global: `pair_id`, vista, clase, nivel N, shard, rutas, `reg`, CLAHE, pesos, masa de entrada, `tiempo_s`, `memoria_mb`, `niter`, `suma_bary`, saturación, estado y fecha. |
| `registro_shard.csv` | CSV | Subconjunto del registro global correspondiente al shard. |
| `registro_shard.json` | JSON | Parámetros completos de la corrida y lista de pares (`pair_id`, `img_a`, `img_b`). |

> **Rutas dentro de los CSV/JSON.** Los registros conservan las rutas originales de
> generación (`data\processed\lotes_v4\...` y `data\processed\lotes_v4_64px\...`).
> En esta entrega el contenido está archivado bajo `lotes/lotes_v4/...` y
> `lotes/lotes_v4_64px/...`. El **nombre de archivo coincide exactamente**, por lo que
> la trazabilidad no se pierde; solo cambia el prefijo de la carpeta.

---

## 2. Configuración ganadora v4

Parámetros de las etapas 8a/8b aplicados a ambos lotes:

| Parámetro | AP | PA |
|:---|---:|---:|
| `reg` (8a) | 0,002 | 0,003 |
| Método | `sinkhorn` | `sinkhorn` |
| Variante de baricentro | `debiased` | `debiased` |
| Tamaño de grupo | 2 | 2 |
| Pesos | aleatorios (`peso_min = 0,2`) | aleatorios (`peso_min = 0,2`) |
| `stop_thr` | 1e-4 | 1e-4 |
| `num_iter_max` | 200.000 | 200.000 |
| Escala de salida | `suma_pre` (percentil 99,5) | `suma_pre` (percentil 99,5) |
| CLAHE (clip / grid) | **1,5 / 4** | **0,5 / 4** |

Las etapas 2–7 también usan los ganadores v4 (recorte, inpainting, reescalado,
normalización por percentiles, suavizado gaussiano y normalización de masa). El detalle
completo está en [`config/`](config/) y en `results/gridsearch/v4_{AP,PA}/`.
La variante de paso 7 es **`gamma` para AP** e **`invertida` para PA**.

### Distribución de pares

| Vista | Nivel N = 500 | N = 1.000 | N = 3.577 | Total |
|:---|---:|---:|---:|---:|
| AP | 26 | 80 | 1.284 | **1.390** |
| PA | 5 | 23 | 343 | **371** |
| **Total** | **31** | **103** | **1.627** | **1.761** |

| Vista | 0–19 | 20–39 | 40–59 | 60+ | Total |
|:---|---:|---:|---:|---:|---:|
| AP | 114 | 391 | 590 | 295 | **1.390** |
| PA | 0 | 106 | 159 | 106 | **371** |

PA no tiene pares en `0–19` porque el manifiesto v4 no encontró imágenes PA elegibles
suficientes en ese rango; es una limitación del conjunto de origen, no un error de la
generación.

---

## 3. Verificación de integridad

El verificador recorre ambos lotes y comprueba: correspondencia 1:1 entre el registro y
los archivos, ausencia de faltantes/sobrantes, resolución de los PNG, `shape`/`dtype`/suma
de los NPY, estados `ok` y, opcionalmente, los SHA-256. Además agrega las estadísticas de
tiempo de solver (`tiempo_s`) y de memoria pico (`memoria_mb`) por vista en
`resumen_lotes.csv` y en el reporte.

```bash
# Desde la raíz del repositorio
python lotes/scripts/verificar_lotes.py --resumen --checksums --verificar-checksums
```

Salida esperada:

```
=== lotes_v4 ===
  AP: 1390 pares | 1390 PNG | 1390 NPY | 0 errores
  PA: 371 pares | 371 PNG | 371 NPY | 0 errores
...
RESULTADO: OK
```

El comando reescribe `reporte_verificacion.json`, `resumen_lotes.csv` y
`checksums_sha256.csv`. Para una comprobación rápida sin recalcular las sumas:

```bash
python lotes/scripts/verificar_lotes.py --rapido
```

Requisitos del verificador: Python 3.10+ y NumPy. No requiere GPU ni el dataset original.

### Resumen de la verificación

| Lote | Pares | PNG | NPY | Errores | `suma_bary` | `niter` mín–máx (media) | `tiempo_s` medio | Saturación máx. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| v4 · 224 px | 1.761 | 1.761 | 1.761 | 0 | 1,0 | 109–499 (328,0) | 3,69 s | 0,00102 |
| v4 · 64 px | 1.761 | 1.761 | 1.761 | 0 | 1,0 | 109–499 (333,1) | 1,08 s | 0,00000 |

Los conteos y hashes definitivos están en `reporte_verificacion.json` y
`checksums_sha256.csv`, generados por el propio verificador.

### Tiempos de generación

`tiempo_s` mide **solo el solver del baricentro** (`time.perf_counter` alrededor de la
llamada a POT, con `torch.cuda.synchronize()` antes y después en GPU). No incluye carga
de datos, posproceso, CLAHE ni guardado de PNG/NPY, así que el tiempo de pared de cada
corrida es mayor.

| Lote | Vista | Pares | Mín. | Media | Máx. | Total |
|:---|:---|---:|---:|---:|---:|---:|
| v4 · 224 px | AP | 1.390 | 1,35 s | **3,80 s** | 5,61 s | 88,0 min |
| v4 · 224 px | PA | 371 | 1,23 s | **3,27 s** | 4,92 s | 20,2 min |
| **v4 · 224 px** | **Total** | **1.761** | — | **3,69 s** | — | **108,2 min** |
| v4 · 64 px | AP | 1.390 | 0,33 s | **1,11 s** | 2,06 s | 25,7 min |
| v4 · 64 px | PA | 371 | 0,43 s | **0,96 s** | 1,57 s | 6,0 min |
| **v4 · 64 px** | **Total** | **1.761** | — | **1,08 s** | — | **31,7 min** |

En las corridas originales el valor por par quedó en los logs
(`results/lotes_v4_run.log` y `results/lotes_v4_64px_run.log`, no versionados) con dos
decimales; de allí se incorporó a los dos registros. Los generadores ya escriben
`tiempo_s` directamente, de modo que una corrida nueva lo guarda sin pasos extra.
Los agregados se recalculan con el verificador en `resumen_lotes.csv` y
`reporte_verificacion.json`.

### Memoria de generación

`memoria_mb` es la memoria pico atribuida a **cada baricentro**, medida dentro de
`medir_y_generar_barycenter()`:

- **GPU**: `torch.cuda.max_memory_allocated()` con `reset_peak_memory_stats()` antes de
  la llamada a POT, es decir, el pico de memoria GPU asignada por ese cálculo (no el
  acumulado del proceso).
- **CPU**: diferencia de RSS del proceso (`psutil`) antes/después del solver, que es más
  ruidosa y puede resultar negativa.

**En esta entrega la columna existe pero está vacía**: los generadores medían la memoria
y luego la descartaban, y a diferencia del tiempo nunca se escribió en el log, así que no
hay forma de reconstruirla. Las corridas nuevas la guardan por par (`memoria_mb`, dos
decimales) y el generador agrega `memoria_mb_media`/`memoria_mb_max` a
`registro_shard.json`; el verificador la resume en `resumen_lotes.csv` y en el reporte en
cuanto encuentre valores. El log de cada par también la imprime (`3.92s 812MB 349 it`).

---

## 4. Reproducción

Los scripts de generación quedaron versionados en el repositorio:

| Paso | Script |
|:---|:---|
| Lote 224 px (AP + PA) | `scripts/run_lotes_v4.sh` → `src/preprocessing/generar_sinteticas_lotes.py` |
| Paso 7 a 64 px | `scripts/preparar_paso7_64px.py` |
| Lote 64 px (AP + PA) | `scripts/run_lotes_v4_64px.py` → `scripts/generar_sinteticas_lotes_64px.py` |
| Manifiesto v4 | `src/preprocessing/generar_manifiesto_pares_v4.py` |

```bash
# 1. Dependencias
pip install -r requirements.txt

# 2. Manifiesto v4 (si no existe)
python src/preprocessing/generar_manifiesto_pares_v4.py

# 3. Lote 224 px
bash scripts/run_lotes_v4.sh

# 4. Lote 64 px (prepara paso 7 a 64 y genera AP/PA)
python scripts/run_lotes_v4_64px.py
```

La reproducción completa requiere los datos de RSNA en `data/raw/rsna/` y las
distribuciones preprocesadas de las etapas 2–7 (no versionadas por tamaño), además de
`ot`, PyTorch y, opcionalmente, una GPU NVIDIA. La corrida original usó una GTX 1650.
Los scripts escriben en `data/processed/`, no en `lotes/`; para archivar una nueva
corrida en esta carpeta basta copiar `data/processed/lotes_v4` y
`data/processed/lotes_v4_64px` respetando los nombres.

---

## 5. Alcance y uso académico

- Las imágenes son **sintéticas**: no corresponden a pacientes reales. Se generan como
  baricentros de Wasserstein de pares de radiografías de la clase `Lung Opacity`.
- El lote 64 px es una variante de baja resolución pensada para experimentos de
  sensibilidad/ablation y para pipelines con menor costo computacional. No reemplaza al
  lote 224 px, que es la entrega principal.
- Los datos originales de RSNA se rigen por su licencia de Kaggle. Este repositorio
  distribuye código, metadatos y las salidas sintéticas con fines de evaluación académica.
- Los informes metodológicos están en
  [`Informe_Baricentro.md`](../Informe_Baricentro.md), [`docs/`](../docs/) y
  [`results/gridsearch/`](../results/gridsearch/).
