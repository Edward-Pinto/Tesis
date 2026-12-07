# Pipeline de generacion de imagenes por baricentro de Wasserstein

Genera imagenes nuevas a partir de radiografias de torax (dataset RSNA,
formato DICOM) promediando grupos de imagenes con el **baricentro de
Wasserstein** (libreria [POT](https://pythonot.github.io/)), y mide el
costo (tiempo, memoria, iteraciones) de cada calculo — el mismo protocolo
de validacion de hardware del script original, ahora integrado en un
pipeline reproducible.

## Estructura del proyecto

```
wasserstein_pipeline/
├── config.py               # Todos los parametros ajustables (unico lugar a tocar)
├── io_utils.py              # Cargar DICOMs, armar grupos, limpiar carpetas, guardar PNGs
├── barycenter_pipeline.py   # Calculo del baricentro + medicion de tiempo/memoria
├── main.py                  # Orquestador: corre todo el pipeline de punta a punta
├── requirements.txt
└── README.md
```

## Instalacion

```bash
pip install -r requirements.txt
# Opcional, solo si quieres probar el backend GPU:
pip install torch
```

## Uso

1. Ubica el dataset RSNA en `data/raw/stage_2_train_images/` (o pasa otra
   ruta con `--data-dir`).
2. Corre:

```bash
python main.py --num-images 20
```

Opciones disponibles (`python main.py --help`):

| Flag | Que hace | Default |
|---|---|---|
| `--num-images` | Cuantas imagenes .dcm usar (obligatorio) | — |
| `--data-dir` | Carpeta con los .dcm de entrada | `data/raw/stage_2_train_images` |
| `--output-dir` | Carpeta raiz de resultados | `resultados` |
| `--aleatorio` | Selecciona las imagenes al azar en vez de las primeras N | desactivado |
| `--semilla` | Semilla para la seleccion aleatoria | `42` |

## Que produce cada corrida

Dentro de `--output-dir` (por defecto `resultados/`):

- **`imagenes_generadas/`** — se **borra y se vuelve a crear por completo**
  en cada corrida. Contiene una imagen PNG por cada baricentro calculado,
  con un nombre que indica sus parametros, por ejemplo:

  ```
  barycenter_res224_grp2_reg0.0001_cpu_g000.png
  ```

- **`results.csv`** — una fila por repeticion de cada calculo, con las
  columnas: `resolucion, tamano_grupo, reg, backend, grupo_idx,
  imagenes_usadas, repeticion, tiempo_s, memoria_mb, iteraciones,
  archivo_generado`. La columna `archivo_generado` conecta cada fila con
  la imagen PNG a la que corresponde, y `imagenes_usadas` lista las
  radiografias originales que se promediaron para producirla.

## Como se agrupan las imagenes

De las `--num-images` imagenes seleccionadas, se arman grupos
consecutivos de tamano `TAMANOS_GRUPO` (definido en `config.py`). Cada
grupo produce **una** imagen nueva (su baricentro). Si el numero de
imagenes no es multiplo exacto del tamano de grupo, las que sobran al
final se descartan y se avisa por consola.

`REPETICIONES` controla cuantas veces se repite el mismo calculo para
tener una medicion de tiempo/memoria mas estable — el calculo es
determinista, asi que la imagen que se guarda es la misma en todas las
repeticiones; solo se guarda una vez por grupo.

## Ajustar el protocolo

Todo el protocolo (resoluciones, regularizaciones, tamanos de grupo,
repeticiones, backends) se ajusta en un solo lugar: `config.py`. Por
ejemplo, para probar varias resoluciones y regularizaciones a la vez:

```python
RESOLUCIONES = [128, 196, 224]
REGULARIZACIONES = [0.01, 0.001, 0.0001]
TAMANOS_GRUPO = [2, 4]
REPETICIONES = 20
```

Cada combinacion se corre por separado y queda registrada en
`results.csv`.

## Notas

- El backend `gpu` requiere PyTorch instalado con soporte CUDA; si no
  hay GPU disponible, el pipeline usa solo `cpu` automaticamente.
- Las imagenes generadas se reescalan a 0-255 solo para poder verlas
  como PNG; el calculo interno del baricentro se hace siempre sobre las
  distribuciones normalizadas (que suman 1), como exige POT.
- Validado de punta a punta con DICOMs sinteticos antes de entregarse;
  falta correrlo contra el dataset RSNA real para confirmar tiempos con
  radiografias verdaderas.
