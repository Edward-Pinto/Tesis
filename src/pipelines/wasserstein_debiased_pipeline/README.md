# Pipeline debiased de baricentros de Wasserstein

Genera imágenes nuevas como baricentro Sinkhorn **debiased** (POT:
`convolutional_barycenter2d_debiased`) y mide fidelidad SSIM contra las
fuentes. Corrige el sesgo entrópico del baricentro clásico (más nítido),
a más costo por iteración.

## Archivos

| Archivo | Qué hace |
|---|---|
| `config.py` | Parámetros del protocolo (resoluciones, reg, grupos, backends, métodos) y rutas |
| `io_utils.py` | Carga/selección de imágenes, grupos, guardado PNG, nitidez (laplaciano) |
| `barycenter_pipeline.py` | Baricentro debiased + medición de tiempo, memoria e iteraciones |
| `main.py` | Orquestador: genera imágenes y `results.csv` |
| `fidelidad.py` | SSIM vs fuentes (`fidelidad.csv`) a partir de lo de `main.py` |
| `preparar_stl10.py` | Descarga STL10 y lo exporta a PNG (una vez por split) |

## Instalación

```bash
pip install -r requirements.txt
# Solo para GPU: pip install torch (versión de tu CUDA)
```

## Uso

```bash
# STL10 (una vez): python preparar_stl10.py --split train
python main.py --num-images 20 --data-dir data/raw/stl10_train --extension .png --output-dir resultados_stl10
python fidelidad.py --data-dir data/raw/stl10_train --output-dir resultados_stl10
```

Opciones: `python main.py --help`. La carpeta de generadas se borra y recrea
en cada corrida; usa un `--output-dir` distinto por dataset.

## Salidas

- `imagenes_generadas/` — PNGs `barycenter_debiased_res{res}_grp{g}_reg{reg}_{backend}_{metodo}_g{idx}.png`
- `results.csv` — una fila por repetición (tiempo, memoria, iteraciones, convergencia, nitidez)
- `fidelidad.csv` — una fila por generada (`ssim_vs_media`, `ssim_vs_fuentes_prom`)
