# Flujo de preprocesamiento + baricentro (Tesis)

Copia esta carpeta en `Tesis/src/preprocessing/`.

```
pip install -r requirements.txt
```

## Cada script es independiente

Ya **no existe `config.py` ni `common.py`**: cada script define dentro del propio archivo
(bloque `CONFIG (editar aqui)`) sus rutas y parametros, e incluye las utilidades que
necesita. Por eso cada paso se puede ejecutar por separado, desde cualquier carpeta:

| Paso | Ejecutar | Entrada -> Salida |
|---|---|---|
| 1 | `python prepare.py` | `split_recorted/{AP,PA}/**/*.dcm` -> `base/` (percentiles, recorte al contenido, 256x256 con padding) |
| 2 | `python techniques.py` | `base/` -> `tecnicas/{clahe,denoise_clahe,masked_clahe}/` |
| 3 | `python pairs.py` | `base/` -> `pairs/{AP,PA}.csv` (misma vista y subcarpeta, por similitud, con QC) |
| 4 | `python barycenter.py` | `tecnicas/` + `pairs/` -> `sinteticas/` + `reports/barycenter_*.csv` |
| 5 | `python evaluate.py` | `reports/` -> `reports/resumen.csv` (comparativo por tecnica) |

## Opcional: correr todo junto

`python run_all.py` solo lanza los 5 scripts en orden, con `--overwrite` para reprocesar
y `--skip-prepare` si `base/` ya existe. **No es necesario**: cada script funciona solo.

```
python run_all.py                 # todo el flujo
python run_all.py --skip-prepare  # si base/ ya existe
```

## Parametros

Se editan en el bloque `CONFIG (editar aqui)` al inicio de cada archivo y tambien se
pueden pasar por consola (tienen los mismos nombres que antes):

- `prepare.py`: `IMG_SIZE`, `P_LOW/P_HIGH`, `CROP_THR`, `CROP_MARGIN`.
  - `python prepare.py --size 512 --views AP --overwrite`
- `techniques.py`: `TECHNIQUES`, `CLAHE_CLIP`, `CLAHE_TILE`, `BILATERAL`, `BRIGHT_PCT`, `MORPH_KERNEL`, `INPAINT_RADIUS`.
  - `python techniques.py --only clahe --overwrite`
- `pairs.py`: `GROUP`, `MIN_SCORE`, umbrales QC (`QC_MIN_MEAN`, `QC_MAX_MEAN`, `QC_MIN_STD`, `QC_MAX_BLACK`).
  - `python pairs.py --group none --min-score 0.5`
- `barycenter.py`: `MASS_FLOOR`, `BARY_REG` (cuanto se difumina), `BARY_ITERS`, `BARY_WEIGHT`, `ALIGN`, `DETAIL`, umbrales QC.
  - `python barycenter.py --reg 5e-4 --detail 0.3 --no-align --limit 5 --overwrite`
- `evaluate.py`: `REPORT_DIR`.
  - `python evaluate.py --report-dir <otraCarpeta>`

## Notas

- Las mismas parejas se usan en las 3 tecnicas, para comparar de forma justa.
- El baricentro usa una implementacion propia del Sinkhorn debiased convolucional (nucleo gaussiano separable), sin dependencia de POT.
- `pairs.py --group parent` empareja solo dentro de la misma subcarpeta; si tus clases no son carpetas, usa `--group none` o adapta la clave.
- Si tienes `.dcm` comprimidos, instala los plugins comentados en `requirements.txt`.
