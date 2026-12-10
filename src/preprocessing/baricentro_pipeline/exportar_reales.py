# -*- coding: utf-8 -*-
"""exportar_reales.py — Imágenes REALES en el mismo dominio que las sintéticas.

Las sintéticas pasan por: baricentro -> deshacer variante -> CLAHE común. Si el clasificador
se entrena con reales sin CLAHE y sintéticas con CLAHE, puede aprender esa diferencia en
lugar de la patología. Este script lleva las reales al mismo dominio: toma la salida del
PASO 6 (float32 [0,1]) y aplica el mismo CLAHE (config.py), opcionalmente con la misma
ventana central del paso 7.

Uso:
    python exportar_reales.py --entrada data/processed/Final_preprocessed/step_6/AP/datos ^
        --salida data/processed/finales/reales --particion data/processed/particion.csv
    # recomendado: CLAHE y ventana de la vista (mismo dominio que las sintéticas v4)
    python exportar_reales.py --entrada .../step_6/AP/datos --salida data/modelo/reales_224 --vista AP ^
        --ventana-de data/processed/Final_preprocessed/step_7/gamma/AP/registro/registro_masa.json
    # con ventana central igual a la usada en el paso 7
    python exportar_reales.py ... --ventana-de data/processed/Final_preprocessed/step_7/invertida/AP/registro/registro_masa.json

Salida: <salida>/<id>.png|dcm y <salida>/reales.csv (id, clase, split, archivo).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config
from postproceso import clahe_comun, guardar_imagen, ventana_desde_params


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True, help="Carpeta con los .npy del paso 6")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--particion", default=None, help="CSV de crear_particion.py (agrega clase y split)")
    ap.add_argument("--subconjunto", choices=["train", "test", "todos"], default="todos")
    ap.add_argument("--formato", choices=["png", "dcm"], default=config.FORMATO_IMAGEN_SALIDA)
    ap.add_argument("--ventana-de", default=None,
                    help="registro_masa.json del paso 7 O el mejores_parametros.json v4 de la vista "
                         "(aplica la ventana central y la variante de masa de esa vista)")
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--vista", choices=["AP", "PA"], default=None,
                    help="Toma el CLAHE ganador de esa vista (config.CFG_POR_VISTA): AP 1.5/4, PA 0.5/4. "
                         "Sin esto se usa el CLAHE genérico de config.py (1.0/8), que NO coincide con las sintéticas.")
    ap.add_argument("--clahe-clip", type=float, default=None)
    ap.add_argument("--clahe-grid", type=int, default=None)
    a = ap.parse_args(argv)

    clip, grid = a.clahe_clip, a.clahe_grid
    if a.vista:
        cfg_v = config.CFG_POR_VISTA[a.vista]
        clip = cfg_v["clahe_clip"] if clip is None else clip
        grid = cfg_v["clahe_grid"] if grid is None else grid
    print(f"CLAHE: clip={clip if clip is not None else config.CLAHE_CLIP} "
          f"grid={grid if grid is not None else config.CLAHE_GRID}")

    params = None
    if a.ventana_de:
        js = json.loads(Path(a.ventana_de).read_text(encoding="utf-8"))
        if "parametros" in js:                       # registro_masa.json
            params = js["parametros"]
        elif "mejor_config" in js and "7" in js["mejor_config"]:   # mejores_parametros.json
            params = js["mejor_config"]["7"]
            if a.vista and js.get("vista") not in (None, a.vista):
                raise SystemExit(f"{a.ventana_de} es de la vista {js.get('vista')} y pediste --vista {a.vista}")
        else:
            raise SystemExit(f"{a.ventana_de} no tiene 'parametros' ni 'mejor_config'['7']")
        print(f"Ventana: variante={params.get('variante')} mascara={params.get('mascara')}")
    etiquetas = None
    col_split = "split"
    if a.particion:
        etiquetas = pd.read_csv(a.particion, dtype={"patientId": str}).set_index("patientId")
        # particion.csv de este proyecto usa 'particion' (train/test); versiones antiguas usaban 'split'
        col_split = "split" if "split" in etiquetas.columns else "particion"

    archivos = sorted(Path(a.entrada).rglob("*.npy"))
    if etiquetas is not None and a.subconjunto != "todos":
        archivos = [f for f in archivos if f.stem in etiquetas.index and etiquetas.loc[f.stem, col_split] == a.subconjunto]
    if a.limite:
        archivos = archivos[: a.limite]
    if not archivos:
        raise SystemExit("No hay archivos para exportar.")

    out = Path(a.salida)
    filas = []
    try:
        from tqdm import tqdm
        it = tqdm(archivos, desc="Reales + CLAHE")
    except ImportError:
        it = archivos
    for f in it:
        x = np.load(f).astype(np.float32)
        if params is not None:
            w = ventana_desde_params(params, x.shape)
            if w is not None:
                # Igual que en las sintéticas tras deshacer la variante del paso 7:
                #   invertida / directa: x * w        gamma: (x**g * w) ** (1/g) = x * w**(1/g)
                if params.get("variante") == "gamma":
                    x = x * w ** (1.0 / params["gamma"])
                else:
                    x = x * w
        ruta = guardar_imagen(clahe_comun(x, clip, grid), out / f.stem, a.formato, f.stem, sintetica=False)
        fila = dict(id=f.stem, archivo=str(ruta))
        if etiquetas is not None and f.stem in etiquetas.index:
            fila.update(clase=etiquetas.loc[f.stem, "class"], split=etiquetas.loc[f.stem, col_split])
        filas.append(fila)
    # un CSV por vista para que la segunda corrida (PA) no sobrescriba el de la primera (AP)
    pd.DataFrame(filas).to_csv(out / (f"reales_{a.vista}.csv" if a.vista else "reales.csv"), index=False)
    print(f"{len(filas)} imágenes en {out}")


if __name__ == "__main__":
    main()
