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
    ap.add_argument("--ventana-de", default=None, help="registro_masa.json del paso 7 (aplica su ventana central)")
    ap.add_argument("--limite", type=int, default=0)
    a = ap.parse_args(argv)

    params = json.loads(Path(a.ventana_de).read_text(encoding="utf-8"))["parametros"] if a.ventana_de else None
    etiquetas = None
    if a.particion:
        etiquetas = pd.read_csv(a.particion, dtype={"patientId": str}).set_index("patientId")

    archivos = sorted(Path(a.entrada).rglob("*.npy"))
    if etiquetas is not None and a.subconjunto != "todos":
        archivos = [f for f in archivos if f.stem in etiquetas.index and etiquetas.loc[f.stem, "split"] == a.subconjunto]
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
                x = x * w
        ruta = guardar_imagen(clahe_comun(x), out / f.stem, a.formato, f.stem, sintetica=False)
        fila = dict(id=f.stem, archivo=str(ruta))
        if etiquetas is not None and f.stem in etiquetas.index:
            fila.update(clase=etiquetas.loc[f.stem, "class"], split=etiquetas.loc[f.stem, "split"])
        filas.append(fila)
    pd.DataFrame(filas).to_csv(out / "reales.csv", index=False)
    print(f"{len(filas)} imágenes en {out}")


if __name__ == "__main__":
    main()
