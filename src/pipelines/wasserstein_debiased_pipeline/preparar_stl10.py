# -*- coding: utf-8 -*-
"""
preparar_stl10.py
-----------------
Descarga STL10 (torchvision) y exporta sus imagenes a PNG en una carpeta,
para que el pipeline de baricentros las lea igual que lee los .dcm.

Se corre UNA sola vez por split. Despues:

    python main.py --num-images 20 --data-dir data/raw/stl10_train \
                   --extension .png --output-dir resultados_stl10

COMO USARLO:
    python preparar_stl10.py                      # split "train" (5000 imgs)
    python preparar_stl10.py --split test         # 8000 imgs
    python preparar_stl10.py --split unlabeled --max-images 2000
    python preparar_stl10.py --out-dir mi/carpeta

Notas:
  - La primera vez descarga ~2.5 GB (el archivo trae los tres splits).
  - Las imagenes son RGB de 96x96; el pipeline las pasa a escala de grises
    y las redimensiona a config.RESOLUCIONES al cargarlas, asi que aqui se
    guardan tal cual, sin transformaciones.
  - El nombre incluye el indice (con ceros a la izquierda, para que el
    orden alfabetico sea el orden original) y la clase (NA en "unlabeled").
"""

import argparse
import os
from pathlib import Path

from torchvision.datasets import STL10

# Raiz del proyecto: src/pipelines/wasserstein_debiased_pipeline/preparar_stl10.py -> parents[3] = Tesis/
RAIZ_PROYECTO = Path(__file__).resolve().parents[3]


def parsear_argumentos():
    parser = argparse.ArgumentParser(
        description="Descarga STL10 y exporta las imagenes a PNG."
    )
    parser.add_argument(
        "--split", type=str, default="train", choices=["train", "test", "unlabeled"],
        help="Split de STL10 a exportar (default: train).",
    )
    parser.add_argument(
        "--root", type=str, default=str(RAIZ_PROYECTO / "data"),
        help="Carpeta donde torchvision guarda/descarga STL10 (default: <raiz>/data).",
    )
    parser.add_argument(
        "--out-dir", type=str, default=None,
        help="Carpeta de salida de los PNG (default: data/raw/stl10/stl10_<split>).",
    )
    parser.add_argument(
        "--max-images", type=int, default=None,
        help="Exportar solo las primeras N imagenes (util con 'unlabeled', que tiene 100000).",
    )
    return parser.parse_args()


def main():
    args = parsear_argumentos()
    carpeta_salida = args.out_dir or str(RAIZ_PROYECTO / "data" / "raw" / "stl10" / f"stl10_{args.split}")

    dataset = STL10(root=args.root, split=args.split, download=True)
    total = len(dataset)
    n = total if args.max_images is None else min(args.max_images, total)
    print(f"STL10 '{args.split}': {total} imagenes disponibles. Se exportaran {n}.")

    os.makedirs(carpeta_salida, exist_ok=True)
    for i in range(n):
        img, etiqueta = dataset[i]  # img: PIL RGB 96x96
        clase = "NA" if etiqueta < 0 else etiqueta  # "unlabeled" trae -1
        img.save(os.path.join(carpeta_salida, f"stl10_{args.split}_{i:06d}_clase{clase}.png"))
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{n}")

    print(f"Listo. {n} PNG guardados en '{carpeta_salida}'.")


if __name__ == "__main__":
    main()
