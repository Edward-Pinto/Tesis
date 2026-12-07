# -*- coding: utf-8 -*-
"""
ver_imagen_dcm.py
------------------
Script sencillo para ver una imagen .dcm del dataset, ya que en su
formato original no se puede abrir con un visor de imagenes comun.

USO:
    # Muestra la primera imagen que encuentre en data/raw/stage_2_train_images
    python ver_imagen_dcm.py

    # Muestra una imagen especifica
    python ver_imagen_dcm.py data/raw/stage_2_train_images/00436515-870c-4b36-a041-de91049b9ab4.dcm

    # Ademas de mostrarla, guarda una copia en PNG (util si corres esto en
    # un servidor remoto sin pantalla, donde plt.show() no sirve de nada)
    python ver_imagen_dcm.py --guardar vista_previa.png

Requiere: pip install pydicom matplotlib
"""

import argparse
import glob
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pydicom

# Raiz del proyecto: src/evaluation/ver_imagen_dcm.py -> parents[2] = Tesis/
RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
CARPETA_DATOS_DEFAULT = str(RAIZ_PROYECTO / "data" / "raw" / "rsna" / "stage_2_train_images")


def mostrar_imagen(ruta, ruta_guardar=None):
    ds = pydicom.dcmread(ruta)
    arr = ds.pixel_array

    plt.figure(figsize=(6, 6))
    plt.imshow(arr, cmap="gray")
    plt.title(os.path.basename(ruta))
    plt.axis("off")

    if ruta_guardar:
        plt.savefig(ruta_guardar, bbox_inches="tight", dpi=150)
        print(f"Imagen guardada en '{ruta_guardar}'.")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Muestra una imagen DICOM (.dcm) en pantalla.")
    parser.add_argument(
        "ruta", nargs="?", default=None,
        help=f"Ruta al archivo .dcm. Si no se indica, se usa la primera imagen "
             f"encontrada en '{CARPETA_DATOS_DEFAULT}'.",
    )
    parser.add_argument(
        "--guardar", type=str, default=None,
        help="Ruta donde guardar una copia en PNG, ademas de mostrarla en pantalla.",
    )
    args = parser.parse_args()

    ruta = args.ruta
    if ruta is None:
        candidatos = sorted(glob.glob(os.path.join(CARPETA_DATOS_DEFAULT, "*.dcm")))
        if not candidatos:
            print(f"No se encontraron archivos .dcm en '{CARPETA_DATOS_DEFAULT}'.")
            print("Indica una ruta manualmente, por ejemplo:")
            print("  python ver_imagen_dcm.py ruta/a/tu_imagen.dcm")
            return
        ruta = candidatos[0]
        print(f"No se indico una ruta; mostrando la primera imagen encontrada: {ruta}")

    if not os.path.isfile(ruta):
        print(f"No se encontro el archivo '{ruta}'.")
        return

    mostrar_imagen(ruta, args.guardar)


if __name__ == "__main__":
    main()