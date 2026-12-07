"""
Convierte todas las imágenes DICOM (.dcm) de una carpeta a formato PNG,
guardándolas en una carpeta nueva con EXACTAMENTE el mismo nombre de archivo
(solo cambia la extensión .dcm -> .png).

Esto es útil para poder comparar/emparejar cada imagen real (RSNA, etc.)
con su contraparte generada usando el mismo nombre.

Requisitos:
    pip install pydicom opencv-python-headless numpy --break-system-packages
"""

import os
import glob
import numpy as np
import cv2
import pydicom


def convertir_dicom_a_png(carpeta_entrada: str, carpeta_salida: str, sobrescribir: bool = False) -> None:
    """
    carpeta_entrada: carpeta con archivos .dcm
    carpeta_salida:  carpeta donde se guardarán los .png (se crea si no existe)
    sobrescribir:    si False, se saltan los archivos que ya existan en carpeta_salida
    """
    if not os.path.isdir(carpeta_entrada):
        raise FileNotFoundError(f"La carpeta de entrada no existe: {carpeta_entrada}")

    os.makedirs(carpeta_salida, exist_ok=True)

    rutas_dcm = sorted(glob.glob(os.path.join(carpeta_entrada, "*.dcm")))
    total = len(rutas_dcm)

    if total == 0:
        print(f"No se encontraron archivos .dcm en '{carpeta_entrada}'.")
        return

    print(f"Encontrados {total} archivos .dcm en '{carpeta_entrada}'.")
    print(f"Guardando PNGs en '{carpeta_salida}'...\n")

    convertidas = 0
    omitidas = 0
    fallidas = 0

    for i, ruta in enumerate(rutas_dcm, start=1):
        nombre_base = os.path.splitext(os.path.basename(ruta))[0]
        ruta_salida = os.path.join(carpeta_salida, nombre_base + ".png")

        if not sobrescribir and os.path.exists(ruta_salida):
            omitidas += 1
            continue

        try:
            ds = pydicom.dcmread(ruta)
            img = ds.pixel_array.astype(np.float32)

            # Normalizar a rango 0-255 para guardar como PNG de 8 bits
            img -= img.min()
            maximo = img.max()
            if maximo > 0:
                img = (img / maximo) * 255.0
            img = img.astype(np.uint8)

            cv2.imwrite(ruta_salida, img)
            convertidas += 1

        except Exception as e:
            print(f"  [ERROR] No se pudo convertir '{ruta}': {e}")
            fallidas += 1

        if i % 100 == 0 or i == total:
            print(f"  Progreso: {i}/{total}")

    print("\n--- Resumen ---")
    print(f"Convertidas: {convertidas}")
    print(f"Omitidas (ya existían): {omitidas}")
    print(f"Fallidas: {fallidas}")


if __name__ == "__main__":
    from pathlib import Path
    # Raiz del proyecto: src/evaluation/convertir_dicom_a_png.py -> parents[2] = Tesis/
    RAIZ = Path(__file__).resolve().parents[2]
    # --- Ajusta estas dos rutas a tu caso ---
    CARPETA_DICOM = str(RAIZ / "data" / "raw" / "rsna" / "stage_2_train_images")  # .dcm originales
    CARPETA_PNG = str(RAIZ / "data" / "raw" / "rsna" / "stage_2_train_images_png")  # salida en .png

    convertir_dicom_a_png(CARPETA_DICOM, CARPETA_PNG, sobrescribir=False)
