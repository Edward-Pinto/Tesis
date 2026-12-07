# -*- coding: utf-8 -*-
"""
Revisa PhotometricInterpretation en DICOMs de una carpeta.
Uso:
    python src/evaluation/revisar_monochrome.py --dir E:\\Tesis\\data\\processed\\Final_preprocesed\\step_1\\Neumonia
"""

import argparse
import os
from pathlib import Path

import pydicom


def revisar(carpeta: str):
    carpeta_p = Path(carpeta)
    if not carpeta_p.exists():
        print(f"No existe la carpeta: {carpeta_p}")
        return

    dcm_files = []
    for root, _, files in os.walk(carpeta_p):
        for f in files:
            if f.lower().endswith(".dcm"):
                dcm_files.append(Path(root) / f)

    if not dcm_files:
        print(f"No se encontraron archivos .dcm en {carpeta_p}")
        return

    print(f"Encontrados {len(dcm_files)} archivos .dcm en {carpeta_p}")
    no_mono2 = []
    errores = []

    for p in dcm_files:
        try:
            # Leer solo metadatos para ser más rápido
            ds = pydicom.dcmread(str(p), stop_before_pixels=True, force=True)
            phot = getattr(ds, "PhotometricInterpretation", None)
            if phot != "MONOCHROME2":
                no_mono2.append((str(p), phot))
        except Exception as e:
            errores.append((str(p), str(e)))

    print(f"Con PhotometricInterpretation == MONOCHROME2: {len(dcm_files) - len(no_mono2) - len(errores)}")
    print(f"Distintos a MONOCHROME2: {len(no_mono2)}")
    print(f"Errores al leer: {len(errores)}")

    if no_mono2:
        print("\nEjemplos distintos a MONOCHROME2 (max 20):")
        for p, phot in no_mono2[:20]:
            print(f"  {p} -> {phot}")

    if errores:
        print("\nErrores (max 10):")
        for p, err in errores[:10]:
            print(f"  {p} -> {err}")


def main():
    parser = argparse.ArgumentParser(description="Revisa PhotometricInterpretation en DICOMs")
    parser.add_argument("--dir", required=True, help="Carpeta con archivos .dcm")
    args = parser.parse_args()
    revisar(args.dir)


if __name__ == "__main__":
    main()
