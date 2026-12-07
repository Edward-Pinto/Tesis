"""
Organiza las imagenes DICOM del dataset RSNA Pneumonia por ViewPosition (AP/PA)
para poder calcular baricentros de Wasserstein separados por proyeccion.

Requisitos:
    pip install pydicom pandas

Uso:
    python organizar_por_viewposition.py
    python organizar_por_viewposition.py --input /ruta/a/dicoms --output /ruta/manifest.csv
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import pydicom


def extraer_metadata(dcm_path: Path) -> dict:
    """Lee solo el header (stop_before_pixels=True: mas rapido, no carga pixel_array)."""
    ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)

    return {
        "filename": dcm_path.name,
        "filepath": str(dcm_path),
        # Tag clave para agrupar por proyeccion:
        "view_position": getattr(ds, "ViewPosition", None),          # (0018,5101) -> 'AP' / 'PA'
        # Tags complementarios, utiles para documentar/controlar otros confounds:
        "body_part": getattr(ds, "BodyPartExamined", None),           # (0018,0015)
        "photometric_interp": getattr(ds, "PhotometricInterpretation", None),  # (0028,0004) MONOCHROME1/2
        "patient_orientation": getattr(ds, "PatientOrientation", None),  # (0020,0020) -- no es lo mismo que ViewPosition
        "rows": getattr(ds, "Rows", None),
        "columns": getattr(ds, "Columns", None),
        "voi_lut_function": getattr(ds, "VOILUTFunction", None),      # si existe, indica que curva VOI-LUT aplicar
        "has_window_center": hasattr(ds, "WindowCenter"),
        "bits_stored": getattr(ds, "BitsStored", None),
    }


def construir_manifest(input_dir: str) -> pd.DataFrame:
    input_dir = Path(input_dir)
    # Solo archivos DICOM (.dcm), excluyendo explicitamente PNGs
    dcm_files = sorted(input_dir.rglob("*.dcm"))

    if not dcm_files:
        raise FileNotFoundError(f"No se encontraron .dcm en {input_dir}")

    registros = []
    for f in dcm_files:
        try:
            registros.append(extraer_metadata(f))
        except Exception as e:
            registros.append({"filename": f.name, "filepath": str(f), "error": str(e)})

    df = pd.DataFrame(registros)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/rsna/stage_2_train_images",
                        help="Carpeta con los .dcm del RSNA (default: data/raw/rsna/stage_2_train_images)")
    parser.add_argument("--output", default="results/info/manifest_viewposition.csv",
                        help="Ruta del CSV de salida (default: results/info/manifest_viewposition.csv)")
    args = parser.parse_args()

    # Crear directorio de salida si no existe
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = construir_manifest(args.input)
    df.to_csv(args.output, index=False)

    print(f"Manifest guardado en: {args.output}")
    print("\nDistribucion por ViewPosition:")
    print(df["view_position"].value_counts(dropna=False))

    print("\nDistribucion por PhotometricInterpretation (importante: MONOCHROME1 se ve invertido si no se corrige):")
    print(df["photometric_interp"].value_counts(dropna=False))

    # Ejemplo de como quedarian los subgrupos para el calculo del baricentro:
    for vp, grupo in df.groupby("view_position"):
        print(f"\nGrupo '{vp}': {len(grupo)} imagenes -> usar solo este subconjunto para su baricentro")


if __name__ == "__main__":
    main()
