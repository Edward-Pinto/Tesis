"""
Copia las imagenes DICOM del RSNA en subcarpetas por ViewPosition (AP/PA),
usando el manifest CSV generado previamente si esta disponible (mas barato:
no hay que volver a leer cada .dcm), o escaneando los headers directamente
si no se tiene el CSV a mano.

Rutas por defecto (relativas a la raiz del proyecto):
    input:  data/raw/rsna/stage_2_tran_images
    output: data/processed/split

Uso:
    # Con rutas por defecto (data/raw/rsna/stage_2_tran_images -> data/processed/split)
    python copiar_por_viewposition.py

    # A partir del manifest (recomendado, mas rapido)
    python copiar_por_viewposition.py --manifest manifest_viewposition.csv

    # Sin manifest, escaneando los .dcm directamente (solo header, no pixel_array)
    python copiar_por_viewposition.py --input /ruta/a/dicoms --output /ruta/salida
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd
import pydicom


def normalizar_view_position(vp) -> str:
    """Nombre de subcarpeta a usar para un ViewPosition dado."""
    if vp is None or (isinstance(vp, float) and pd.isna(vp)) or str(vp).strip() == "":
        return "UNKNOWN"
    vp = str(vp).strip().upper()
    if vp in ("AP", "PA"):
        return vp
    return "OTHER"  # por si aparece LL/RL u otro valor inesperado


def desde_manifest(manifest_path: str) -> pd.DataFrame:
    """Ruta barata: filepath + view_position ya estan en el CSV, no hay que releer los .dcm."""
    df = pd.read_csv(manifest_path)
    if "filepath" not in df.columns or "view_position" not in df.columns:
        raise ValueError("El manifest debe tener columnas 'filepath' y 'view_position'")
    df["grupo"] = df["view_position"].apply(normalizar_view_position)
    return df[["filepath", "grupo"]]


def desde_directorio(input_dir: str) -> pd.DataFrame:
    """Fallback sin manifest: lee solo el header de cada .dcm (stop_before_pixels=True),
    mucho mas barato que decodificar el pixel_array."""
    input_dir = Path(input_dir)
    registros = []
    for f in sorted(input_dir.rglob("*.dcm")):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            vp = getattr(ds, "ViewPosition", None)
        except Exception:
            vp = None
        registros.append({"filepath": str(f), "grupo": normalizar_view_position(vp)})
    return pd.DataFrame(registros)


def copiar_archivos(df: pd.DataFrame, output_dir: str) -> dict:
    output_dir = Path(output_dir)
    conteo = {}

    for _, row in df.iterrows():
        origen = Path(row["filepath"])
        grupo = row["grupo"]

        if not origen.exists():
            print(f"[AVISO] no existe, se omite: {origen}")
            continue

        destino_dir = output_dir / grupo
        destino_dir.mkdir(parents=True, exist_ok=True)
        destino = destino_dir / origen.name

        shutil.copy2(origen, destino)  # copy2 preserva metadata del archivo
        conteo[grupo] = conteo.get(grupo, 0) + 1

    return conteo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", help="CSV de organizar_por_viewposition.py (ruta barata)")
    parser.add_argument(
        "--input",
        default="data/raw/rsna/stage_2_train_images",
        help="Carpeta con los .dcm (fallback si no hay manifest). "
             "Por defecto: data/raw/rsna/stage_2_tran_images",
    )
    parser.add_argument(
        "--output",
        default="data/processed/split",
        help="Carpeta de salida (se crean AP/PA/OTHER/UNKNOWN). "
             "Por defecto: data/processed/split",
    )
    args = parser.parse_args()

    if not args.manifest and not args.input:
        parser.error("Debes pasar --manifest o --input")

    if args.manifest:
        print(f"Usando manifest existente: {args.manifest} (no se vuelve a leer cada .dcm)")
        df = desde_manifest(args.manifest)
    else:
        print(f"No hay manifest, escaneando headers de: {args.input}")
        df = desde_directorio(args.input)

    conteo = copiar_archivos(df, args.output)

    print("\nArchivos copiados por grupo:")
    for grupo, n in sorted(conteo.items()):
        print(f"  {grupo}: {n}")


if __name__ == "__main__":
    main()
