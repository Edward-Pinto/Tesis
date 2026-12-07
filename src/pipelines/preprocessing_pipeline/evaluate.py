"""Paso 5: resumen comparativo de las tecnicas a partir de reports/barycenter_*.csv.

Script INDEPENDIENTE: define aqui mismo su carpeta de reportes (bloque CONFIG).
No importa common.py ni config.py.

La prueba definitiva sigue siendo el rendimiento del clasificador con/sin sinteticas.

Entrada : reports/barycenter_*.csv
Salida  : reports/resumen.csv (tabla impresa y guardada)

Uso:
    python evaluate.py                       # carpeta por defecto
    python evaluate.py --report-dir <otra>   # otra carpeta de reportes
"""
import argparse
from pathlib import Path

import pandas as pd

# =========================================================== CONFIG (editar aqui)
ROOT = Path(__file__).resolve().parents[2]                  # raiz Tesis/
REPORT_DIR = ROOT / "data" / "processed" / "reports"        # carpeta con barycenter_*.csv
# ===========================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = ap.parse_args()

    files = sorted(args.report_dir.glob("barycenter_*.csv"))
    if not files:
        print("No hay reportes. Ejecuta barycenter.py primero.")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["ok"] = df["estado"] == "ok"
    summary = df.groupby(["tecnica", "vista"]).agg(
        n=("estado", "size"), tasa_ok=("ok", "mean"),
        mean=("mean", "mean"), std=("std", "mean"), black_frac=("black_frac", "mean"),
        ssim_a=("ssim_a", "mean"), ssim_b=("ssim_b", "mean"),
        psnr_a=("psnr_a", "mean"), psnr_b=("psnr_b", "mean")).round(3)
    pd.set_option("display.width", 200)
    print(summary)
    summary.to_csv(args.report_dir / "resumen.csv")


if __name__ == "__main__":
    main()