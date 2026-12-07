"""Paso 5 (adaptado): resumen desde stage_6 -> guarda resumen.csv en stage_6.
"""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(r"E:\Tesis")
REPORT_DIR = ROOT / "results" / "preprocessing_pipeline" / "stage_6"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = ap.parse_args()
    files = sorted(args.report_dir.glob("barycenter_*.csv"))
    if not files:
        print("No hay reportes. Ejecuta barycenter_adapted primero."); return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["ok"] = df["estado"].astype(str).str.strip() == "ok"
    agg = {"estado": "size", "ok": "mean"}
    for c in ["mean", "std", "black_frac", "ssim_a", "ssim_b", "psnr_a", "psnr_b"]:
        if c in df.columns:
            agg[c] = "mean"
    summary = df.groupby(["tecnica", "vista"], dropna=False).agg(agg).round(3).rename(columns={"estado": "n", "ok": "tasa_ok"})
    pd.set_option("display.width", 200)
    print(summary)
    summary.to_csv(args.report_dir / "resumen.csv")
    print(f"Guardado: {args.report_dir / 'resumen.csv'}")

if __name__ == "__main__":
    main()
