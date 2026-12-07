#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Paso 3: análisis por terciles de similitud entre fuentes (SSIM_fuentes A-B).
Calcula ΔSSIM = SSIM(bary, fuentes_mean_proxy?) y Δdens_rel en los 120 pares
de inspeccion_visual; reporta por tercil con IC bootstrap (1000).
Guarda: results/inspeccion_visual/terciles_inspeccion.csv y .md (+ figura PNG).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

try:
    from skimage.metrics import structural_similarity as ssim
except Exception:
    ssim = None

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src" / "preprocessing" / "baricentro_pipeline"))

from config import RUTA_PASO7_POR_VISTA


def ssim_fuentes(fa: np.ndarray, fb: np.ndarray) -> float:
    if ssim is None:
        raise RuntimeError("scikit-image no disponible (ssim). Instalar scikit-image.")
    def n01(a):
        a = np.array(a, dtype=np.float64)
        if a.ndim == 3:
            a = a.mean(axis=2)
        mn, mx = float(np.nanmin(a)), float(np.nanmax(a))
        if mx > mn + 1e-12:
            a = (a - mn) / (mx - mn)
        else:
            a = np.zeros_like(a)
        return a
    a = n01(fa)
    b = n01(fb)
    return float(ssim(a, b, data_range=1.0))


def boot_ci_mean(x, nboot=1000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    boots = []
    for _ in range(nboot):
        samp = rng.choice(x, size=len(x), replace=True)
        boots.append(float(np.mean(samp)))
    return (float(np.mean(x)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def main() -> int:
    pares_csv = RAIZ / "results" / "inspeccion_visual" / "pares.csv"
    met_csv = RAIZ / "results" / "inspeccion_visual" / "metricas_extra_pares.csv"
    dfp = pd.read_csv(pares_csv, dtype=str)
    dfm = pd.read_csv(met_csv, dtype=str)

    dfp["grupo_idx"] = dfp.groupby(["vista", "resolucion"]).cumcount()
    dfm2 = dfm.copy()
    dfm2["resolucion"] = dfm2["resolucion"].astype(int)
    dfm2["grupo_idx"] = dfm2["grupo_idx"].astype(int)
    dfp2 = dfp[["vista", "resolucion", "grupo_idx", "par_id", "SSIM_vs_euclid", "PSNR_vs_euclid", "SSIM_euclid_vs_fuentes", "PSNR_euclid_vs_fuentes", "delta_SSIM_vs_euclid_ref"]].copy()
    dfp2["resolucion"] = dfp2["resolucion"].astype(int)
    dfp2["grupo_idx"] = dfp2["grupo_idx"].astype(int)
    merged = pd.merge(dfm2, dfp2, on=["vista", "resolucion", "grupo_idx"], how="left", suffixes=("", "_p"))

    sims = []
    for _, r in merged.iterrows():
        vista = r["vista"]
        d7 = Path(RUTA_PASO7_POR_VISTA[vista])
        fa = np.load(d7 / f"{r['img_a']}.npy")
        fb = np.load(d7 / f"{r['img_b']}.npy")
        sims.append(ssim_fuentes(fa, fb))
    merged["ssim_fuentes_ab"] = sims

    merged["dens_rel_bary"] = merged["dens_rel_bary"].astype(float)
    merged["dens_rel_euc"] = merged["dens_rel_euc"].astype(float)
    merged["delta_dens_rel_euc_minus_bary"] = merged["delta_dens_rel_euc_minus_bary"].astype(float)
    if "delta_SSIM_vs_euclid_ref" in merged.columns:
        merged["delta_ssim_bary_minus_euc_vs_fuentes"] = pd.to_numeric(merged["delta_SSIM_vs_euclid_ref"], errors="coerce")
    else:
        merged["delta_ssim_bary_minus_euc_vs_fuentes"] = np.nan

    merged["tercil"] = pd.qcut(merged["ssim_fuentes_ab"], q=3, labels=["T1_baja_sim", "T2_media_sim", "T3_alta_sim"])

    out_csv = RAIZ / "results" / "inspeccion_visual" / "terciles_inspeccion.csv"
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Guardado: {out_csv}")

    lines = [
        "# Análisis por terciles (Paso 3) — similitud entre fuentes",
        "",
        "Definición: `sim_fuentes_ab = SSIM(fuenteA_paso7, fuenteB_paso7)` (normalizado [0,1]). Terciles globales sobre 120 pares.",
        "",
        "Métricas reportadas:",
        "- `Δdens_rel = dens_rel_euc - dens_rel_bary` (de `metricas_extra_pares.csv`).",
        "- `ΔSSIM_bary−euc_vs_fuentes` = columna `delta_SSIM_vs_euclid_ref` de `pares.csv` (si está disponible).",
        "",
        "IC 95% por bootstrap (1000 remuestreos, seed=0) sobre la media.",
        "",
        "| Tercil | n | sim_fuentes_ab mean [IC95%] | mean Δdens_rel(euc−bary) [IC95%] | mean ΔSSIM(bary−euc vs fuentes) [IC95%] |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in ["T1_baja_sim", "T2_media_sim", "T3_alta_sim"]:
        g = merged[merged["tercil"] == t]
        m1, lo1, hi1 = boot_ci_mean(g["ssim_fuentes_ab"].values, seed=0)
        m2, lo2, hi2 = boot_ci_mean(g["delta_dens_rel_euc_minus_bary"].values, seed=1)
        m3, lo3, hi3 = boot_ci_mean(g["delta_ssim_bary_minus_euc_vs_fuentes"].values, seed=2)
        lines.append(f"| {t} | {len(g)} | {m1:.4f} [{lo1:.4f},{hi1:.4f}] | {m2:.4f} [{lo2:.4f},{hi2:.4f}] | {m3:.4f} [{lo3:.4f},{hi3:.4f}] |")

    lines.append("")
    lines.append("## Por vista/resolución (resumen rápido)")
    lines.append("")
    for (v, r), g in merged.groupby(["vista", "resolucion"]):
        m2, lo2, hi2 = boot_ci_mean(g["delta_dens_rel_euc_minus_bary"].values, seed=10)
        lines.append(f"- {v} {r}: mean Δdens_rel={m2:.4f} [{lo2:.4f},{hi2:.4f}] (n={len(g)})")

    out_md = RAIZ / "results" / "inspeccion_visual" / "terciles_inspeccion.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Guardado: {out_md}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        labels = ["T1 (baja sim)", "T2 (media sim)", "T3 (alta sim)"]
        data = [merged.loc[merged["tercil"] == t, "delta_dens_rel_euc_minus_bary"].values for t in ["T1_baja_sim", "T2_media_sim", "T3_alta_sim"]]
        axes[0].boxplot(data)
        axes[0].set_xticks([1, 2, 3])
        axes[0].set_xticklabels(labels)
        axes[0].axhline(0, color="gray", linestyle="--", lw=1)
        axes[0].set_title("Δdens_rel (euc−bary) por tercil")
        axes[0].set_ylabel("Δdens_rel")

        data2 = [merged.loc[merged["tercil"] == t, "delta_ssim_bary_minus_euc_vs_fuentes"].values for t in ["T1_baja_sim", "T2_media_sim", "T3_alta_sim"]]
        axes[1].boxplot(data2)
        axes[1].set_xticks([1, 2, 3])
        axes[1].set_xticklabels(["T1", "T2", "T3"])
        axes[1].axhline(0, color="gray", linestyle="--", lw=1)
        axes[1].set_title("ΔSSIM (bary−euc vs fuentes) por tercil")
        axes[1].set_ylabel("ΔSSIM")
        fig.tight_layout()
        fig_path = RAIZ / "results" / "inspeccion_visual" / "terciles_inspeccion.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"Guardado: {fig_path}")
    except Exception as e:
        print(f"No se pudo generar figura: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
