#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Calcula métricas extra (densidad de bordes relativa) para los 120 pares
de la inspección visual (Paso 2 del plan), usando las imágenes FINALES
(PNG) generadas en results/inspeccion_visual/imagenes (mismas que se inspeccionan).
Guarda: results/inspeccion_visual/metricas_extra_pares.csv y un resumen .md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src" / "preprocessing" / "gridsearch"))

import metricas_extra as me


def cargar_png_gray_float01(p: Path) -> np.ndarray:
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(str(p))
    return im.astype(np.float64) / 255.0


def main() -> int:
    pares_path = RAIZ / "results" / "inspeccion_visual" / "pares.csv"
    df = pd.read_csv(pares_path, dtype=str)
    df["grupo_idx"] = df.groupby(["vista", "resolucion"]).cumcount()

    out_rows = []
    for _, row in df.iterrows():
        vista = str(row["vista"])
        res = int(row["resolucion"])
        gidx = int(row["grupo_idx"])
        imgs = str(row["imagenes_usadas"]).split(";")
        if len(imgs) != 2:
            raise ValueError(f"esperaba 2 imagenes, got {imgs}")
        id_a, id_b = imgs[0].strip(), imgs[1].strip()
        pesos = [float(w.strip()) for w in str(row["pesos"]).split(";")]

        vista_res = f"{vista}_{res}"
        base = RAIZ / "results" / "inspeccion_visual" / "imagenes" / vista_res
        # fuentes finales usadas en inspección
        fa = cargar_png_gray_float01(base / f"fuente_{id_a}.png".replace("-", "_"))
        # en el filesystem aparecen con guiones convertidos? revisar nombres reales
        # pero en el listing vi: fuente_0523a43b_64f4_4ffb_81dd_1e6be8009178.png (con guiones bajos en el nombre mostrado?)
        # mejor: buscar por prefijo
        pass

    # rehacer con búsqueda robusta
    out_rows = []
    for _, row in df.iterrows():
        vista = str(row["vista"])
        res = int(row["resolucion"])
        gidx = int(row["grupo_idx"])
        imgs = str(row["imagenes_usadas"]).split(";")
        id_a, id_b = imgs[0].strip(), imgs[1].strip()
        pesos = [float(w.strip()) for w in str(row["pesos"]).split(";")]

        vista_res = f"{vista}_{res}"
        base = RAIZ / "results" / "inspeccion_visual" / "imagenes" / vista_res

        # buscar archivos fuente que contienen el id (sin guiones)
        def find_fuente(pid: str) -> Path:
            # el nombre en disco puede usar guiones bajos: fuente_<pid con _>.png
            candidates = list(base.glob(f"fuente_*{pid[:8]}*.png"))
            if candidates:
                return candidates[0]
            # fallback: probar reemplazo
            p2 = base / f"fuente_{pid}.png"
            if p2.exists():
                return p2
            # último intento: reemplazar - por _
            p3 = base / f"fuente_{pid.replace('-', '_')}.png"
            if p3.exists():
                return p3
            raise FileNotFoundError(f"No encuentro fuente para {pid} en {base}")

        fa_p = find_fuente(id_a)
        fb_p = find_fuente(id_b)
        fa = cargar_png_gray_float01(fa_p)
        fb = cargar_png_gray_float01(fb_p)

        im_bary_p = base / f"baricentro_g{gidx:04d}.png"
        im_euc_p = base / f"euclidiano_g{gidx:04d}.png"
        bary = cargar_png_gray_float01(im_bary_p)
        euc = cargar_png_gray_float01(im_euc_p)

        res_bary = me.densidad_bordes_relativa(bary, [fa, fb], pesos=pesos)
        res_euc = me.densidad_bordes_relativa(euc, [fa, fb], pesos=pesos)

        out_rows.append({
            "vista": vista,
            "resolucion": res,
            "par_id": row.get("par_id", ""),
            "grupo_idx": gidx,
            "img_a": id_a,
            "img_b": id_b,
            "peso_a": pesos[0],
            "peso_b": pesos[1],
            "dens_ref": res_bary["dens_ref"],
            "dens_bary": res_bary["dens_sintetica"],
            "dens_rel_bary": res_bary["dens_rel"],
            "dens_euc": res_euc["dens_sintetica"],
            "dens_rel_euc": res_euc["dens_rel"],
            "delta_dens_rel_euc_minus_bary": res_euc["dens_rel"] - res_bary["dens_rel"],
        })

    out_df = pd.DataFrame(out_rows)
    out_csv = RAIZ / "results" / "inspeccion_visual" / "metricas_extra_pares.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Guardado: {out_csv} ({len(out_df)} filas)")

    resumen_lines = [
        "# Métricas extra (Paso 2) — densidad de bordes relativa",
        "",
        "Fuente: `results/inspeccion_visual/metricas_extra_pares.csv`. Parámetros Canny por defecto de `metricas_extra.py` (umbral relativo, sigma=1.0, k_alto=0.30, k_bajo=0.15, máscara elíptica). Métricas calculadas sobre imágenes **finales** (PNG de inspección: fuentes/baricentro/euclidiano post-proceso).",
        "",
        "## Resumen por vista/resolución (media ± DE)",
        "",
        "| vista | res | n | dens_rel bary (mean±sd) | dens_rel euc (mean±sd) | Δ(dens_rel euc−bary) (mean±sd) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for (vista, res), g in out_df.groupby(["vista", "resolucion"]):
        db = g["dens_rel_bary"].astype(float)
        de = g["dens_rel_euc"].astype(float)
        dd = g["delta_dens_rel_euc_minus_bary"].astype(float)
        resumen_lines.append(
            f"| {vista} | {res} | {len(g)} | {db.mean():.4f} ± {db.std(ddof=1):.4f} | "
            f"{de.mean():.4f} ± {de.std(ddof=1):.4f} | {dd.mean():.4f} ± {dd.std(ddof=1):.4f} |"
        )

    # IC bootstrap simple (95%) para delta por grupo
    def boot_ci_mean(x, nboot=1000, seed=42):
        rng = np.random.default_rng(seed)
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return (np.nan, np.nan)
        boots = []
        for _ in range(nboot):
            samp = rng.choice(x, size=len(x), replace=True)
            boots.append(float(np.mean(samp)))
        return (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))

    resumen_lines.append("")
    resumen_lines.append("## IC 95% (bootstrap, 1000 remuestreos) sobre medias")
    resumen_lines.append("")
    resumen_lines.append("| vista | res | mean dens_rel bary [IC95%] | mean dens_rel euc [IC95%] | mean Δ(euc−bary) [IC95%] |")
    resumen_lines.append("|---|---:|---:|---:|---:|")
    for (vista, res), g in out_df.groupby(["vista", "resolucion"]):
        db = g["dens_rel_bary"].astype(float).values
        de = g["dens_rel_euc"].astype(float).values
        dd = g["delta_dens_rel_euc_minus_bary"].astype(float).values
        cib = boot_ci_mean(db)
        cie = boot_ci_mean(de)
        cid = boot_ci_mean(dd)
        resumen_lines.append(
            f"| {vista} | {res} | {np.nanmean(db):.4f} [{cib[0]:.4f},{cib[1]:.4f}] | "
            f"{np.nanmean(de):.4f} [{cie[0]:.4f},{cie[1]:.4f}] | "
            f"{np.nanmean(dd):.4f} [{cid[0]:.4f},{cid[1]:.4f}] |"
        )

    # par 002 AP 224
    par002 = out_df[(out_df["vista"] == "AP") & (out_df["resolucion"] == 224) & (out_df["grupo_idx"] == 1)]
    resumen_lines.append("")
    resumen_lines.append("## Verificación manual solicitada (plan): par 002 AP 224")
    resumen_lines.append("")
    if not par002.empty:
        r = par002.iloc[0]
        resumen_lines.append(f"- **par_id/grupo_idx:** {r['par_id']} / grupo_idx=1. Fuentes: `{r['img_a']}`, `{r['img_b']}`; pesos ({r['peso_a']:.2f},{r['peso_b']:.2f}).")
        resumen_lines.append(f"- dens_rel_bary = **{r['dens_rel_bary']:.4f}**, dens_rel_euc = **{r['dens_rel_euc']:.4f}**, Δ(euc−bary) = **{r['delta_dens_rel_euc_minus_bary']:.4f}**.")
        if float(r["dens_rel_euc"]) > float(r["dens_rel_bary"]):
            resumen_lines.append("- Conclusión: el **euclidiano muestra dens_rel mayor** que el baricentro en este par (coincide con lo esperado por el plan).")
        else:
            resumen_lines.append("- Atención: en este par el euclidiano **no** muestra dens_rel mayor; revisar figuras manualmente.")
    else:
        resumen_lines.append("- No se encontró el par 002 AP 224 (grupo_idx=1).")

    resumen_path = RAIZ / "results" / "inspeccion_visual" / "metricas_extra_resumen_paso2.md"
    resumen_path.write_text("\n".join(resumen_lines), encoding="utf-8")
    print(f"Resumen: {resumen_path}")

    print("\n== Resumen por vista/res ==")
    print(out_df.groupby(["vista", "resolucion"])[["dens_rel_bary", "dens_rel_euc", "delta_dens_rel_euc_minus_bary"]].agg(["mean", "std", "count"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
