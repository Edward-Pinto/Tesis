#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Calcula dens_rel (baricentro) por cfg en reevaluaciones v3 finalistas (Paso 2 completo)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src" / "preprocessing" / "gridsearch"))
sys.path.insert(0, str(RAIZ / "src" / "preprocessing" / "baricentro_pipeline"))

import metricas_extra as me
from config import RUTA_PASO7_POR_VISTA


def _parse_float_weights(w: str):
    parts = [p.strip() for p in str(w).split(";") if p.strip()]
    return [float(p) for p in parts]


def main() -> int:
    corridas = [
        ("AP", RAIZ / "results" / "gridsearch" / "reevaluacion_v3_AP_finalistas"),
        ("AP_64", RAIZ / "results" / "gridsearch" / "reevaluacion_v3_AP_64_finalistas"),
        ("PA", RAIZ / "results" / "gridsearch" / "reevaluacion_v3_PA_finalistas"),
        ("PA_64", RAIZ / "results" / "gridsearch" / "reevaluacion_v3_PA_64_finalistas"),
    ]
    all_rows = []
    for vista_res_name, base in corridas:
        vista = vista_res_name.split("_")[0]  # AP o PA
        pares_csv = base / "pares_corregidos.csv"
        if not pares_csv.exists():
            print(f"Falta {pares_csv}")
            continue
        df = pd.read_csv(pares_csv, dtype={"imagenes_usadas": str, "pesos": str})
        d7 = Path(RUTA_PASO7_POR_VISTA[vista])
        # inferir resolucion desde nombres de trabajo o columna
        work = base / "work"
        if not work.exists():
            print(f"Falta work {work}")
            continue
        for _, row in df.iterrows():
            if str(row.get("estado", "")) == "copia_fuente":
                continue
            cfg_id = int(row["cfg_id"])
            sem = int(row["semilla"])
            grupo_idx = int(row["grupo_idx"])
            imgs = str(row["imagenes_usadas"]).split(";")
            if len(imgs) != 2:
                continue
            id_a, id_b = imgs[0].strip(), imgs[1].strip()
            pesos = _parse_float_weights(row["pesos"])

            # localizar archivo npy: work/cfgXX/semYY/*/g{grupo_idx:04d}.npy
            cfg_dir = work / f"cfg{cfg_id:02d}" / f"sem{sem}"
            if not cfg_dir.exists():
                continue
            found = None
            for sub in cfg_dir.iterdir():
                if not sub.is_dir():
                    continue
                cand = sub / f"g{grupo_idx:04d}.npy"
                if cand.exists():
                    found = cand
                    break
            if found is None:
                # intentar nombre alterno sin padding exacto
                for sub in cfg_dir.iterdir():
                    if not sub.is_dir():
                        continue
                    cands = list(sub.glob(f"g{grupo_idx}*.npy"))
                    if cands:
                        found = cands[0]
                        break
            if found is None:
                continue

            try:
                fa = np.load(d7 / f"{id_a}.npy")
                fb = np.load(d7 / f"{id_b}.npy")
                syn = np.load(found)
            except Exception as e:
                print(f"Error cargando {found}: {e}")
                continue

            # metricas_extra espera arrays en [0,1] o uint8; normalizar si vienen como float step7
            def to_float01(a):
                a = np.array(a, dtype=np.float64)
                if a.ndim == 3:
                    a = a.mean(axis=2)
                mn, mx = float(np.nanmin(a)), float(np.nanmax(a))
                if mx > mn + 1e-12:
                    a = (a - mn) / (mx - mn)
                else:
                    a = np.zeros_like(a)
                return a

            fa01 = to_float01(fa)
            fb01 = to_float01(fb)
            syn01 = to_float01(syn)

            try:
                res = me.densidad_bordes_relativa(syn01, [fa01, fb01], pesos=pesos)
            except Exception as e:
                print(f"dens err {found}: {e}")
                continue

            all_rows.append({
                "corrida": vista_res_name,
                "vista": vista,
                "resolucion": int(row["resolucion"]) if "resolucion" in row else (64 if "64" in vista_res_name else 224),
                "cfg_id": cfg_id,
                "semilla": sem,
                "grupo_idx": grupo_idx,
                "img_a": id_a,
                "img_b": id_b,
                "peso_a": pesos[0],
                "peso_b": pesos[1],
                "dens_ref": float(res["dens_ref"]),
                "dens_sint": float(res["dens_sintetica"]),
                "dens_rel_bary": float(res["dens_rel"]),
                "estado": str(row.get("estado", "ok")),
            })

    out_df = pd.DataFrame(all_rows)
    out_csv = RAIZ / "results" / "gridsearch" / "dens_rel_reevaluacion_por_cfg.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Guardado: {out_csv} ({len(out_df)} filas)")

    # resumen por corrida/cfg
    if len(out_df) == 0:
        return 0
    resumen_lines = [
        "# dens_rel (baricentro) por cfg — reevaluaciones v3 finalistas",
        "",
        "Fuente: work/*.npy de reevaluaciones; métricas con `metricas_extra.densidad_bordes_relativa` (params por defecto).",
        "",
    ]
    for (corrida, cfg_id), g in out_df.groupby(["corrida", "cfg_id"]):
        dr = g["dens_rel_bary"].astype(float)
        resumen_lines.append(f"## {corrida} cfg {cfg_id} (n={len(g)})")
        resumen_lines.append(f"- dens_rel mean={dr.mean():.4f}, sd={dr.std(ddof=1):.4f}, min={dr.min():.4f}, max={dr.max():.4f}")
        resumen_lines.append("")
    (RAIZ / "results" / "gridsearch" / "dens_rel_reevaluacion_por_cfg_resumen.md").write_text("\n".join(resumen_lines), encoding="utf-8")
    print("Resumen escrito.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
