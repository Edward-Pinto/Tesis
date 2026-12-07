# -*- coding: utf-8 -*-
"""Reevaluación de los finalistas del grid search v3 con los pares corregidos.

Motivo
------
Antes de la corrección del 2026-11-29, `io_utils.crear_grupos_por_clase()` numeraba
los grupos desde 0 dentro de cada clase y `calidad_grid.generar_baricentros()` guardaba
los .npy solo con ese número. La última clase (`Normal`) sobrescribía los archivos de
las otras dos: 12 de cada 18 pares se evaluaban con el baricentro de otra clase.

Este script NO rehace toda la grilla. Toma los configuraciones que sobrevivieron
(`seleccionada=True` en la última ronda de cada etapa), más la ganadora y la baseline,
y vuelve a calcular sus 18 pares por semilla usando los `step_7` ya existentes.
La caché de baricentros es propia de esta reevaluación: no reutiliza la caché viciada.

Salida
------
`results/gridsearch/reevaluacion_v3_finalistas_<corrida>/` con:
  - `pares_corregidos.csv`  una fila por (config, semilla, par)
  - `resumen_configs.csv`   una fila por configuración, promediando semillas
  - `configs.json`          configuraciones evaluadas
  - `informe.md`            ganador corregido vs ganador v3
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

try:  # consola de Windows: evitar cp1252 al imprimir Δ/±
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

RAIZ = Path(__file__).resolve().parents[2]
GS = RAIZ / "src" / "preprocessing" / "gridsearch"
BAR = RAIZ / "src" / "preprocessing" / "baricentro_pipeline"
for carpeta in (str(GS), str(BAR)):
    if carpeta not in sys.path:
        sys.path.insert(0, carpeta)

import calidad_grid as cal  # noqa: E402
import parametros_grid_v3 as Pgrid  # noqa: E402
import pasos_grid as pg  # noqa: E402

CORRIDAS = (
    ("corrida_v3_AP", "AP", 224),
    ("corrida_v3_PA", "PA", 224),
    ("corrida_v3_AP_64", "AP", 64),
    ("corrida_v3_PA_64", "PA", 64),
)


def clave(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, default=str)


def tabla_markdown(df: pd.DataFrame) -> str:
    """Tabla Markdown sin depender de `tabulate`."""
    cabecera = "| " + " | ".join(str(c) for c in df.columns) + " |"
    separador = "| " + " | ".join("---" for _ in df.columns) + " |"
    filas = []
    for _, fila in df.iterrows():
        celdas = []
        for valor in fila:
            if isinstance(valor, float):
                celdas.append(f"{valor:.4f}" if np.isfinite(valor) else "—")
            else:
                celdas.append(str(valor))
        filas.append("| " + " | ".join(celdas) + " |")
    return "\n".join([cabecera, separador] + filas)


def cfg_desde_fila(fila: pd.Series) -> dict:
    """Reconstruye un `mejor_config` desde las columnas p<etapa>_<param> del CSV."""
    cfg: dict = {}
    for etapa in pg.PASOS_IMAGEN + ["8a", "8b"]:
        cfg[etapa] = {}
        for param, valores in Pgrid.GRILLAS[etapa].items():
            # Una columna ausente o con NaN equivale al valor por defecto de
            # la grilla. Omitir el parámetro cambia el hash de la cfg y hace
            # creer que la cadena de la v3 no existe.
            ref = valores[0]
            valor = ref
            col = f"p{etapa}_{param}"
            if col in fila.index and pd.notna(fila[col]):
                texto = str(fila[col]).strip()
                if isinstance(ref, bool):
                    valor = texto.lower() == "true"
                elif isinstance(ref, int):
                    valor = int(float(texto))
                elif isinstance(ref, float):
                    valor = float(texto)
                elif ref is None:
                    valor = None if texto.lower() in ("none", "nan", "") else texto
                else:
                    valor = texto
            cfg[etapa][param] = valor
    return cfg


def candidatos(corrida: Path) -> tuple[list[dict], dict]:
    """Finalistas por etapa + ganadora v3 + baseline, sin duplicados."""
    resumen = pd.read_csv(corrida / "resumenes" / "resumen_global.csv")
    mejores = json.loads((corrida / "mejores_parametros.json").read_text(encoding="utf-8"))
    sel = resumen[resumen["seleccionada"].astype(bool) & (resumen["ronda"] > 0)].copy()
    if not sel.empty:
        ultima = sel.groupby("etapa")["ronda"].transform("max")
        sel = sel[sel["ronda"] == ultima]

    scores_v3: dict[str, float] = {}
    for _, fila in resumen.iterrows():
        s = fila.get("score")
        if pd.notna(s):
            scores_v3[clave(cfg_desde_fila(fila))] = float(s)

    cfgs: list[dict] = []
    vistos: set[str] = set()

    def agregar(cfg: dict) -> None:
        k = clave(cfg)
        if k not in vistos:
            vistos.add(k)
            cfgs.append(cfg)

    agregar(mejores["mejor_config"])
    agregar(mejores["config_baseline"])
    for _, fila in sel.iterrows():
        agregar(cfg_desde_fila(fila))
    return cfgs, {"scores_v3": scores_v3, "mejor": mejores}


def evaluar_corrida(nombre: str, vista: str, resolucion: int, args) -> Path:
    corrida = RAIZ / "results" / "gridsearch" / nombre
    salida = RAIZ / "results" / "gridsearch" / f"reevaluacion_{nombre.replace('corrida_v3', 'v3')}_finalistas"
    salida.mkdir(parents=True, exist_ok=True)
    manifiesto = json.loads((corrida / "manifiesto.json").read_text(encoding="utf-8"))
    ids_por_clase = manifiesto["ids_por_clase"]
    firma = pg.hash_obj({"ids_por_clase": ids_por_clase, "vista": vista})
    dir_muestra = corrida / "work" / "step_1_muestra"
    if not dir_muestra.is_dir():
        raise SystemExit(f"No existe la muestra de la v3 en {dir_muestra}")

    # Verificación 3.8: la muestra original debe venir de train y no de validación reservada.
    part = pd.read_csv(RAIZ / "data" / "processed" / "particion.csv", dtype={"patientId": str})
    elegibles = part[(part["particion"] == "train") & (~part["val_reservada"].astype(bool))]
    ids_validos = set(elegibles["patientId"])
    clases_validas = dict(zip(elegibles["patientId"], elegibles["class"]))
    for clase, ids in ids_por_clase.items():
        for pid in ids:
            if pid not in ids_validos or clases_validas[pid] != clase:
                raise SystemExit(f"La imagen {pid} de la muestra v3 no es train/{clase} válida.")

    cfgs, info = candidatos(corrida)
    ganador_v3 = info["mejor"]["mejor_config"]
    if args.limite_configs:
        # Primero el ganador v3, luego los demás; útil para pruebas rápidas.
        cfgs = [ganador_v3] + [c for c in cfgs if clave(c) != clave(ganador_v3)][:args.limite_configs - 1]

    criterio = info["mejor"]["criterio"]
    P = SimpleNamespace(
        NITIDEZ_REL_MIN=criterio["nitidez_rel_min"],
        NITIDEZ_REL_MAX=criterio["nitidez_rel_max"],
        MAX_SSIM_VS_FUENTE=criterio["max_ssim_vs_fuente"],
        MIN_TASA_VALIDO=criterio["min_tasa_valido"],
        MIN_TASA_CONVERGENCIA=criterio["min_tasa_convergencia"],
        MIN_COBERTURA_PARES=criterio["min_cobertura_pares"],
        METRICAS_SCORE=Pgrid.METRICAS_SCORE,
    )
    mods = pg.cargar_modulos(Pgrid)
    backend = args.backend
    if backend == "auto":
        backend = "gpu" if mods.bary_cfg.CUDA_AVAILABLE else "cpu"
    semillas = args.semillas or manifiesto["semillas"]
    n_esperados = manifiesto["num_grupos_eval"] * len(ids_por_clase)

    print("=" * 78)
    print(f"REEVALUACIÓN {nombre} | {vista} {resolucion}x{resolucion}")
    print(f"{len(cfgs)} configuraciones × {len(semillas)} semillas × {n_esperados} pares | backend {backend}")
    print("=" * 78)

    filas_pares: list[dict] = []
    resumenes: list[dict] = []
    t_inicio = dt.datetime.now()

    for cfg_id, cfg in enumerate(cfgs):
        acumulado = {p: cfg[p] for p in pg.PASOS_IMAGEN}
        h7_base = pg.hash_obj({"muestra": firma, "pasos": acumulado})
        h8a = pg.hash_obj({"8a": cfg["8a"], "ng": manifiesto["num_grupos_eval"],
                           "backend": backend, "muestra": firma})
        for sem in semillas:
            nodo7 = corrida / "work" / "step_7" / pg.hash_obj(
                {"muestra": firma, "semilla": sem, "pasos": acumulado})
            if not (nodo7 / "_OK").exists():
                raise SystemExit(
                    f"Falta el step_7 de la v3 para cfg {cfg_id}, semilla {sem}: {nodo7}. "
                    "No se reevalúa con una cadena distinta a la de la v3.")
            ctx = SimpleNamespace(
                P=P, mods=mods, work=corrida / "work", salida=salida, dir_muestra=dir_muestra,
                ids_muestra=sorted({i for v in ids_por_clase.values() for i in v}),
                ids_por_clase=ids_por_clase, firma_muestra=firma, semilla=sem,
                semillas=semillas, backend=backend, usar_brisque=bool(manifiesto.get("brisque", True)),
                num_grupos_eval=manifiesto["num_grupos_eval"])
            dir8a = salida / "work" / f"cfg{cfg_id:02d}" / f"sem{sem}" / h8a
            grupos = cal.armar_grupos(cfg["8a"], ctx)
            costos = cal.generar_baricentros(nodo7, grupos, cfg["8a"], ctx, dir8a)
            df = cal.evaluar_posproceso(nodo7, dir8a, costos, cfg["8b"], ctx)
            res = cal.resumir(df, n_esperados)
            res.update(cfg_id=cfg_id, semilla=sem, es_ganador_v3=clave(cfg) == clave(ganador_v3))
            resumenes.append(res)
            for _, fila in df.iterrows():
                registro = fila.to_dict()
                registro.update(cfg_id=cfg_id, semilla=sem,
                                es_ganador_v3=clave(cfg) == clave(ganador_v3))
                filas_pares.append(registro)
            print(f"  cfg {cfg_id:02d}/{len(cfgs) - 1} sem {sem}: "
                  f"pares={res['n_pares_eval']:.0f}/{n_esperados} "
                  f"SSIM={res['SSIM_vs_fuentes']:.4f} "
                  f"ΔSSIM_euclid={res['delta_SSIM_vs_euclid_ref']:+.4f} "
                  f"nit={res['nitidez_rel']:.3f}")

    pares = pd.DataFrame(filas_pares)
    pares.to_csv(salida / "pares_corregidos.csv", index=False, encoding="utf-8-sig")

    crudo = pd.DataFrame(resumenes)
    meta = {"semilla", "cfg_id", "es_ganador_v3"}
    numericas = [c for c in crudo.columns if c not in meta and pd.api.types.is_numeric_dtype(crudo[c])]
    agg = crudo.groupby("cfg_id")[numericas].mean()
    desv = crudo.groupby("cfg_id")[[c for c in cal.COLS_STD if c in numericas]].std(ddof=0)
    agg = agg.join(desv.add_suffix("_std_semillas"))
    agg.insert(0, "es_ganador_v3", crudo.groupby("cfg_id")["es_ganador_v3"].first())
    agg = agg.reset_index()
    agg["iter_id"] = agg["cfg_id"] + 1   # `cal.puntuar` lo usa para desempates
    agg = cal.puntuar(agg, P)
    agg["score_v3"] = [info["scores_v3"].get(clave(c), float("nan")) for c in cfgs]
    agg = agg.sort_values(["ranking", "cfg_id"])
    agg.to_csv(salida / "resumen_configs.csv", index=False, encoding="utf-8-sig")
    (salida / "configs.json").write_text(
        json.dumps({str(i): c for i, c in enumerate(cfgs)}, indent=2, ensure_ascii=False), encoding="utf-8")

    ganador_id = int(agg.iloc[0]["cfg_id"])
    ganador_corregido = cfgs[ganador_id]
    mismo = clave(ganador_corregido) == clave(ganador_v3)
    segundo = f"{agg.iloc[1]['score']:.4f}" if len(agg) > 1 else "n/a"
    lineas = [
        f"# Reevaluación de finalistas v3 — {nombre} ({vista}, {resolucion}×{resolucion})",
        "",
        f"Generado: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"Duración: {(dt.datetime.now() - t_inicio).total_seconds() / 60:.1f} min",
        f"Semillas: {semillas} | pares por configuración y semilla: {n_esperados}",
        f"Configuraciones: {len(cfgs)} (ganadora v3, baseline y sobrevivientes de la última ronda de cada etapa).",
        "",
        "## Resultado",
        "",
        f"- **Ganador v3 sigue siendo el ganador:** {'sí' if mismo else 'NO'}.",
        f"- Ganador corregido: configuración `{ganador_id}` (cfg_id del `configs.json`).",
        f"- Score corregido del ganador: {agg.iloc[0]['score']:.4f}; segundo: {segundo}.",
        f"- ΔSSIM (baricentro − euclidiano) medio del ganador corregido: "
        f"{agg.iloc[0]['delta_SSIM_vs_euclid_ref']:+.4f}.",
        "",
        "## Tabla de configuraciones",
        "",
        tabla_markdown(agg[["cfg_id", "es_ganador_v3", "cumple", "score", "ranking", "score_v3",
                            "SSIM_vs_fuentes", "delta_SSIM_vs_euclid_ref", "nitidez_rel",
                            "SSIM_max_vs_fuente", "tiempo_s"]]),
        "",
        "## Notas",
        "",
        "- Los pares se generaron con el índice de grupo único por clase ya corregido.",
        "- La caché de baricentros es nueva (`work/` de esta carpeta): no se reutilizó la caché v3 viciada.",
        "- La cobertura se calcula ahora sobre los 18 pares, no sobre 6.",
        "- Esta reevaluación cubre los sobrevivientes registrados en la v3; no rehace las 357 iteraciones.",
    ]
    (salida / "informe.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"Ganador corregido: cfg {ganador_id} | igual que v3: {mismo} | salida: {salida}")
    return salida


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corrida", choices=[c[0] for c in CORRIDAS], action="append",
                    help="Corrida(s) a reevaluar; por defecto las cuatro.")
    ap.add_argument("--semillas", type=int, nargs="+", help="Sobrescribe las semillas del manifiesto.")
    ap.add_argument("--limite-configs", type=int, default=0, help="Solo las primeras N configuraciones (pruebas).")
    ap.add_argument("--backend", choices=["auto", "cpu", "gpu"], default="auto")
    args = ap.parse_args()
    elegidas = [c for c in CORRIDAS if not args.corrida or c[0] in args.corrida]
    for nombre, vista, resolucion in elegidas:
        evaluar_corrida(nombre, vista, resolucion, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
