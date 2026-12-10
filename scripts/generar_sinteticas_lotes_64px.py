#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
generar_sinteticas_lotes_64px.py — Paso 8 por lotes a 64x64 desde manifiesto_pares_v4.csv.

Igual que generar_sinteticas_lotes.py pero:
- Apunta a las distribuciones de paso 7 a 64px en
  data/processed/Final_preprocessed_64px/step_7/<variante>/<vista>/datos
- No valida que la salida sea 224x224 (acepta cualquier resolución)
- Usa la configuración ganadora v4 por vista (reg, CLAHE, etc.)

Cada fila del manifiesto es un par (img_a, img_b) de la misma clase, vista e
intervalo etario. Calcula UN baricentro de Wasserstein por par.

Configuración ganadora por vista (grid search v4):
  * AP: reg=0.002, CLAHE 1.5/4, paso7 gamma eps=1e-4, debiased
  * PA: reg=0.003, CLAHE 0.5/4, paso7 invertida eps=1e-3, debiased

El manifiesto NO se modifica. El avance se guarda en estado_shards.csv.

Salida:
    data/processed/lotes_v4_64px/<VISTA>/<shard>/imagenes/<pair_id>.png
    data/processed/lotes_v4_64px/<VISTA>/<shard>/baricentros_npy/<pair_id>.npy
    data/processed/lotes_v4_64px/<VISTA>/<shard>/registro_shard.json
    data/processed/lotes_v4_64px/<VISTA>/<shard>/registro_shard.csv
    data/processed/lotes_v4_64px/estado_shards.csv

Uso
---
    python scripts/generar_sinteticas_lotes_64px.py --vista AP --n 1390
    python scripts/generar_sinteticas_lotes_64px.py --vista PA --n 371
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Raíz del proyecto: scripts/ -> E:\Tesis\
RAIZ = Path(__file__).resolve().parents[1]
SRC_PRE = RAIZ / "src" / "preprocessing"
BARY_PIPE = SRC_PRE / "baricentro_pipeline"

# Agregar rutas al path para importar módulos del pipeline (sin depender de config.py)
sys.path.insert(0, str(SRC_PRE))
sys.path.insert(0, str(BARY_PIPE))

from barycenter_pipeline import medir_y_generar_barycenter  # noqa: E402
from io_utils import (  # noqa: E402
    cargar_distribucion, leer_registro_masa, listar_distribuciones,
    preparar_lote, varianza_laplaciano_u8,
)
from postproceso import clahe_comun, guardar_imagen, masa_a_intensidad  # noqa: E402

PROC = RAIZ / "data" / "processed"
MANIFIESTO_DEFAULT = PROC / "manifiesto_pares_v4.csv"
SALIDA_DEFAULT = PROC / "lotes_v4_64px"

# Rutas de paso 7 a 64px (no sobrescriben el conjunto de 224px)
RUTA_PASO7_64_POR_VISTA = {
    "AP": RAIZ / "data" / "processed" / "Final_preprocessed_64px" / "step_7" / "gamma" / "AP" / "datos",
    "PA": RAIZ / "data" / "processed" / "Final_preprocessed_64px" / "step_7" / "invertida" / "PA" / "datos",
}

# Configuración ganadora v4 por vista (etapas 8a/8b) - tomada de
# results/gridsearch/v4_AP/mejores_parametros.json y v4_PA/mejores_parametros.json
CFG_V4_POR_VISTA = {
    "AP": dict(reg=0.002, metodo="sinkhorn", variante_bary="debiased",
               pesos="aleatorios", peso_min=0.2,
               escala_salida="suma_pre", clahe_clip=1.5, clahe_grid=4),
    "PA": dict(reg=0.003, metodo="sinkhorn", variante_bary="debiased",
               pesos="aleatorios", peso_min=0.2,
               escala_salida="suma_pre", clahe_clip=0.5, clahe_grid=4),
}

# Parámetros globales del solver (equivalentes a config.py)
CUDA_AVAILABLE = False
try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
except Exception:
    pass
NUM_ITER_MAX = 200000
STOP_THR = 1e-4

COLUMNAS_MANIFIESTO = [
    "pair_id", "img_a", "img_b", "peso_a", "peso_b", "clase", "vista",
    "nivel_n", "estado",
]

COLUMNAS_ESTADO = [
    "pair_id", "vista", "clase", "nivel_n", "shard",
    "archivo_imagen", "archivo_npy", "reg", "clahe_clip", "clahe_grid",
    "pesos", "suma_pre_grupo", "tiempo_s", "memoria_mb", "niter", "suma_bary", "frac_saturada",
    "estado", "error", "fecha",
]


def parsear(argv=None):
    ap = argparse.ArgumentParser(
        description="Genera imágenes sintéticas 64x64 por lotes desde manifiesto_pares_v4.csv.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifiesto", type=Path, default=MANIFIESTO_DEFAULT)
    ap.add_argument("--vista", choices=sorted(RUTA_PASO7_64_POR_VISTA), default="AP")
    ap.add_argument("--n", type=int, required=True, help="Pares a generar en este shard.")
    ap.add_argument("--salida", type=Path, default=SALIDA_DEFAULT)
    ap.add_argument("--shard", default=None,
                    help="Id numérico del shard (def. el siguiente libre de la vista).")
    ap.add_argument("--semilla-pares", type=int, default=42,
                    help="Semilla del muestreo estratificado de pares (def. 42).")
    ap.add_argument("--backends", choices=["cpu", "gpu"],
                    default="gpu" if CUDA_AVAILABLE else "cpu")
    ap.add_argument("--num-iter-max", type=int, default=NUM_ITER_MAX)
    ap.add_argument("--stop-thr", type=float, default=STOP_THR)
    ap.add_argument("--sin-npy", action="store_true", help="No guardar el baricentro crudo.")
    ap.add_argument("--sobrescribir", action="store_true",
                    help="Permite reutilizar un shard ya existente (se reescribe).")
    ap.add_argument("--dry-run", action="store_true", help="Solo lista la selección.")
    a = ap.parse_args(argv)
    if a.n <= 0:
        ap.error("--n debe ser > 0")
    return a


def leer_estado(ruta: Path) -> pd.DataFrame:
    if ruta.exists():
        return pd.read_csv(ruta, dtype={"pair_id": str})
    return pd.DataFrame(columns=COLUMNAS_ESTADO)


def guardar_estado(df: pd.DataFrame, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False)
    tmp.replace(ruta)


def seleccionar_pares(candidatos: pd.DataFrame, n: int, semilla: int) -> list[str]:
    """Muestreo estratificado por (nivel_n, clase), en orden round-robin."""
    rng = random.Random(semilla)
    grupos: list[list[str]] = []
    for _, sub in candidatos.groupby(["nivel_n", "clase"], sort=True):
        ids = sub["pair_id"].tolist()
        rng.shuffle(ids)
        grupos.append(ids)

    elegidos: list[str] = []
    while len(elegidos) < n and any(grupos):
        for g in grupos:
            if not g:
                continue
            elegidos.append(g.pop(0))
            if len(elegidos) == n:
                break
    return elegidos


def siguiente_shard(base_vista: Path, pedido: str | None) -> str:
    if pedido is not None:
        if not str(pedido).isdigit():
            raise SystemExit(f"--shard debe ser numérico, llegó {pedido!r}")
        return f"shard_{int(pedido):04d}"
    numeros = []
    for p in base_vista.glob("shard_*"):
        sufijo = p.name.split("_", 1)[-1]
        if p.is_dir() and sufijo.isdigit():
            numeros.append(int(sufijo))
    return f"shard_{(max(numeros) + 1) if numeros else 1:04d}"


def preparar_contexto(vista: str):
    ruta_datos = RUTA_PASO7_64_POR_VISTA[vista]
    rutas = listar_distribuciones(ruta_datos)
    params, suma_pre = leer_registro_masa(ruta_datos)
    if params is None:
        raise SystemExit(f"No hay registro_masa.json junto a {ruta_datos}.")
    # Configuración ganadora v4 por vista (etapas 8a/8b)
    cfg_v4 = CFG_V4_POR_VISTA[vista]
    if not suma_pre:
        raise SystemExit(f"No hay registro_masa.csv con suma_pre en {ruta_datos.parent / 'registro'}.")
    return rutas, params, suma_pre, cfg_v4


def main(argv=None):
    args = parsear(argv)

    manifiesto = pd.read_csv(args.manifiesto, dtype={"pair_id": str, "img_a": str, "img_b": str})
    faltan = [c for c in COLUMNAS_MANIFIESTO if c not in manifiesto.columns]
    if faltan:
        raise SystemExit(f"Al manifiesto le faltan columnas: {faltan}")

    ruta_estado = args.salida / "estado_shards.csv"
    estado = leer_estado(ruta_estado)
    hechos = set(estado.loc[estado["estado"] == "ok", "pair_id"]) if len(estado) else set()

    rutas, params, suma_pre, cfg_v4 = preparar_contexto(args.vista)

    candidatos = manifiesto[(manifiesto["vista"] == args.vista) & (manifiesto["estado"] == "pendiente")]
    candidatos = candidatos[~candidatos["pair_id"].isin(hechos)]
    candidatos = candidatos.drop_duplicates("pair_id")
    if candidatos.empty:
        raise SystemExit(f"No quedan pares pendientes de {args.vista} (hechos: {len(hechos)}).")

    sin_dist = candidatos[~candidatos["img_a"].isin(rutas) | ~candidatos["img_b"].isin(rutas)]
    if len(sin_dist):
        print(f"Aviso: {len(sin_dist)} pares sin alguna distribución del paso 7; se excluyen.")
        candidatos = candidatos.drop(sin_dist.index)

    elegidos = seleccionar_pares(candidatos, args.n, args.semilla_pares)
    if len(elegidos) < args.n:
        print(f"Aviso: solo hay {len(elegidos)} pares disponibles (pediste {args.n}).")
    shard = siguiente_shard(args.salida / args.vista, args.shard)
    dir_shard = args.salida / args.vista / shard
    dir_png = dir_shard / "imagenes"
    dir_npy = dir_shard / "baricentros_npy"

    sel = manifiesto.set_index("pair_id").loc[elegidos]
    print(f"Vista {args.vista} | cfg v4 {cfg_v4} | shard {shard} | {len(elegidos)} pares (64px)")
    print(sel[["clase", "nivel_n", "img_a", "img_b", "peso_a", "peso_b"]].to_string())

    if args.dry_run:
        print("\nDry-run: no se generó nada.")
        return 0

    if dir_shard.exists() and any(dir_shard.rglob("*")) and not args.sobrescribir:
        raise SystemExit(f"{dir_shard} ya existe y no está vacía. Usa --sobrescribir o --shard otro.")
    dir_png.mkdir(parents=True, exist_ok=True)
    if not args.sin_npy:
        dir_npy.mkdir(parents=True, exist_ok=True)

    try:
        from tqdm import tqdm
        it = tqdm(elegidos, desc=f"Sintéticas {args.vista} {shard}")
    except ImportError:
        it = elegidos

    filas = []
    for pair_id in it:
        fila_man = sel.loc[pair_id]
        ruta_png = dir_png / f"{pair_id}.png"
        ruta_npy = None if args.sin_npy else dir_npy / f"{pair_id}.npy"
        base = dict(pair_id=pair_id, vista=args.vista, clase=fila_man["clase"],
                    nivel_n=int(fila_man["nivel_n"]), shard=shard,
                    archivo_imagen=str(ruta_png), archivo_npy=str(ruta_npy or ""),
                    reg=cfg_v4["reg"], clahe_clip=cfg_v4["clahe_clip"], clahe_grid=cfg_v4["clahe_grid"],
                    fecha=dt.datetime.now().isoformat(timespec="seconds"))
        try:
            a, b = fila_man["img_a"], fila_man["img_b"]
            pesos = np.array([float(fila_man["peso_a"]), float(fila_man["peso_b"])], dtype=np.float64)
            pesos = pesos / pesos.sum()
            lote = preparar_lote([rutas[a], rutas[b]])

            bary, tiempo, memoria, niter = medir_y_generar_barycenter(
                lote, cfg_v4["reg"], args.backends, metodo=cfg_v4["metodo"], pesos=pesos,
                variante=cfg_v4["variante_bary"],
                num_iter_max=args.num_iter_max, stop_thr=args.stop_thr)
            if not np.isfinite(bary).all() or bary.sum() <= 0:
                raise ValueError("baricentro inválido (NaN o suma nula)")
            p = bary / bary.sum()

            suma_pre_g = float(np.dot(pesos, [suma_pre[a], suma_pre[b]]))
            x, frac_sat = masa_a_intensidad(p, suma_pre_g, params, cfg_v4["escala_salida"])
            u8 = clahe_comun(x, cfg_v4["clahe_clip"], cfg_v4["clahe_grid"])

            # Validación: acepta cualquier resolución (64x64 en este caso)
            if u8.ndim != 2 or u8.shape[0] != u8.shape[1]:
                raise ValueError(f"salida {u8.shape}, se esperaba cuadrada")
            guardar_imagen(u8, dir_png / pair_id, "png", pair_id)
            if ruta_npy is not None:
                np.save(ruta_npy, p.astype(np.float32))

            fila = {**base,
                    "pesos": f"{pesos[0]:.6f};{pesos[1]:.6f}",
                    "suma_pre_grupo": round(suma_pre_g, 6),
                    "tiempo_s": round(tiempo, 4),
                    "memoria_mb": round(memoria, 2),
                    "niter": niter,
                    "suma_bary": round(float(p.sum()), 9),
                    "frac_saturada": round(frac_sat, 6),
                    "estado": "ok", "error": ""}
            print(f"  {pair_id} | {fila_man['clase'][:12]:12s} | {tiempo:.2f}s "
                  f"{memoria:.0f}MB {niter} it | nitidez {varianza_laplaciano_u8(u8):.1f} | {u8.shape}")
        except Exception as e:
            fila = {**base, "pesos": "", "suma_pre_grupo": np.nan, "tiempo_s": np.nan,
                    "memoria_mb": np.nan, "niter": np.nan,
                    "suma_bary": np.nan, "frac_saturada": np.nan,
                    "estado": "error", "error": repr(e)}
            print(f"  {pair_id} | ERROR: {e!r}")

        filas.append(fila)
        estado = pd.concat([estado, pd.DataFrame([fila])], ignore_index=True)
        estado = estado.reindex(columns=COLUMNAS_ESTADO)
        guardar_estado(estado, ruta_estado)

    df_shard = pd.DataFrame(filas).reindex(columns=COLUMNAS_ESTADO)
    df_shard.to_csv(dir_shard / "registro_shard.csv", index=False)

    ok = df_shard[df_shard["estado"] == "ok"]
    resumen = dict(
        vista=args.vista, shard=shard, n_solicitados=args.n, n_generados=len(ok),
        n_errores=int((df_shard["estado"] != "ok").sum()),
        por_clase={k: int(v) for k, v in ok["clase"].value_counts().items()},
        niter_medio=float(ok["niter"].mean()) if len(ok) else None,
        frac_saturada_media=float(ok["frac_saturada"].mean()) if len(ok) else None,
        memoria_mb_media=float(ok["memoria_mb"].mean()) if len(ok) else None,
        memoria_mb_max=float(ok["memoria_mb"].max()) if len(ok) else None,
        tamano_png_bytes=int(sum(p.stat().st_size for p in dir_png.glob("*.png"))),
    )
    meta = dict(
        fecha=dt.datetime.now().isoformat(timespec="seconds"),
        resolucion=64,
        parametros=dict(
            vista=args.vista, cfg=cfg_v4, paso7=params, reg=cfg_v4["reg"],
            metodo=cfg_v4["metodo"], variante_bary=cfg_v4["variante_bary"],
            escala_salida=cfg_v4["escala_salida"], clahe=[cfg_v4["clahe_clip"], cfg_v4["clahe_grid"]],
            num_iter_max=args.num_iter_max, stop_thr=args.stop_thr,
            semilla_pares=args.semilla_pares, backends=args.backends,
            manifiesto=str(args.manifiesto), salida=str(args.salida)),
        pares=[dict(pair_id=pid, img_a=sel.loc[pid, "img_a"], img_b=sel.loc[pid, "img_b"])
               for pid in elegidos],
        resumen=resumen,
        versiones=dict(python=platform.python_version(), numpy=np.__version__,
                       pandas=pd.__version__, opencv=__import__("cv2").__version__,
                       pot=__import__("ot").__version__),
    )
    (dir_shard / "registro_shard.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("\nResumen:", json.dumps(resumen, indent=2, ensure_ascii=False))
    print(f"Estado global: {ruta_estado}")
    return 0 if resumen["n_errores"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
