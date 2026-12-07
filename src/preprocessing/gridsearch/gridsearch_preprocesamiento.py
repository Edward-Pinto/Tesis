# -*- coding: utf-8 -*-
"""gridsearch_preprocesamiento.py — Grid search de los pasos 2-8 del preprocesamiento.

Lee TODOS los parámetros de `parametros_grid.py` (o de otro archivo con --parametros).

Uso (Anaconda Prompt, entorno `tesis`, desde la raíz del proyecto):

    # 1) ver el plan y cuántas iteraciones habrá (no ejecuta nada, no necesita datos)
    python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --dry-run

    # 2) prueba rápida: pocas imágenes, pocos pares
    python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --n-imagenes 12 --num-grupos 3 ^
        --salida results/gridsearch/prueba

    # 3) corrida completa
    python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py

    # 64x64 (las métricas no son comparables con las de 224: es otra búsqueda)
    python src/preprocessing/gridsearch/gridsearch_preprocesamiento.py --tamano 64 --salida results/gridsearch/res64

Plan por sesiones (ver results/gridsearch/bitacora_sesiones.md): use los módulos
`parametros_grid_v3_cribado`, `..._finalistas` y `..._confirmacion`. El runner
acepta `--semillas`, `--regs`, `--variante-bary`, `--stop-thr`, `--n-por-clase`
y `RONDAS_POR_ETAPA` en el módulo de parámetros (2 rondas solo en etapas que
interactúan). `8a` puede usar `variante_bary=estandar` o `debiased`.

Es REANUDABLE: si se interrumpe, vuelve a ejecutar el mismo comando; todo lo ya calculado
(carpetas de cada paso, baricentros y evaluaciones) se reutiliza por hash de parámetros.

Salida (CARPETA_SALIDA):
    csv_iteraciones/
        00_baseline/                     iteración con los valores por defecto
        ronda_1/paso_2/iter_001_<hash>.csv   UN CSV POR ITERACIÓN (una fila por baricentro/par)
        ronda_1/paso_3/ ...
    resumenes/
        resumen_ronda1_paso_2.csv        una fila por iteración de la etapa, con puntaje y ranking
        resumen_global.csv               todas las iteraciones de todas las etapas
        comparacion_baseline_vs_mejor.csv
    mejores_parametros.json              configuración ganadora, etapa por etapa
    comandos_mejor_config.txt            comandos de tus scripts para reproducirla sobre todo el dataset
    manifiesto.json, gridsearch.log
    work/                                carpetas intermedias de cada paso (se pueden borrar al terminar)

Sobre "GridSearchCV": no hay un estimador que se ajuste, así que no se usa GridSearchCV en sí sino su
mecanismo de grilla (ParameterGrid). El papel de la validación cruzada lo cumplen los pares de imágenes
fijos y reutilizados en todas las iteraciones (se reporta media y desviación entre pares).
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import importlib.util
import json
import platform
import random
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

AQUI = Path(__file__).resolve().parent
if str(AQUI) not in sys.path:
    sys.path.insert(0, str(AQUI))

import calidad_grid as cal                                    # noqa: E402
import pasos_grid as pg                                       # noqa: E402


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
class Log:
    def __init__(self, ruta: Path | None):
        self.f = None
        if ruta is not None:
            ruta.parent.mkdir(parents=True, exist_ok=True)
            self.f = ruta.open("a", encoding="utf-8")

    def __call__(self, txt: str = "") -> None:
        print(txt, flush=True)
        if self.f:
            self.f.write(txt + "\n")
            self.f.flush()


def cargar_parametros(ref: str):
    p = Path(ref)
    if p.suffix == ".py" and p.exists():
        spec = importlib.util.spec_from_file_location(p.stem, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(ref)


def aplanar(cfg: dict) -> dict:
    out = {}
    for etapa, params in cfg.items():
        for k, v in params.items():
            out[f"p{etapa}_{k}"] = ";".join(map(str, v)) if isinstance(v, (list, tuple)) else v
    return out


def diff_defecto(cand: dict, defecto: dict) -> str:
    d = {k: v for k, v in cand.items() if v != defecto.get(k)}
    return ", ".join(f"{k}={v}" for k, v in d.items()) or "(valores por defecto)"


def ordenar_columnas(df: pd.DataFrame, primero: list[str], etapa: str | None = None) -> pd.DataFrame:
    """meta + métricas primero; parámetros al final (los de la etapa actual antes que los demás)."""
    pcols = [c for c in df.columns if c.startswith("p") and c[1:2].isdigit() and "_" in c]
    otras = [c for c in df.columns if c not in pcols and c not in primero]
    propios = [c for c in pcols if etapa and c.startswith(f"p{etapa}_")]
    resto = sorted((c for c in pcols if c not in propios), key=lambda c: (c.split("_")[0], c))
    cols = [c for c in primero if c in df.columns] + propios + otras + resto
    return df[cols]


# ----------------------------------------------------------------------------
# Muestra de imágenes
# ----------------------------------------------------------------------------
def _indexar_dicom(raices: list[Path]) -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for raiz in raices:
        if not raiz.exists():
            continue
        for f in raiz.rglob("*.dcm"):
            idx.setdefault(f.stem, f)
    return idx


def _repartir_cuotas(n_total: int, tamanos: dict[str, int], minimo: int = 2) -> dict[str, int]:
    """Reparte `n_total` imágenes entre rangos de edad, garantizando `minimo` por rango.

    El resto se distribuye de a una imagen por rango, priorizando los que conservan más
    capacidad libre. Si `n_total` no alcanza para el mínimo, se recorta el reparto.
    """
    cuotas = {b: min(minimo, t) for b, t in tamanos.items()}
    if sum(cuotas.values()) > n_total:                 # muestra muy chica: recorte round-robin
        for b in sorted(cuotas, key=lambda x: -cuotas[x]):
            if sum(cuotas.values()) <= n_total:
                break
            cuotas[b] = max(0, cuotas[b] - 1)
        return cuotas
    resto = n_total - sum(cuotas.values())
    libres = {b: tamanos[b] - cuotas[b] for b in tamanos}
    while resto > 0 and any(v > 0 for v in libres.values()):
        total_libre = float(sum(libres.values()))
        for b in sorted(libres, key=lambda x: (-(libres[x] / total_libre), x)):
            if resto <= 0:
                break
            if libres[b] <= 0:
                continue
            cuotas[b] += 1
            libres[b] -= 1
            resto -= 1
    return cuotas


def preparar_muestra(P, work: Path, log: Log):
    part = Path(P.PARTICION_CSV) if getattr(P, "PARTICION_CSV", None) else None
    if part is None or not part.exists():
        raise SystemExit(
            f"No se encontró PARTICION_CSV ({part}). "
            "El grid search debe usar solo train sin val_reservada; crea data/processed/particion.csv primero."
        )

    df = pd.read_csv(part, dtype={"patientId": str})
    cols = set(df.columns)
    if {"particion", "val_reservada"}.issubset(cols):
        mask = (df["particion"] == "train") & (~df["val_reservada"].astype(bool))
    elif "split" in cols:  # compatibilidad con formato antiguo
        mask = df["split"] == "train"
        log("[AVISO] particion.csv usa formato antiguo (split); actualiza a particion/val_reservada.")
    else:
        raise SystemExit(f"particion.csv no tiene columnas esperadas: {sorted(cols)}")
    df_train = df.loc[mask].copy()
    if df_train.empty:
        raise SystemExit("Ninguna imagen elegible en particion.csv (train y val_reservada==False).")

    alias_clases = {
        "neumonia": "Lung Opacity",
        "pneumonia": "Lung Opacity",
        "normal": "Normal",
        "no_lung_opacity_not_normal": "No Lung Opacity / Not Normal",
    }
    clases_cfg_raw = list(getattr(P, "CLASES", [getattr(P, "CLASE", "neumonia")]))
    clases_cfg = [alias_clases.get(str(c).strip().lower(), c) for c in clases_cfg_raw]
    n_por_clase = getattr(P, "N_POR_CLASE", None)
    if n_por_clase is None:
        n_por_clase = max(1, int(getattr(P, "N_IMAGENES", 30)) // max(1, len(clases_cfg)))

    # Raíces de búsqueda: prioriza split por vista (soporta 3 clases) y permite override.
    raices_cfg = getattr(P, "RAICES_MUESTRA", None)
    if raices_cfg:
        raices = [Path(str(r).format(VISTA=P.VISTA)) for r in raices_cfg]
    else:
        split_vista = Path(P.RAIZ_PROYECTO) / "data" / "processed" / "split" / P.VISTA
        raices = [split_vista, Path(P.CARPETA_STEP1).parent]
    vista_dir = Path(P.CARPETA_STEP1) / P.VISTA
    if vista_dir.exists():
        raices.append(vista_dir)
    idx_dicom = _indexar_dicom(raices)
    if not idx_dicom:
        raise SystemExit(f"No hay DICOM en las raíces de muestra: {[str(r) for r in raices]}")

    rng = random.Random(P.SEMILLA)
    ids_por_clase: dict[str, list[str]] = {}
    ids_por_edad: dict[str, list[str]] = {}
    faltantes = []
    if getattr(P, "MUESTRA_POR_EDAD", False):
        if len(clases_cfg) != 1:
            raise SystemExit("MUESTRA_POR_EDAD requiere exactamente una clase (p. ej. ['Lung Opacity']).")
        clase = clases_cfg[0]
        edades_csv = Path(getattr(P, "EDADES_CSV",
                                   Path(P.RAIZ_PROYECTO) / "data" / "processed" / "edades_pacientes.csv"))
        if not edades_csv.exists():
            raise SystemExit(f"MUESTRA_POR_EDAD activo pero no existe EDADES_CSV: {edades_csv}")
        ed = pd.read_csv(edades_csv, dtype={"patientId": str})
        ed = ed[ed["vista"].astype(str) == str(P.VISTA)]
        base = (df_train.loc[df_train["class"] == clase, ["patientId"]]
                .merge(ed[["patientId", "intervalo_edad"]], on="patientId", how="inner"))
        base = base[base["patientId"].isin(idx_dicom) & base["intervalo_edad"].notna()]
        base = base.drop_duplicates("patientId")
        if base.empty:
            raise SystemExit(f"No hay imágenes de {clase} con vista {P.VISTA} y edad en {edades_csv}.")
        bins = {str(b): sorted(g["patientId"].astype(str).tolist())
                for b, g in base.groupby("intervalo_edad")}
        bins = {b: v for b, v in bins.items() if len(v) >= 2}
        if not bins:
            raise SystemExit(f"Ningún rango de edad tiene >=2 imágenes de {clase} en {P.VISTA}.")
        n_total = int(min(int(n_por_clase), sum(len(v) for v in bins.values())))
        cuotas = _repartir_cuotas(n_total, {b: len(v) for b, v in bins.items()}, minimo=2)
        for b, k in cuotas.items():
            pool = bins[b]
            k = min(int(k), len(pool))
            if k <= 0:
                continue
            ids_por_edad[b] = sorted(rng.sample(pool, k))
            log(f"Muestra {clase} [{b}]: {k}/{len(pool)} disponibles (train, val_reservada==False)")
        ids_por_clase[clase] = sorted({i for v in ids_por_edad.values() for i in v})
    else:
        for clase in clases_cfg:
            candidatos = df_train[df_train["class"] == clase]["patientId"].astype(str)
            disponibles = [pid for pid in candidatos if pid in idx_dicom]
            if not disponibles:
                faltantes.append(clase)
                continue
            k = min(int(n_por_clase), len(disponibles))
            elegidas = sorted(rng.sample(disponibles, k))
            ids_por_clase[clase] = elegidas
            log(f"Muestra {clase}: {k}/{len(disponibles)} disponibles (train, val_reservada==False)")

    if not ids_por_clase:
        raise SystemExit(
            "No se pudo armar muestra para ninguna clase. "
            f"Clases solicitadas: {clases_cfg}. Faltantes/sin DICOM: {faltantes}. "
            "Revisa CLASES y RAICES_MUESTRA."
        )
    if faltantes:
        log(f"[AVISO] Clases sin muestra: {faltantes}")

    dest = work / "step_1_muestra"
    dest.mkdir(parents=True, exist_ok=True)
    todos_ids = []
    for clase, ids in ids_por_clase.items():
        for pid in ids:
            src = idx_dicom[pid]
            dst = dest / f"{pid}.dcm"
            if not dst.exists():
                shutil.copy2(src, dst)
            todos_ids.append(pid)
    todos_ids = sorted(set(todos_ids))
    firma = pg.hash_obj({"ids_por_clase": ids_por_clase, "ids_por_edad": ids_por_edad, "vista": P.VISTA})
    log(f"Muestra total: {len(todos_ids)} imágenes en {len(ids_por_clase)} clases"
        + (f" / {len(ids_por_edad)} rangos de edad" if ids_por_edad else ""))
    return dest, ids_por_clase, firma, ids_por_edad


# ----------------------------------------------------------------------------
# Evaluación de UNA configuración completa (= una iteración)
# ----------------------------------------------------------------------------
def evaluar_config(cfg: dict, ctx) -> pd.DataFrame:
    """Devuelve el DataFrame por pares de la configuración (usa caché por hash)."""
    h = pg.hash_obj({"muestra": ctx.firma_muestra, "semilla": ctx.semilla, "ng": ctx.num_grupos_eval,
                     "brisque": ctx.usar_brisque, "backend": ctx.backend, "cfg": cfg})
    cache = ctx.salida / "_cache_eval" / f"{h}.csv"
    if cache.exists():
        df = pd.read_csv(cache)
        df.attrs["hash"], df.attrs["cacheada"] = h, True
        return df
    t0 = time.time()
    try:
        nodos = pg.asegurar_cadena(cfg, ctx)
        grupos = cal.armar_grupos(cfg["8a"], ctx)
        h8a = pg.hash_obj({"nodo7": nodos["7"].name, "8a": cfg["8a"], "ng": ctx.num_grupos_eval,
                           "backend": ctx.backend, "muestra": ctx.firma_muestra})
        dir8a = ctx.work / "step_8a" / h8a
        costos = cal.generar_baricentros(nodos["7"], grupos, cfg["8a"], ctx, dir8a)
        df = cal.evaluar_posproceso(nodos["7"], dir8a, costos, cfg["8b"], ctx)
    except Exception as e:                                    # noqa: BLE001
        df = pd.DataFrame([{"estado": f"ERROR: {type(e).__name__}: {e}"[:400], "valido": False,
                            "convergio": False}])
    df["segundos_iteracion"] = round(time.time() - t0, 2)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    df.attrs["hash"], df.attrs["cacheada"] = h, False
    return df


def escribir_csv_iteracion(df: pd.DataFrame, cfg: dict, meta: dict, carpeta: Path) -> Path:
    out = df.copy()
    for k, v in aplanar(cfg).items():
        out[k] = v
    for k, v in reversed(list(meta.items())):
        out.insert(0, k, v)
    out = ordenar_columnas(out, list(meta) + ["grupo_idx", "estado", "imagenes_usadas", "pesos"], meta.get("etapa"))
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"iter_{meta['iter_id']:03d}_{meta['hash_config'][:8]}.csv"
    out.to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


# ----------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------
def candidatos_por_etapa(P, etapas):
    return {e: pg.expandir_grilla(e, P.GRILLAS[e], P.DEPENDENCIAS.get(e)) for e in etapas}


def rondas_etapa(P, etapa: str) -> int:
    """Rondas por etapa: 2 solo donde hay interacción (sigma, reg), 1 en el resto."""
    return int(getattr(P, "RONDAS_POR_ETAPA", {}).get(etapa, getattr(P, "RONDAS", 1)))


def mostrar_plan(P, etapas, cands, log: Log) -> int:
    log("=" * 78)
    log("PLAN DEL GRID SEARCH")
    log("=" * 78)
    rondas = ", ".join(f"{e}:{rondas_etapa(P, e)}" for e in etapas)
    log(f"Vista {P.VISTA} | muestra {P.N_IMAGENES} imágenes | {P.NUM_GRUPOS_EVAL} baricentros por iteración | "
        f"TOP_K={P.TOP_K} | RONDAS por etapa = {rondas}")
    for e in etapas:
        variables = {k: v for k, v in P.GRILLAS[e].items() if len(v) > 1}
        log(f"  etapa {e:>2s}: {len(cands[e]):3d} combinaciones | "
            + (", ".join(f"{k}={v}" for k, v in variables.items()) or "todo fijo"))
    total, sobrev = 1, 1                                       # 1 = baseline
    for e in etapas:
        for _ in range(rondas_etapa(P, e)):
            n = len(cands[e])
            if n > 1:
                total += sobrev * n
                sobrev = sobrev * n if P.TOP_K is None else min(sobrev * n, P.TOP_K)
    log(f"Iteraciones (cota superior; las repetidas se reutilizan de caché): {total}")
    return total


def avisos_grilla(P, cands, log: Log) -> None:
    """Advertencias sobre combinaciones que producirían resultados idénticos."""
    tams = {c["tamano"] for c in cands["4"]} if "4" in cands else {224}
    for t in sorted(tams):
        efectivos: dict = {}
        for c in cands.get("8b", []):
            lado = max(t // int(c["clahe_grid"]), 1)
            lim = max(int(c["clahe_clip"] * lado * lado / 256), 1)      # fórmula de OpenCV (256 bins)
            efectivos.setdefault((c["clahe_grid"], lim), []).append(c["clahe_clip"])
        for (grid, lim), clips in efectivos.items():
            if len(set(clips)) > 1:
                log(f"[AVISO] A {t}x{t} con clahe_grid={grid}, los clahe_clip {sorted(set(clips))} equivalen al mismo "
                    f"límite efectivo ({lim}): darán imágenes idénticas. Usa más clip o menos grid.")


# ----------------------------------------------------------------------------
# Comandos para reproducir la mejor configuración sobre el dataset completo
# ----------------------------------------------------------------------------
def comandos_reproduccion(cfg: dict, P) -> str:
    base = "data/processed/Final_preprocessed"
    v = P.VISTA
    s7 = cfg["7"]["variante"]
    rutas = {
        "2": (f"{base}/step_1/Neumonia/{v}", f"{base}/step_2/{v}", "crop_square.py"),
        "3": (f"{base}/step_2/{v}", f"{base}/step_3/inpainting/{v}", "inpainting_marcadores.py"),
        "4": (f"{base}/step_3/inpainting/{v}", f"{base}/step_4/{v}", "reescalado_224.py"),
        "5": (f"{base}/step_4/{v}/dcm", f"{base}/step_5/{v}", "normalizacion_percentiles.py"),
        "6": (f"{base}/step_5/{v}/datos", f"{base}/step_6/{v}", "suavizado_gaussiano.py"),
        "7": (f"{base}/step_6/{v}/datos", f"{base}/step_7/{s7}/{v}", "masa_normalizacion.py"),
    }
    L = ["# Comandos (desde la raíz del proyecto) para reproducir la mejor configuración sobre TODO el dataset.",
         "# Misma estructura de carpetas que run_all.py. Verifica rutas antes de ejecutar.", ""]
    for paso in pg.PASOS_IMAGEN:
        ent, sal, script = rutas[paso]
        argv = pg.argv_paso(paso, cfg[paso], ent, sal, P.SEMILLA, n_muestras=30)
        L.append(f"python src/preprocessing/{script} " + " ".join(argv))
    a, b = cfg["8a"], cfg["8b"]
    cmd8 = [f"python src/preprocessing/baricentro_pipeline/main.py",
            f"--data-dir {base}/step_7/{s7}/{v}/datos", f"--output-dir {base}/step_8/<nombre_corrida>/{s7}/{v}",
            f"--clase {getattr(P, 'CLASE', 'neumonia')}", f"--regs {a['reg']}", f"--metodos {a['metodo']}",
            f"--variantes-bary {a.get('variante_bary', 'debiased')}",
            f"--tamanos-grupo {a['tamano_grupo']}", f"--pesos {a['pesos']}", f"--peso-min {a['peso_min']}",
            f"--escala-salida {b['escala_salida']}", f"--semilla {P.SEMILLA}"]
    if a["reg_equivalente"]:
        cmd8.append("--reg-equivalente")
    L += ["", " ".join(cmd8), "",
          "# Estos valores NO se pasan por línea de comandos: edítalos en baricentro_pipeline/config.py",
          f"#   CLAHE_CLIP = {b['clahe_clip']}",
          f"#   CLAHE_GRID = {b['clahe_grid']}",
          f"#   PERCENTIL_ESCALA = {b['percentil_escala']}",
          f"#   STOP_THR = {a['stop_thr']}",
          f"#   NUM_ITER_MAX = {a['num_iter_max']}",
          f"#   STAB_THR = {a['stab_thr']}", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parsear():
    ap = argparse.ArgumentParser(description="Grid search por etapas del preprocesamiento (pasos 2-8).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parametros", default="parametros_grid",
                    help="Módulo o ruta .py con los parámetros (def. parametros_grid).")
    ap.add_argument("--dry-run", action="store_true", help="Muestra el plan y termina.")
    ap.add_argument("--salida", type=Path, help="Carpeta de salida (sobrescribe CARPETA_SALIDA).")
    ap.add_argument("--vista", choices=["AP", "PA"])
    ap.add_argument("--tamano", type=int, help="Resolución del paso 4 (sobrescribe la grilla de la etapa 4).")
    ap.add_argument("--n-imagenes", type=int, help="Total de imágenes (reparte entre CLASES).")
    ap.add_argument("--n-por-clase", type=int, help="Imágenes por clase; prevalece sobre --n-imagenes.")
    ap.add_argument("--semillas", type=int, nargs="+",
                    help="Semillas de evaluación (sobrescribe SEMILLAS). SEMILLA sigue fijando la muestra.")
    ap.add_argument("--regs", type=float, nargs="+",
                    help="Valores de reg para 8a (sobrescribe la grilla; útil con los finalistas).")
    ap.add_argument("--variante-bary", choices=["debiased", "estandar"],
                    help="Fija la variante de 8a (sobrescribe la grilla).")
    ap.add_argument("--stop-thr", type=float,
                    help="Umbral de parada de Sinkhorn en 8a (laxo en cribado, normal en confirmación).")
    ap.add_argument("--num-grupos", type=int, help="Baricentros por iteración (NUM_GRUPOS_EVAL).")
    ap.add_argument("--top-k", type=int, help="Configuraciones que sobreviven entre etapas; 0 = todas (grid completo).")
    ap.add_argument("--rondas", type=int)
    ap.add_argument("--etapas", nargs="+", help="Solo estas etapas (p. ej. 7 8a 8b); las demás quedan fijas.")
    ap.add_argument("--partir-de", type=Path, help="mejores_parametros.json de una corrida previa como punto de partida.")
    ap.add_argument("--backend", choices=["auto", "cpu", "gpu"])
    ap.add_argument("--sin-brisque", action="store_true")
    ap.add_argument("--limpiar-work", action="store_true", help="Borra work/ al terminar.")
    return ap.parse_args()


def main() -> int:
    a = parsear()
    P = cargar_parametros(a.parametros)
    # --- sobrescrituras de la línea de comandos ---
    if a.salida: P.CARPETA_SALIDA = a.salida
    if a.vista: P.VISTA = a.vista
    n_clases = max(1, len(getattr(P, "CLASES", [getattr(P, "CLASE", "neumonia")])))
    if a.n_por_clase:
        P.N_POR_CLASE = a.n_por_clase
        P.N_IMAGENES = a.n_por_clase * n_clases
    elif a.n_imagenes:
        P.N_IMAGENES = a.n_imagenes
        if hasattr(P, "N_POR_CLASE"):
            P.N_POR_CLASE = max(1, a.n_imagenes // n_clases)
    if a.semillas:
        P.SEMILLAS = list(a.semillas)       # la muestra depende solo de SEMILLA, no de SEMILLAS
        P.SEMILLA = a.semillas[0]
    if a.regs: P.GRILLAS["8a"]["reg"] = list(a.regs)
    if a.variante_bary: P.GRILLAS["8a"]["variante_bary"] = [a.variante_bary]
    if a.stop_thr: P.GRILLAS["8a"]["stop_thr"] = [a.stop_thr]
    if a.num_grupos: P.NUM_GRUPOS_EVAL = a.num_grupos
    if a.top_k is not None: P.TOP_K = None if a.top_k == 0 else a.top_k
    if a.rondas: P.RONDAS = a.rondas
    if a.backend: P.BACKEND = a.backend
    if a.sin_brisque: P.USAR_BRISQUE = False
    if a.tamano: P.GRILLAS["4"]["tamano"] = [a.tamano]

    etapas = [e for e in P.ORDEN_ETAPAS if (not a.etapas or e in a.etapas)]
    desconocidas = set(a.etapas or []) - set(P.ORDEN_ETAPAS)
    if desconocidas:
        raise SystemExit(f"Etapas desconocidas: {sorted(desconocidas)}. Válidas: {P.ORDEN_ETAPAS}")

    salida = Path(P.CARPETA_SALIDA).resolve()
    log = Log(None if a.dry_run else salida / "gridsearch.log")
    cands = candidatos_por_etapa(P, P.ORDEN_ETAPAS)
    total = mostrar_plan(P, etapas, {e: cands[e] for e in etapas}, log)
    avisos_grilla(P, cands, log)
    if a.dry_run:
        return 0

    # --- contexto ---
    mods = pg.cargar_modulos(P)
    backend = P.BACKEND
    if backend == "auto":
        backend = "gpu" if mods.bary_cfg.CUDA_AVAILABLE else "cpu"
    elif backend == "gpu" and not mods.bary_cfg.CUDA_AVAILABLE:
        raise SystemExit("BACKEND='gpu' pero PyTorch no detecta CUDA. Usa --backend cpu o revisa la instalación.")
    work = salida / "work"
    dir_muestra, ids_por_clase, firma, ids_por_edad = preparar_muestra(P, work, log)
    ids = sorted({i for v in ids_por_clase.values() for i in v})
    semillas = list(getattr(P, "SEMILLAS", [P.SEMILLA]))
    ctx = SimpleNamespace(P=P, mods=mods, work=work, salida=salida, dir_muestra=dir_muestra,
                          ids_muestra=ids, ids_por_clase=ids_por_clase, ids_por_edad=ids_por_edad,
                          firma_muestra=firma, semilla=P.SEMILLA, semillas=semillas, backend=backend,
                          usar_brisque=P.USAR_BRISQUE, num_grupos_eval=P.NUM_GRUPOS_EVAL)
    log(f"Backend: {backend} | muestra: {len(ids)} imágenes | clases: {list(ids_por_clase)} | "
        f"rangos de edad: {sorted(ids_por_edad) if ids_por_edad else '-'} | salida: {salida}")
    if P.USAR_BRISQUE and cal._cargar_brisque() is None:
        ctx.usar_brisque = False

    defecto = pg.config_defecto(P)
    cfg_base = json.loads(json.dumps(defecto))          # punto de partida (inmutable)
    if a.partir_de:
        previo = json.loads(Path(a.partir_de).read_text(encoding="utf-8"))["mejor_config"]
        for e in cfg_base:
            cfg_base[e].update(previo.get(e, {}))
        if a.tamano:
            cfg_base["4"]["tamano"] = a.tamano
        log(f"Punto de partida: {a.partir_de}")

    dir_csv = salida / "csv_iteraciones"
    dir_res = salida / "resumenes"
    dir_res.mkdir(parents=True, exist_ok=True)
    todas: list[dict] = []
    todas_clases: list[dict] = []
    contador = 0
    t_inicio = time.time()

    def correr(cfg, etapa, ronda, carpeta, n_texto):
        nonlocal contador
        contador += 1
        t0 = time.time()
        semillas = list(getattr(ctx, "semillas", [ctx.semilla]))
        resumenes = []
        hashes = []
        cacheada_todas = True
        rutas = []
        errores = []
        for sem in semillas:
            ctx_sem = SimpleNamespace(**{**ctx.__dict__, "semilla": sem})
            df = evaluar_config(cfg, ctx_sem)
            h = df.attrs["hash"]
            hashes.append(h)
            cacheada_todas = cacheada_todas and bool(df.attrs.get("cacheada"))
            meta = dict(iter_id=contador, ronda=ronda, etapa=etapa, hash_config=h, semilla=sem)
            ruta = escribir_csv_iteracion(df, cfg, meta, carpeta / f"semilla_{sem}")
            rutas.append(str(ruta.relative_to(salida)))
            # Un `num_grupos_eval` por clase: la cobertura se mide sobre TODOS los pares.
            n_esperados = ctx_sem.num_grupos_eval * max(1, len(ctx_sem.ids_por_clase))
            res_sem = cal.resumir(df, n_esperados)
            res_sem["semilla"] = sem
            resumenes.append(res_sem)
            rc = cal.resumir_por_clase(df)
            if not rc.empty:
                rc.insert(0, "semilla", sem)
                rc.insert(0, "hash_config", h)
                rc.insert(0, "etapa", etapa)
                rc.insert(0, "ronda", ronda)
                rc.insert(0, "iter_id", contador)
                todas_clases.extend(rc.to_dict("records"))
            if len(df) == 1 and str(df["estado"].iloc[0]).startswith("ERROR"):
                errores.append(str(df["estado"].iloc[0]))

        rdf = pd.DataFrame(resumenes)
        res = {k: float(rdf[k].mean()) for k in rdf.columns if k != "semilla" and pd.api.types.is_numeric_dtype(rdf[k])}
        for k in list(res.keys()):
            if k in rdf.columns:
                res[f"{k}_std_semillas"] = float(rdf[k].std(ddof=0)) if len(rdf) > 1 else 0.0
        res["n_semillas"] = len(semillas)
        hcfg = pg.hash_obj(hashes)
        error = "; ".join(errores[:2])
        fila = dict(iter_id=contador, ronda=ronda, etapa=etapa, hash_config=hcfg,
                    estado_iteracion=error or "ok", csv=";".join(rutas), **res, **aplanar(cfg))
        log(f"  [{n_texto}] {'(caché) ' if cacheada_todas else ''}{time.time() - t0:6.1f}s  "
            f"SSIM={res.get('SSIM_vs_fuentes', float('nan')):.4f}±{res.get('SSIM_vs_fuentes_std_semillas', 0):.4f} "
            f"PSNR={res.get('PSNR_vs_fuentes', float('nan')):.2f} "
            f"BRISQUE={res.get('BRISQUE_generada', float('nan')):.2f} nit_rel={res.get('nitidez_rel', float('nan')):.3f} "
            f"dens_rel={res.get('dens_rel_generada', float('nan')):.3f} "
            f"pares={res.get('n_pares_eval', 0):.0f}/{res.get('n_pares_esperados', 0):.0f}" +
            (f"  {error[:90]}" if error else ""))
        return fila

    try:
        log("\n" + "=" * 78 + "\nITERACIÓN BASE (valores por defecto)\n" + "=" * 78)
        fila_base = correr(cfg_base, "baseline", 0, dir_csv / "00_baseline", "base")
        todas.append(fila_base)

        survivors = [json.loads(json.dumps(cfg_base))]
        for etapa in etapas:
            for ronda in range(1, rondas_etapa(P, etapa) + 1):
                cs = cands[etapa]
                if len(cs) == 1:
                    for s in survivors:
                        s[etapa] = dict(cs[0])
                    log(f"\n[ronda {ronda} | etapa {etapa}] parámetros fijos; sin búsqueda.")
                    continue
                n_total = len(survivors) * len(cs)
                log("\n" + "=" * 78 + f"\nRONDA {ronda} | ETAPA {etapa}: {n_total} iteraciones\n" + "=" * 78)
                filas, cfgs, k = [], [], 0
                for estado in survivors:
                    for cand in cs:
                        k += 1
                        cfg = {**estado, etapa: dict(cand)}
                        log(f" etapa {etapa} {k}/{n_total}: {diff_defecto(cand, defecto[etapa])}")
                        filas.append(correr(cfg, etapa, ronda, dir_csv / f"ronda_{ronda}" / f"paso_{etapa}",
                                            f"{k}/{n_total}"))
                        cfgs.append(cfg)
                res = cal.puntuar(pd.DataFrame(filas), P)
                usadas = res.attrs.get("metricas_usadas", [])
                orden = res[res["cumple"]].sort_values(["score", "iter_id"], ascending=[False, True])
                nsel = len(orden) if P.TOP_K is None else P.TOP_K
                elegidos, vistos = [], set()
                cand_idx = list(orden.index)
                if len(cand_idx) >= 2:
                    top1, top2 = cand_idx[0], cand_idx[1]
                    gap = float(res.loc[top1, "score"] - res.loc[top2, "score"])
                    # Desviación entre semillas en unidades del SCORE: cada std se normaliza por
                    # el rango de su métrica en esta etapa y se pondera como en `puntuar`.
                    # (Antes se comparaba una std cruda de PSNR ~1.4 contra un gap de score 0–1,
                    # lo que declaraba empate casi siempre y elegía la opción cacheada.)
                    num_w, den_w = 0.0, 0.0
                    for m, (_signo, peso) in P.METRICAS_SCORE.items():
                        if peso == 0:
                            continue
                        cstd = f"{m}_std_semillas"
                        col = res[m] if m in res.columns else None
                        if cstd not in res.columns or col is None:
                            continue
                        v = res.loc[top1, cstd]
                        if pd.isna(v):
                            continue
                        rango = float(col.max() - col.min()) if col.notna().any() else 0.0
                        std_norm = float(v) / rango if rango > 1e-12 else 0.0
                        num_w += peso * min(std_norm, 1.0)
                        den_w += peso
                    umbral = ((num_w / den_w) if den_w > 0
                              else float(getattr(P, "DESVIACION_EMPATE_SCORE", 0.0)))
                    if gap <= umbral:
                        # Empate dentro de la desviación: preferir el más barato (menor tiempo_s).
                        cerca = [i for i in cand_idx if float(res.loc[top1, "score"] - res.loc[i, "score"]) <= umbral]
                        cerca = sorted(cerca, key=lambda i: (float(res.loc[i, "tiempo_s"]) if pd.notna(res.loc[i, "tiempo_s"]) else float("inf"),
                                                             -float(res.loc[i, "score"])))
                        cand_idx = cerca + [i for i in cand_idx if i not in cerca]
                        log(f"  >> Empate dentro de desviación (gap={gap:.4f} <= {umbral:.4f}): se prefiere menor tiempo_s.")
                for idx in cand_idx:
                    h = res.loc[idx, "hash_config"]
                    if h not in vistos:
                        vistos.add(h)
                        elegidos.append(idx)
                    if len(elegidos) >= nsel:
                        break
                res["seleccionada"] = res.index.isin(elegidos)
                if elegidos:
                    survivors = [cfgs[i] for i in elegidos]
                    mejor = res.loc[elegidos[0]]
                    log(f"\n  >> Mejor de la etapa {etapa}: iter {int(mejor['iter_id'])} | score {mejor['score']:.3f} "
                        f"| {diff_defecto(cfgs[elegidos[0]][etapa], defecto[etapa])}")
                    log(f"     métricas del puntaje: {', '.join(usadas)}")
                else:
                    log(f"\n  >> [AVISO] Ninguna iteración de la etapa {etapa} cumplió las restricciones; "
                        "se conserva la configuración anterior (revisa MIN_TASA_* en el archivo de parámetros).")
                res = ordenar_columnas(res, ["iter_id", "ronda", "etapa", "hash_config", "estado_iteracion", "score",
                                             "ranking", "seleccionada", "cumple", "csv"] + cal.COLS_COSTO[:1]
                                       + ["n_pares_eval", "n_pares_esperados", "tasa_valido", "tasa_convergio"]
                                       + list(P.METRICAS_SCORE), etapa)
                res.sort_values("ranking").to_csv(dir_res / f"resumen_ronda{ronda}_paso_{etapa}.csv",
                                                  index=False, encoding="utf-8-sig")
                todas.extend(res.to_dict("records"))
    except KeyboardInterrupt:
        log("\nInterrumpido. Todo lo calculado quedó en caché: vuelve a ejecutar el mismo comando para reanudar.")
        raise

    # --- salidas globales ---
    mejor_cfg = survivors[0]
    g = pd.DataFrame(todas)
    g = ordenar_columnas(g, ["iter_id", "ronda", "etapa", "hash_config", "estado_iteracion", "score", "ranking",
                             "seleccionada", "cumple", "csv"] + list(P.METRICAS_SCORE))
    g.to_csv(dir_res / "resumen_global.csv", index=False, encoding="utf-8-sig")
    if todas_clases:
        pd.DataFrame(todas_clases).to_csv(dir_res / "resumen_por_clase.csv", index=False, encoding="utf-8-sig")

    n_esperados = ctx.num_grupos_eval * max(1, len(ctx.ids_por_clase))
    r_base = cal.resumir(evaluar_config(cfg_base, ctx), n_esperados)     # ambas salen de caché
    r_best = cal.resumir(evaluar_config(mejor_cfg, ctx), n_esperados)
    cols = cal.COLS_METRICAS + cal.COLS_COSTO
    comp = pd.DataFrame({"baseline": {c: r_base[c] for c in cols}, "mejor": {c: r_best[c] for c in cols}})
    comp["delta"] = comp["mejor"] - comp["baseline"]
    comp.index.name = "metrica"
    comp.to_csv(dir_res / "comparacion_baseline_vs_mejor.csv", encoding="utf-8-sig")

    out_json = dict(
        fecha=dt.datetime.now().isoformat(timespec="seconds"), vista=P.VISTA,
        mejor_config=mejor_cfg, config_baseline=cfg_base,
        metricas_mejor={c: r_best[c] for c in cols}, metricas_baseline={c: r_base[c] for c in cols},
        criterio=dict(
            metricas=P.METRICAS_SCORE,
            min_tasa_valido=P.MIN_TASA_VALIDO,
            min_tasa_convergencia=P.MIN_TASA_CONVERGENCIA,
            min_cobertura_pares=P.MIN_COBERTURA_PARES,
            nitidez_rel_min=getattr(P, "NITIDEZ_REL_MIN", 0.7),
            nitidez_rel_max=getattr(P, "NITIDEZ_REL_MAX", 1.5),
            max_ssim_vs_fuente=getattr(P, "MAX_SSIM_VS_FUENTE", 0.95),
        ),
        nota="Búsqueda por etapas: cada etapa se optimizó con las posteriores en su valor por defecto "
             "(o en el valor ya optimizado en rondas posteriores).")
    (salida / "mejores_parametros.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False, default=str),
                                                    encoding="utf-8")
    (salida / "comandos_mejor_config.txt").write_text(comandos_reproduccion(mejor_cfg, P), encoding="utf-8")
    manifiesto = dict(
        fecha=dt.datetime.now().isoformat(timespec="seconds"), duracion_min=round((time.time() - t_inicio) / 60, 2),
        iteraciones=contador, cota_plan=total, backend=backend, n_imagenes=len(ids),
        ids_muestra=ids, ids_por_clase=ids_por_clase,
        ids_por_edad=ids_por_edad, muestra_por_edad=bool(getattr(P, "MUESTRA_POR_EDAD", False)),
        num_grupos_eval=P.NUM_GRUPOS_EVAL, semilla=P.SEMILLA, semillas=semillas,
        top_k=P.TOP_K, rondas=P.RONDAS, etapas=etapas,
        brisque=ctx.usar_brisque,
        variantes_bary=list(P.GRILLAS["8a"].get("variante_bary", ["debiased"])),
        rondas_por_etapa={e: rondas_etapa(P, e) for e in etapas},
        metricas_score=P.METRICAS_SCORE,
        restricciones=dict(
            nitidez_rel_min=getattr(P, "NITIDEZ_REL_MIN", 0.7),
            nitidez_rel_max=getattr(P, "NITIDEZ_REL_MAX", 1.5),
            max_ssim_vs_fuente=getattr(P, "MAX_SSIM_VS_FUENTE", 0.95),
        ),
        python=platform.python_version(), argumentos=vars(a))
    (salida / "manifiesto.json").write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False, default=str),
                                            encoding="utf-8")
    if a.limpiar_work:
        shutil.rmtree(work, ignore_errors=True)

    log("\n" + "=" * 78 + "\nRESULTADO\n" + "=" * 78)
    for e in P.ORDEN_ETAPAS:
        log(f"  etapa {e:>2s}: {diff_defecto(mejor_cfg[e], defecto[e])}")
    log(f"\n{contador} iteraciones en {(time.time() - t_inicio) / 60:.1f} min")
    log(f"CSV por iteración : {dir_csv}")
    log(f"Resúmenes         : {dir_res}")
    log(f"Mejor configuración: {salida / 'mejores_parametros.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
