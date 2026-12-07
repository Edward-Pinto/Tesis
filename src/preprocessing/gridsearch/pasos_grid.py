# -*- coding: utf-8 -*-
"""pasos_grid.py — Ejecuta los pasos 2-7 del preprocesamiento, encadenando carpetas.

No reimplementa nada: llama al `main()` real de crop_square, inpainting_marcadores,
reescalado_224, normalizacion_percentiles, suavizado_gaussiano y masa_normalizacion con los
mismos argumentos de línea de comandos que usa run_all.py. Así cada carpeta tiene exactamente
la estructura que esperan los pasos siguientes (datos/, registro/, dcm/ ...).

Cada carpeta de salida se nombra por el hash de los parámetros de TODOS los pasos anteriores
hasta ese paso inclusive:  work/step_<n>/<hash>/. Si dos iteraciones comparten los pasos 2-5, esos
pasos se calculan una sola vez y se reutilizan (marca `_OK`).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

try:
    from sklearn.model_selection import ParameterGrid
except Exception:  # pragma: no cover - fallback sin sklearn
    from itertools import product

    class ParameterGrid:
        """Fallback mínimo compatible con sklearn.model_selection.ParameterGrid."""

        def __init__(self, param_grid):
            self.param_grid = [param_grid] if isinstance(param_grid, dict) else list(param_grid)

        def __iter__(self):
            for grid in self.param_grid:
                items = list(grid.items())
                if not items:
                    yield {}
                    continue
                keys = [k for k, _ in items]
                vals = [v if isinstance(v, (list, tuple)) else [v] for _, v in items]
                for combo in product(*vals):
                    yield dict(zip(keys, combo))

        def __len__(self):
            total = 0
            for grid in self.param_grid:
                n = 1
                for v in grid.values():
                    n *= len(v) if isinstance(v, (list, tuple)) else 1
                total += n
            return total

PASOS_IMAGEN = ["2", "3", "4", "5", "6", "7"]

# Combinaciones que los scripts rechazarían: se descartan antes de evaluar.
VALIDACIONES = {
    "5": lambda c: 0 <= c["p_bajo"] < c["p_alto"] <= 100,
    "6": lambda c: c["sigma"] > 0,
    "7": lambda c: c["eps"] > 0 and (c["variante"] != "gamma" or c["gamma"] > 0),
}


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def hash_obj(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:10]


def cargar_modulos(P) -> SimpleNamespace:
    """Importa los scripts del proyecto (rutas tomadas del archivo de parámetros)."""
    for d in (P.DIR_BARICENTRO, P.DIR_SCRIPTS_PREPROC):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    imp = importlib.import_module
    return SimpleNamespace(
        crop=imp("crop_square"), inpaint=imp("inpainting_marcadores"), resc=imp("reescalado_224"),
        norm=imp("normalizacion_percentiles"), suav=imp("suavizado_gaussiano"),
        masa=imp("masa_normalizacion"),
        bary_cfg=imp("config"), bary=imp("barycenter_pipeline"), io=imp("io_utils"),
        post=imp("postproceso"),
    )


def expandir_grilla(etapa: str, grilla: dict, deps: dict | None = None) -> list[dict]:
    """Producto cartesiano de la grilla (como ParameterGrid de GridSearchCV), sin duplicados
    por parámetros inactivos y sin combinaciones inválidas. Devuelve dicts completos."""
    deps = deps or {}
    defectos = {k: v[0] for k, v in grilla.items()}
    vistos, salida = set(), []
    for combo in ParameterGrid({k: list(v) for k, v in grilla.items()}):
        c = dict(combo)
        for p, (cond, valores) in deps.items():
            if p in c and c.get(cond) not in valores:
                c[p] = defectos[p]                      # inactivo: valor canónico (evita duplicados)
        if etapa in VALIDACIONES and not VALIDACIONES[etapa](c):
            continue
        clave = json.dumps(c, sort_keys=True, default=str)
        if clave not in vistos:
            vistos.add(clave)
            salida.append(c)
    # La combinación por defecto primero y luego las que cambian menos parámetros: ante un empate
    # gana la opción más conservadora (sort estable).
    return sorted(salida, key=lambda c: sum(c[k] != defectos[k] for k in c))


def config_defecto(P) -> dict:
    """Configuración base: primer valor de cada lista de cada etapa."""
    return {e: {k: v[0] for k, v in P.GRILLAS[e].items()} for e in P.ORDEN_ETAPAS}


# ----------------------------------------------------------------------------
# Argumentos de línea de comandos de cada script (idénticos a run_all.py)
# ----------------------------------------------------------------------------
def argv_paso(paso: str, p: dict, entrada, salida, semilla: int, n_muestras: int = 1) -> list[str]:
    e, s = str(entrada), str(salida)
    if paso == "2":
        a = ["-i", e, "-o", s, "--apply", "--format", "dcm", "--thr", p["thr"],
             "--min-frac", p["min_frac"], "--margin", p["margin"], "--max-trim", p["max_trim"],
             "--max-black-after", p["max_black_after"], "--min-kept", p["min_kept"], "--seed", semilla]
        if p.get("size"):
            a += ["--size", p["size"]]
    elif paso == "3":
        a = ["--entrada", e, "--salida", s, "--formato", "dcm", "--semilla", semilla,
             "--umbral-sat", p["umbral_sat"], "--area-max-frac", p["area_max_frac"],
             "--area-min-px", p["area_min_px"], "--dilatacion", p["dilatacion"],
             "--radio-inpaint", p["radio_inpaint"], "--metodo", p["metodo"],
             "--tophat-kernel", p["tophat_kernel"], "--tophat-umbral", p["tophat_umbral"],
             "--max-frac-mascara", p["max_frac_mascara"]]
        if p["usar_tophat"]:
            a += ["--usar-tophat"]
    elif paso == "4":
        a = ["--entrada", e, "--salida", s, "--extension", "dcm", "--tamano", p["tamano"],
             "--n-muestras", n_muestras, "--semilla", semilla]
    elif paso == "5":
        a = ["--entrada", e, "--salida", s, "--extension", "dcm", "--formato", "npy",
             "--p-bajo", p["p_bajo"], "--p-alto", p["p_alto"], "--n-muestras", n_muestras,
             "--semilla", semilla]
        if p["ignorar_fondo"]:
            a += ["--ignorar-fondo"]
    elif paso == "6":
        a = ["--entrada", e, "--salida", s, "--extension", "npy", "--formato", "npy",
             "--sigma", p["sigma"], "--n-muestras", n_muestras, "--semilla", semilla]
    elif paso == "7":
        a = ["--entrada", e, "--salida", s, "--extension", "npy", "--variante", p["variante"],
             "--gamma", p["gamma"], "--eps", p["eps"], "--mascara", p["mascara"],
             "--cy", p["cy"], "--cx", p["cx"], "--ry", p["ry"], "--rx", p["rx"],
             "--suavidad", p["suavidad"], "--dtype", "float32", "--n-muestras", n_muestras,
             "--semilla", semilla]
    else:
        raise ValueError(f"paso desconocido: {paso}")
    return [str(x) for x in a]


def datos_dir(paso: str, nodo: Path) -> Path:
    """Subcarpeta con los datos que consume el paso siguiente."""
    return {"2": nodo, "3": nodo, "4": nodo / "dcm", "5": nodo / "datos",
            "6": nodo / "datos", "7": nodo / "datos"}[paso]


def _extension(paso: str) -> str:
    return ".dcm" if paso in ("2", "3", "4") else ".npy"


# ----------------------------------------------------------------------------
# Ejecución
# ----------------------------------------------------------------------------
def _main_de(paso: str, mods):
    return {"2": mods.crop.main, "3": mods.inpaint.main, "4": mods.resc.main,
            "5": mods.norm.main, "6": mods.suav.main, "7": mods.masa.main}[paso]


def ejecutar_main(paso: str, argv: list[str], mods, ruta_log: Path) -> None:
    """Llama al main() del script con stdout/stderr capturados (van a ruta_log)."""
    func = _main_de(paso, mods)
    buf = io.StringIO()
    error = None
    viejo_argv = sys.argv
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            if paso == "2":                       # crop_square.main() lee sys.argv directamente
                sys.argv = ["crop_square.py"] + argv
                func()
            else:
                func(argv)
    except SystemExit as e:
        if e.code not in (0, None):
            error = f"el script terminó con: {e.code}"
    except Exception as e:                        # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
    finally:
        sys.argv = viejo_argv
        ruta_log.parent.mkdir(parents=True, exist_ok=True)
        ruta_log.write_text(" ".join(argv) + "\n\n" + buf.getvalue(), encoding="utf-8")
    if error:
        cola = "\n".join(buf.getvalue().strip().splitlines()[-6:])
        raise RuntimeError(f"Paso {paso}: {error} | detalle en {ruta_log}\n{cola}")


def asegurar_cadena(cfg: dict, ctx) -> dict[str, Path]:
    """Corre (o reutiliza) los pasos 2-7 para `cfg`. Devuelve {paso: carpeta_nodo}."""
    entrada = ctx.dir_muestra
    acumulado, nodos = {}, {}
    for paso in PASOS_IMAGEN:
        acumulado[paso] = cfg[paso]
        h = hash_obj({"muestra": ctx.firma_muestra, "semilla": ctx.semilla, "pasos": dict(acumulado)})
        nodo = ctx.work / f"step_{paso}" / h
        if not (nodo / "_OK").exists():
            if nodo.exists():
                shutil.rmtree(nodo)
            nodo.mkdir(parents=True)
            argv = argv_paso(paso, cfg[paso], entrada, nodo, ctx.semilla, ctx.P.N_MUESTRAS_POR_PASO)
            ejecutar_main(paso, argv, ctx.mods, nodo / "log_paso.txt")
            n = sum(1 for _ in datos_dir(paso, nodo).glob(f"*{_extension(paso)}"))
            if n == 0:
                raise RuntimeError(f"Paso {paso}: no produjo archivos {_extension(paso)} en {datos_dir(paso, nodo)}")
            (nodo / "_OK").write_text(json.dumps({"paso": paso, "n_salidas": n, "params": acumulado},
                                                 default=str), encoding="utf-8")
        nodos[paso] = nodo
        entrada = datos_dir(paso, nodo)
    return nodos
