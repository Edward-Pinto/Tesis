#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_all.py -- ejecuta el preprocesamiento (pasos 2 a 7).

El paso 8 (baricentro) NO se ejecuta por defecto: se corre a mano con
`python src/preprocessing/baricentro_pipeline/run_con_parametros.py` (o con
--hasta 8, que existe solo como comodidad).

Parámetros del grid search
--------------------------
Los pasos 2..8 aceptan ahora TODOS los parámetros que explora
`src/preprocessing/gridsearch/` (mismos nombres y mismos valores por defecto).
Además, `--desde-gridsearch <ruta>` lee el `mejores_parametros.json` de una
corrida del grid search y usa su configuración ganadora como valores por
defecto, para reproducirla sobre TODO el dataset. Cualquier opción explícita
en la línea de comandos gana sobre el JSON.

Flujo que orquesta
------------------
    step_1  (entrada ya existente: Neumonia/AP, Neumonia/PA)
      -> step_2  crop_square.py              recorte de borde negro y cuadrado
      -> step_3  inpainting_marcadores.py    inpainting de marcadores
      -> step_4  reescalado_224.py           reescalado a 224x224 (DICOM)
      -> step_5  normalizacion_percentiles.py clip percentiles y [0,1] (npy)
      -> step_6  suavizado_gaussiano.py      suavizado gaussiano sigma=1 (npy)
      -> step_7  masa_normalizacion.py       masa + normalizacion a suma 1 (npy)

    step_8  baricentro_pipeline/run_con_parametros.py   (fuera del runner por defecto)

Por defecto corre las dos vistas (AP, PA) y las dos variantes de masa
(directa, invertida) y deja los resultados en:

    data/processed/Final_preprocessed/step_2/<vista>
    data/processed/Final_preprocessed/step_3/inpainting/<vista>
    data/processed/Final_preprocessed/step_4/<vista>
    data/processed/Final_preprocessed/step_5/<vista>
    data/processed/Final_preprocessed/step_6/<vista>
    data/processed/Final_preprocessed/step_7/<variante>/<vista>

Uso
---
    # Flujo completo hasta el paso 7 (rehace step_2..step_7 desde cero)
    python src/preprocessing/run_all.py

    # Ver los comandos sin ejecutar nada
    python src/preprocessing/run_all.py --dry-run

    # Prueba rapida con pocas imagenes, en una carpeta aparte (no toca las salidas reales)
    python src/preprocessing/run_all.py --limite 4 --num-grupos 1 --regs 0.003 \
        --dir-salida C:/Users/santy/AppData/Local/Temp/prueba_run_all

    # Reanudar a partir del paso 5 conservando lo anterior
    python src/preprocessing/run_all.py --desde 5 --sin-limpiar

    # Solo la variante directa y solo AP
    python src/preprocessing/run_all.py --variantes directa --vistas AP

    # Aplicar la mejor configuración encontrada por el grid search (puede ser
    # la carpeta de la corrida o el JSON directamente)
    python src/preprocessing/run_all.py --desde-gridsearch results/gridsearch/corrida_01

    # Afinar un parámetro encima del JSON (gana la opción explícita)
    python src/preprocessing/run_all.py --desde-gridsearch results/gridsearch/corrida_01 \
        --vistas AP PA --sigma 1.5

Notas
-----
* El paso 1 NO se regenera: se toma de <entrada>/step_1/Neumonia/<vista>.
  (Para regenerarlo: python src/evaluation/organizar_rsna_pneumonia_step1.py).
* El paso 8 NO se ejecuta: el runner termina en step_7. Para correrlo a mano,
  usa baricentro_pipeline/run_con_parametros.py sobre
  step_7/<variante>/<vista>/datos. (--hasta 8 sigue disponible si se quiere
  encadenar; ese wrapper permite fijar también los parámetros del grid search
  que en main.py son constantes de módulo: CLAHE, stop_thr, etc.)
* Antes de cada paso se borran solo las carpetas que ese paso va a regenerar,
  salvo que se pase --sin-limpiar.
* Si un paso falla, el runner se detiene con el codigo de salida del script y
  deja un manifiesto con lo ejecutado en <salida>/run_all_manifest.json.
  Con --dry-run no se escriben ni el manifiesto ni el log.
* Las carpetas de revision visual (step_2/review_crop_square y
  step_3/review_inpainting) son opcionales: usar --con-revision.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas del proyecto (funciona desde cualquier carpeta de trabajo)
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[2]
FINAL_PREPROCESADO = RAIZ / "data" / "processed" / "Final_preprocessed"
SRC_PREPROCESAMIENTO = RAIZ / "src" / "preprocessing"

VISTAS = ("AP", "PA")
VARIANTES = ("directa", "invertida", "gamma")
NOMBRE_JSON_GRID = "mejores_parametros.json"

# Correspondencia entre las etapas del grid search y los argumentos de este runner.
# La clave de la izquierda es la de `GRILLAS` en gridsearch/parametros_grid.py;
# la de la derecha es el `dest` del argparse de abajo (guiones -> guiones bajos).
MAPEO_GRIDSEARCH = {
    "2": {"thr": "thr", "min_frac": "min_frac", "margin": "margin", "max_trim": "max_trim",
          "size": "size", "max_black_after": "max_black_after", "min_kept": "min_kept"},
    "3": {"umbral_sat": "umbral_sat", "area_max_frac": "area_max_frac", "area_min_px": "area_min_px",
          "dilatacion": "dilatacion", "radio_inpaint": "radio_inpaint", "metodo": "metodo_inpaint",
          "usar_tophat": "usar_tophat", "tophat_kernel": "tophat_kernel",
          "tophat_umbral": "tophat_umbral", "max_frac_mascara": "max_frac_mascara"},
    "4": {"tamano": "tamano"},
    "5": {"p_bajo": "p_bajo", "p_alto": "p_alto", "ignorar_fondo": "ignorar_fondo"},
    "6": {"sigma": "sigma"},
    "7": {"gamma": "gamma", "eps": "eps", "mascara": "mascara", "cy": "cy", "cx": "cx",
          "ry": "ry", "rx": "rx", "suavidad": "suavidad"},
    "8a": {"reg": "regs", "reg_equivalente": "reg_equivalente", "metodo": "metodos",
           "tamano_grupo": "tamanos_grupo", "pesos": "pesos", "peso_min": "peso_min",
           "stop_thr": "stop_thr", "num_iter_max": "num_iter_max", "stab_thr": "stab_thr"},
    "8b": {"escala_salida": "escala_salida", "percentil_escala": "percentil_escala",
           "clahe_clip": "clahe_clip", "clahe_grid": "clahe_grid"},
}
DEST_LISTAS = {"regs", "metodos", "tamanos_grupo"}


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def ruta_corta(ruta: Path) -> str:
    """Ruta relativa a la raiz del proyecto si es posible (para registros legibles)."""
    try:
        return str(Path(ruta).resolve().relative_to(RAIZ))
    except ValueError:
        return str(ruta)


def ruta_json_gridsearch(referencia: Path) -> Path:
    """Acepta la carpeta de una corrida o la ruta del JSON directamente."""
    referencia = Path(referencia).resolve()
    if referencia.is_dir():
        referencia = referencia / NOMBRE_JSON_GRID
    if not referencia.is_file():
        raise SystemExit(f"No se encontró {referencia}. Pasa la carpeta de la corrida del grid search "
                         f"o la ruta a {NOMBRE_JSON_GRID}.")
    return referencia


def defaults_desde_gridsearch(argv: list[str]) -> tuple[dict, Path | None]:
    """Lee la configuración ganadora del grid search y la devuelve como defaults de argparse.

    Se llama ANTES de armar el parser: así una opción escrita explícitamente en la línea
    de comandos sobrescribe el valor del JSON sin necesidad de banderas adicionales.
    """
    if not any(a == "--desde-gridsearch" or a.startswith("--desde-gridsearch=") for a in argv):
        return {}, None

    solo_grid = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    solo_grid.add_argument("--desde-gridsearch", type=Path)
    referencia = solo_grid.parse_known_args(argv)[0].desde_gridsearch
    if referencia is None:
        raise SystemExit("--desde-gridsearch necesita una ruta (carpeta de corrida o archivo JSON).")
    ruta_json = ruta_json_gridsearch(referencia)

    datos = json.loads(ruta_json.read_text(encoding="utf-8"))
    cfg = datos.get("mejor_config")
    if not isinstance(cfg, dict):
        raise SystemExit(f"{ruta_json} no contiene 'mejor_config' (¿es un mejores_parametros.json?).")

    defaults: dict = {}
    for etapa, mapa in MAPEO_GRIDSEARCH.items():
        parametros = cfg.get(etapa, {})
        for clave, dest in mapa.items():
            if clave not in parametros:
                continue
            valor = parametros[clave]
            if dest in DEST_LISTAS and not isinstance(valor, (list, tuple)):
                valor = [valor]
            defaults[dest] = valor

    # La variante ganadora y la vista del grid search también pasan a ser el alcance por defecto.
    variante = cfg.get("7", {}).get("variante")
    if variante:
        defaults["variantes"] = [variante]
    vista = datos.get("vista")
    if vista in VISTAS:
        defaults["vistas"] = [vista]

    # Semilla y número de grupos viven en el manifiesto, no en 'mejor_config'.
    manifiesto = ruta_json.parent / "manifiesto.json"
    if manifiesto.is_file():
        m = json.loads(manifiesto.read_text(encoding="utf-8"))
        for clave, dest in (("semilla", "semilla"), ("num_grupos_eval", "num_grupos")):
            if clave in m and m[clave] is not None:
                defaults[dest] = m[clave]
    return defaults, ruta_json


def args_crop(args) -> list[str]:
    """Opciones del paso 2 compartidas por la corrida y la hoja de revision."""
    cmd = ["--thr", args.thr, "--min-frac", args.min_frac, "--margin", args.margin,
           "--max-trim", args.max_trim, "--max-black-after", args.max_black_after,
           "--min-kept", args.min_kept]
    if args.size:
        cmd += ["--size", args.size]
    return cmd


def args_inpainting(args) -> list[str]:
    """Opciones del paso 3 compartidas por la corrida y la galeria de revision."""
    cmd = ["--umbral-sat", args.umbral_sat, "--area-max-frac", args.area_max_frac,
           "--area-min-px", args.area_min_px, "--dilatacion", args.dilatacion,
           "--radio-inpaint", args.radio_inpaint, "--metodo", args.metodo_inpaint,
           "--tophat-kernel", args.tophat_kernel, "--tophat-umbral", args.tophat_umbral,
           "--max-frac-mascara", args.max_frac_mascara]
    if args.usar_tophat:
        cmd.append("--usar-tophat")
    return cmd


class Registro:
    """Escribe a consola y a un archivo de log simple."""

    def __init__(self, ruta: Path | None):
        self.ruta = ruta
        self.inicio = dt.datetime.now()
        if ruta is not None:
            ruta.parent.mkdir(parents=True, exist_ok=True)
            self._f = ruta.open("a", encoding="utf-8")
        else:
            self._f = None

    def linea(self, texto: str = "") -> None:
        print(texto, flush=True)
        if self._f is not None:
            self._f.write(texto + "\n")
            self._f.flush()

    def cerrar(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


def hay_archivos(carpeta: Path, extension: str | None = None) -> bool:
    if not carpeta.is_dir():
        return False
    if extension is None:
        return any(carpeta.rglob("*"))
    return any(carpeta.rglob(f"*{extension}"))


def borrar_si_existe(carpeta: Path, log: Registro, dry_run: bool) -> None:
    if not carpeta.exists():
        return
    log.linea(f"  limpiando {ruta_corta(carpeta)}")
    if not dry_run:
        shutil.rmtree(carpeta)


def detectar_backend() -> list[str]:
    """GPU si PyTorch detecta CUDA; en caso contrario CPU."""
    try:
        import torch

        return ["gpu"] if torch.cuda.is_available() else ["cpu"]
    except Exception:
        return ["cpu"]


def ejecutar(nombre: str, comando: list[str], log: Registro, dry_run: bool,
             manifiesto: list[dict]) -> float:
    """Ejecuta un script del flujo. Devuelve la duracion en segundos."""
    comando = [str(c) for c in comando]
    log.linea("")
    log.linea("=" * 78)
    log.linea(nombre)
    log.linea("=" * 78)
    log.linea("  " + " ".join(comando))
    t0 = time.time()

    if dry_run:
        log.linea("  [dry-run] no se ejecuta")
        manifiesto.append(dict(nombre=nombre, comando=comando, segundos=0.0, estado="dry-run"))
        return 0.0

    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        subprocess.run(comando, cwd=str(RAIZ), check=True, env=env)
    except FileNotFoundError as e:
        log.linea(f"  ERROR: no se encontro el ejecutable o el script: {e}")
        manifiesto.append(dict(nombre=nombre, comando=comando, segundos=time.time() - t0,
                               estado="error", error=str(e)))
        raise
    except subprocess.CalledProcessError as e:
        log.linea(f"  ERROR: el paso termino con codigo {e.returncode}")
        manifiesto.append(dict(nombre=nombre, comando=comando, segundos=time.time() - t0,
                               estado="error", codigo=e.returncode))
        raise RuntimeError(f"Fallo el paso '{nombre}' (codigo {e.returncode}).") from e

    segundos = time.time() - t0
    log.linea(f"  OK en {segundos / 60:.1f} min ({segundos:.1f} s)")
    manifiesto.append(dict(nombre=nombre, comando=comando, segundos=round(segundos, 2), estado="ok"))
    return segundos


# ---------------------------------------------------------------------------
# Paso 2: recorte cuadrado (una vez por vista)
# ---------------------------------------------------------------------------
def paso_2(args, entrada: Path, salida: Path, log: Registro, manifiesto: list[dict]) -> None:
    script = SRC_PREPROCESAMIENTO / "crop_square.py"
    for vista in args.vistas:
        origen = entrada / "step_1" / args.step1_subdir / vista
        if not args.dry_run and not hay_archivos(origen, ".dcm"):
            raise SystemExit(f"No hay DICOM de entrada en {origen}. Revisa step_1 o usa --dir-entrada.")
        destino = salida / "step_2" / vista
        borrar_si_existe(destino, log, args.dry_run)

        cmd = [sys.executable, script, "-i", ruta_corta(origen), "-o", ruta_corta(destino),
               "--apply", "--format", "dcm", "--seed", args.semilla] + args_crop(args)
        if args.limite:
            cmd += ["--sample", args.limite]
        ejecutar(f"Paso 2 - recorte cuadrado ({vista})", cmd, log, args.dry_run, manifiesto)


def revision_paso_2(args, entrada: Path, salida: Path, log: Registro, manifiesto: list[dict]) -> None:
    """Hojas de revision del recorte (no guardan imagenes recortadas)."""
    script = SRC_PREPROCESAMIENTO / "crop_square.py"
    for vista in args.vistas:
        origen = entrada / "step_1" / args.step1_subdir / vista
        destino = salida / "step_2" / "review_crop_square" / vista
        borrar_si_existe(destino, log, args.dry_run)
        cmd = [sys.executable, script, "-i", ruta_corta(origen), "-o", ruta_corta(destino),
               "--sample", args.revision_muestras, "--seed", args.semilla] + args_crop(args)
        ejecutar(f"Revision del paso 2 ({vista})", cmd, log, args.dry_run, manifiesto)


# ---------------------------------------------------------------------------
# Paso 3: inpainting de marcadores (una vez por vista)
# ---------------------------------------------------------------------------
def paso_3(args, salida: Path, log: Registro, manifiesto: list[dict]) -> None:
    script = SRC_PREPROCESAMIENTO / "inpainting_marcadores.py"
    for vista in args.vistas:
        origen = salida / "step_2" / vista
        if not args.dry_run and not hay_archivos(origen, ".dcm"):
            raise SystemExit(f"No hay DICOM en {origen}. Ejecuta antes el paso 2.")
        destino = salida / "step_3" / "inpainting" / vista
        borrar_si_existe(destino, log, args.dry_run)

        cmd = [sys.executable, script, "--entrada", ruta_corta(origen),
               "--salida", ruta_corta(destino), "--formato", "dcm",
               "--semilla", args.semilla] + args_inpainting(args)
        if args.limite:
            cmd += ["--n-muestra", args.limite]
        ejecutar(f"Paso 3 - inpainting ({vista})", cmd, log, args.dry_run, manifiesto)


def revision_paso_3(args, salida: Path, log: Registro, manifiesto: list[dict]) -> None:
    """Galeria de revision del inpainting (no guarda imagenes procesadas)."""
    script = SRC_PREPROCESAMIENTO / "inpainting_marcadores.py"
    for vista in args.vistas:
        origen = salida / "step_2" / vista
        destino = salida / "step_3" / "review_inpainting" / vista
        borrar_si_existe(destino, log, args.dry_run)
        cmd = [sys.executable, script, "--entrada", ruta_corta(origen),
               "--salida", ruta_corta(destino), "--solo-galeria",
               "--n-muestra", args.revision_muestras, "--semilla", args.semilla] + args_inpainting(args)
        ejecutar(f"Revision del paso 3 ({vista})", cmd, log, args.dry_run, manifiesto)


# ---------------------------------------------------------------------------
# Paso 4: reescalado a 224 (una vez por vista)
# ---------------------------------------------------------------------------
def paso_4(args, salida: Path, log: Registro, manifiesto: list[dict]) -> None:
    script = SRC_PREPROCESAMIENTO / "reescalado_224.py"
    for vista in args.vistas:
        origen = salida / "step_3" / "inpainting" / vista
        if not args.dry_run and not hay_archivos(origen, ".dcm"):
            raise SystemExit(f"No hay DICOM en {origen}. Ejecuta antes el paso 3.")
        destino = salida / "step_4" / vista
        borrar_si_existe(destino, log, args.dry_run)

        cmd = [sys.executable, script, "--entrada", ruta_corta(origen),
               "--salida", ruta_corta(destino), "--extension", "dcm",
               "--tamano", args.tamano, "--n-muestras", args.n_muestras,
               "--semilla", args.semilla]
        if args.limite:
            cmd += ["--limite", args.limite]
        ejecutar(f"Paso 4 - reescalado a {args.tamano} ({vista})", cmd, log, args.dry_run, manifiesto)


# ---------------------------------------------------------------------------
# Paso 5: normalizacion por percentiles (una vez por vista)
# ---------------------------------------------------------------------------
def paso_5(args, salida: Path, log: Registro, manifiesto: list[dict]) -> None:
    script = SRC_PREPROCESAMIENTO / "normalizacion_percentiles.py"
    for vista in args.vistas:
        origen = salida / "step_4" / vista / "dcm"
        if not args.dry_run and not hay_archivos(origen, ".dcm"):
            raise SystemExit(f"No hay DICOM en {origen}. Ejecuta antes el paso 4.")
        destino = salida / "step_5" / vista
        borrar_si_existe(destino, log, args.dry_run)

        cmd = [sys.executable, script, "--entrada", ruta_corta(origen),
               "--salida", ruta_corta(destino), "--extension", "dcm", "--formato", "npy",
               "--p-bajo", args.p_bajo, "--p-alto", args.p_alto,
               "--n-muestras", args.n_muestras, "--semilla", args.semilla]
        if args.ignorar_fondo:
            cmd.append("--ignorar-fondo")
        if args.limite:
            cmd += ["--limite", args.limite]
        ejecutar(f"Paso 5 - normalizacion percentiles ({vista})", cmd, log, args.dry_run, manifiesto)


# ---------------------------------------------------------------------------
# Paso 6: suavizado gaussiano (una vez por vista)
# ---------------------------------------------------------------------------
def paso_6(args, salida: Path, log: Registro, manifiesto: list[dict]) -> None:
    script = SRC_PREPROCESAMIENTO / "suavizado_gaussiano.py"
    for vista in args.vistas:
        origen = salida / "step_5" / vista / "datos"
        if not args.dry_run and not hay_archivos(origen, ".npy"):
            raise SystemExit(f"No hay .npy en {origen}. Ejecuta antes el paso 5.")
        destino = salida / "step_6" / vista
        borrar_si_existe(destino, log, args.dry_run)

        cmd = [sys.executable, script, "--entrada", ruta_corta(origen),
               "--salida", ruta_corta(destino), "--extension", "npy", "--formato", "npy",
               "--sigma", args.sigma, "--n-muestras", args.n_muestras,
               "--semilla", args.semilla]
        if args.limite:
            cmd += ["--limite", args.limite]
        ejecutar(f"Paso 6 - suavizado gaussiano ({vista})", cmd, log, args.dry_run, manifiesto)


# ---------------------------------------------------------------------------
# Paso 7: masa + normalizacion a suma 1 (por variante y vista)
# ---------------------------------------------------------------------------
def mascara_para(variante: str, eleccion: str) -> str:
    if eleccion != "auto":
        return eleccion
    # Las dos configuraciones ganadoras usan máscara elíptica: AP cfg 6 (gamma)
    # y PA cfg 0 (invertida). `directa` va sin máscara.
    return "elipse" if variante in ("invertida", "gamma") else "ninguna"


def paso_7(args, salida: Path, log: Registro, manifiesto: list[dict]) -> None:
    script = SRC_PREPROCESAMIENTO / "masa_normalizacion.py"
    for variante in args.variantes:
        for vista in args.vistas:
            origen = salida / "step_6" / vista / "datos"
            if not args.dry_run and not hay_archivos(origen, ".npy"):
                raise SystemExit(f"No hay .npy en {origen}. Ejecuta antes el paso 6.")
            destino = salida / "step_7" / variante / vista
            borrar_si_existe(destino, log, args.dry_run)

            cmd = [sys.executable, script, "--entrada", ruta_corta(origen),
                   "--salida", ruta_corta(destino), "--extension", "npy",
                   "--variante", variante, "--gamma", args.gamma, "--eps", args.eps,
                   "--mascara", mascara_para(variante, args.mascara),
                   "--cy", args.cy, "--cx", args.cx, "--ry", args.ry, "--rx", args.rx,
                   "--suavidad", args.suavidad,
                   "--dtype", "float32", "--n-muestras", args.n_muestras,
                   "--semilla", args.semilla]
            if args.limite:
                cmd += ["--limite", args.limite]
            ejecutar(f"Paso 7 - masa {variante} ({vista})", cmd, log, args.dry_run, manifiesto)


# ---------------------------------------------------------------------------
# Paso 8: baricentro debiased + posprocesamiento + CLAHE
# ---------------------------------------------------------------------------
def paso_8(args, salida: Path, log: Registro, manifiesto: list[dict]) -> None:
    # El wrapper aplica los parámetros del grid search que en main.py son constantes de módulo.
    script = SRC_PREPROCESAMIENTO / "baricentro_pipeline" / "run_con_parametros.py"
    if not script.exists():
        raise SystemExit(f"No existe {script}")
    for variante in args.variantes:
        for vista in args.vistas:
            origen = salida / "step_7" / variante / vista / "datos"
            if not args.dry_run and not hay_archivos(origen, ".npy"):
                raise SystemExit(f"No hay distribuciones en {origen}. Ejecuta antes el paso 7.")
            destino = salida / "step_8" / args.nombre_corrida / variante / vista
            borrar_si_existe(destino, log, args.dry_run)

            cmd = [sys.executable, script,
                   "--data-dir", ruta_corta(origen),
                   "--output-dir", ruta_corta(destino),
                   "--clase", args.clase,
                   "--num-grupos", args.num_grupos,
                   "--tamanos-grupo", *args.tamanos_grupo,
                   "--regs", *args.regs,
                   "--backends", *args.backends,
                   "--metodos", *args.metodos,
                   "--pesos", args.pesos, "--peso-min", args.peso_min,
                   "--formato-salida", args.formato_salida,
                   "--escala-salida", args.escala_salida,
                   "--n-muestras", args.n_muestras,
                   "--semilla", args.semilla,
                   "--sobrescribir",
                   "--stop-thr", args.stop_thr, "--num-iter-max", args.num_iter_max,
                   "--percentil-escala", args.percentil_escala,
                   "--clahe-clip", args.clahe_clip, "--clahe-grid", args.clahe_grid,
                   "--reg-resolucion-referencia", args.reg_resolucion_referencia]
            if args.stab_thr is not None:
                cmd += ["--stab-thr", args.stab_thr]
            if args.reg_equivalente:
                cmd += ["--reg-equivalente"]
            if args.sin_npy:
                cmd += ["--sin-npy"]
            ejecutar(f"Paso 8 - baricentro ({variante}, {vista})", cmd, log, args.dry_run, manifiesto)


# ---------------------------------------------------------------------------
# Limpieza previa de las salidas que se van a regenerar
# ---------------------------------------------------------------------------
def limpiar_salidas(args, entrada: Path, salida: Path, log: Registro) -> None:
    log.linea("Limpieza de salidas que se van a regenerar")
    for paso in range(args.desde, args.hasta + 1):
        if paso == 2:
            for vista in args.vistas:
                borrar_si_existe(salida / "step_2" / vista, log, args.dry_run)
            if args.con_revision:
                borrar_si_existe(salida / "step_2" / "review_crop_square", log, args.dry_run)
        elif paso == 3:
            for vista in args.vistas:
                borrar_si_existe(salida / "step_3" / "inpainting" / vista, log, args.dry_run)
            if args.con_revision:
                borrar_si_existe(salida / "step_3" / "review_inpainting", log, args.dry_run)
        elif paso in (4, 5, 6):
            for vista in args.vistas:
                borrar_si_existe(salida / f"step_{paso}" / vista, log, args.dry_run)
        elif paso == 7:
            for variante in args.variantes:
                for vista in args.vistas:
                    borrar_si_existe(salida / "step_7" / variante / vista, log, args.dry_run)
        elif paso == 8:
            for variante in args.variantes:
                for vista in args.vistas:
                    borrar_si_existe(salida / "step_8" / args.nombre_corrida / variante / vista,
                                     log, args.dry_run)


# ---------------------------------------------------------------------------
# Resumen final
# ---------------------------------------------------------------------------
def resumen(args, salida: Path, log: Registro, duraciones: dict[str, float]) -> None:
    log.linea("")
    log.linea("=" * 78)
    log.linea("RESUMEN")
    log.linea("=" * 78)
    for nombre, segundos in duraciones.items():
        log.linea(f"  {nombre:<52s} {segundos / 60:8.1f} min")
    total = sum(duraciones.values())
    log.linea(f"  {'TOTAL':<52s} {total / 60:8.1f} min")

    log.linea("")
    log.linea("Salidas generadas:")
    for paso in range(args.desde, args.hasta + 1):
        if paso == 2:
            for vista in args.vistas:
                _linea_conteo(salida / "step_2" / vista, f"step_2/{vista}", log, ".dcm")
        elif paso == 3:
            for vista in args.vistas:
                _linea_conteo(salida / "step_3" / "inpainting" / vista,
                              f"step_3/inpainting/{vista}", log, ".dcm")
        elif paso in (4, 5, 6):
            for vista in args.vistas:
                sub = "dcm" if paso == 4 else "datos"
                _linea_conteo(salida / f"step_{paso}" / vista / sub,
                              f"step_{paso}/{vista}/{sub}", log)
        elif paso == 7:
            for variante in args.variantes:
                for vista in args.vistas:
                    _linea_conteo(salida / "step_7" / variante / vista / "datos",
                                  f"step_7/{variante}/{vista}/datos", log, ".npy")
        elif paso == 8:
            for variante in args.variantes:
                for vista in args.vistas:
                    base = salida / "step_8" / args.nombre_corrida / variante / vista
                    _linea_conteo(base / "imagenes_generadas",
                                  f"step_8/{args.nombre_corrida}/{variante}/{vista}/imagenes_generadas",
                                  log)


def _linea_conteo(carpeta: Path, etiqueta: str, log: Registro, extension: str | None = None) -> None:
    if not carpeta.is_dir():
        log.linea(f"  [falta] {etiqueta}")
        return
    if extension:
        n = sum(1 for _ in carpeta.rglob(f"*{extension}"))
    else:
        n = sum(1 for p in carpeta.rglob("*") if p.is_file())
    log.linea(f"  [{n:>6d}] {etiqueta}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parsear_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    defaults, ruta_grid = defaults_desde_gridsearch(argv)

    def D(dest: str, valor):
        """Valor del grid search si viene en el JSON; si no, el valor historico."""
        return defaults.get(dest, valor)

    ap = argparse.ArgumentParser(
        description="Ejecuta el preprocesamiento (step_2 a step_7; el step_8 se corre aparte).",
        formatter_class=argparse.RawDescriptionHelpFormatter)

    g = ap.add_argument_group("Alcance")
    g.add_argument("--desde", type=int, choices=range(2, 9), default=2,
                   help="Primer paso a ejecutar (2..8, def. 2).")
    g.add_argument("--hasta", type=int, choices=range(2, 9), default=7,
                   help="Ultimo paso a ejecutar (2..8, def. 7). El step_8 no se corre por defecto.")
    g.add_argument("--vistas", nargs="+", choices=VISTAS, default=D("vistas", list(VISTAS)),
                   help="Vistas a procesar (def. AP PA; con --desde-gridsearch, la vista del JSON).")
    g.add_argument("--variantes", nargs="+", choices=VARIANTES, default=D("variantes", ["gamma"]),
                   help="Variantes de masa del paso 7 (def. gamma = AP cfg 6; PA cfg 0 usa invertida).")
    g.add_argument("--sin-limpiar", action="store_true",
                   help="No borra las salidas previas antes de cada paso.")
    g.add_argument("--dry-run", action="store_true",
                   help="Muestra los comandos sin ejecutarlos.")
    g.add_argument("--con-revision", action="store_true",
                   help="Genera tambien las hojas/galerias de revision de los pasos 2 y 3.")
    g.add_argument("--revision-muestras", type=int, default=60,
                   help="Imagenes para las hojas de revision (def. 60).")

    g = ap.add_argument_group("Rutas")
    g.add_argument("--desde-gridsearch", type=Path, default=ruta_grid,
                   help="Carpeta de una corrida del grid search (o su mejores_parametros.json). "
                        "Sus valores pasan a ser los defaults; las opciones explicitas ganan.")
    g.add_argument("--dir-entrada", type=Path, default=FINAL_PREPROCESADO,
                   help="Raiz que contiene step_1 (def. Final_preprocessed).")
    g.add_argument("--dir-salida", type=Path, default=FINAL_PREPROCESADO,
                   help="Raiz donde se escriben step_2..step_7 (def. Final_preprocessed).")
    g.add_argument("--step1-subdir", default="Neumonia",
                   help="Subcarpeta dentro de step_1/<subdir>/<vista> con los DICOM de entrada "
                        "(def. Neumonia). Usa 'Todas' o similar si organizaste todas las clases por vista.")
    g.add_argument("--nombre-corrida", default="baricentro_test_1",
                   help="Subcarpeta del paso 8 (def. baricentro_test_1).")

    g = ap.add_argument_group("Parametros del paso 2 (crop_square.py)")
    g.add_argument("--thr", type=float, default=D("thr", 0.05),
                   help="Umbral de 'no negro' sobre [0,1] (def. 0.05).")
    g.add_argument("--min-frac", type=float, default=D("min_frac", 0.02),
                   help="Fraccion minima de fila/columna con contenido (def. 0.02).")
    g.add_argument("--margin", type=float, default=D("margin", 0.01),
                   help="Margen extra alrededor de la caja (def. 0.01).")
    g.add_argument("--max-trim", type=float, default=D("max_trim", 0.10),
                   help="Tolerancia para recortar al lado menor (def. 0.10).")
    g.add_argument("--size", type=int, default=D("size", None),
                   help="Reescalado interno del paso 2 (def. ninguno; lo hace el paso 4).")
    g.add_argument("--max-black-after", type=float, default=D("max_black_after", 0.15),
                   help="Alerta si el negro residual supera esto (def. 0.15).")
    g.add_argument("--min-kept", type=float, default=D("min_kept", 0.35),
                   help="Alerta si se conserva menos de esta fraccion (def. 0.35).")

    g = ap.add_argument_group("Parametros del paso 3 (inpainting_marcadores.py)")
    g.add_argument("--umbral-sat", type=float, default=D("umbral_sat", 0.98),
                   help="Umbral de saturacion sobre la imagen normalizada (def. 0.98).")
    g.add_argument("--area-max-frac", type=float, default=D("area_max_frac", 0.005),
                   help="Componente conexa maxima como fraccion de la imagen (def. 0.005).")
    g.add_argument("--area-min-px", type=int, default=D("area_min_px", 3),
                   help="Descarta componentes mas chicas (def. 3).")
    g.add_argument("--dilatacion", type=int, default=D("dilatacion", 3),
                   help="Radio de dilatacion de la mascara (def. 3).")
    g.add_argument("--radio-inpaint", type=int, default=D("radio_inpaint", 5),
                   help="Radio de vecindad de cv2.inpaint (def. 5).")
    g.add_argument("--metodo-inpaint", choices=["telea", "ns"], default=D("metodo_inpaint", "telea"),
                   help="Metodo de inpainting (def. telea).")
    g.add_argument("--usar-tophat", action=argparse.BooleanOptionalAction,
                   default=D("usar_tophat", False),
                   help="Detecta marcadores ademas con top-hat morfologico (def. no).")
    g.add_argument("--tophat-kernel", type=int, default=D("tophat_kernel", 15),
                   help="Kernel del top-hat (def. 15).")
    g.add_argument("--tophat-umbral", type=float, default=D("tophat_umbral", 0.25),
                   help="Umbral del top-hat (def. 0.25).")
    g.add_argument("--max-frac-mascara", type=float, default=D("max_frac_mascara", 0.02),
                   help="Si la mascara cubre mas, se omite y se marca revision (def. 0.02).")

    g = ap.add_argument_group("Parametros de los pasos 4 a 7")
    g.add_argument("--limite", type=int, default=0,
                   help="Procesa solo N imagenes por paso (0 = todas). Para pruebas rapidas.")
    g.add_argument("--tamano", type=int, default=D("tamano", 224), help="Lado de salida del paso 4 (def. 224).")
    g.add_argument("--p-bajo", type=float, default=D("p_bajo", 0.5), help="Percentil bajo del paso 5 (def. 0.5, cfg 6).")
    g.add_argument("--p-alto", type=float, default=D("p_alto", 99.5), help="Percentil alto del paso 5 (def. 99.5, cfg 6).")
    g.add_argument("--ignorar-fondo", action=argparse.BooleanOptionalAction,
                   default=D("ignorar_fondo", False),
                   help="Ignora el fondo al calcular percentiles (def. no).")
    g.add_argument("--sigma", type=float, default=D("sigma", 2.5), help="Sigma del paso 6 (def. 2.5, cfg 6).")
    g.add_argument("--eps", type=float, default=D("eps", 1e-4), help="Piso de masa del paso 7 (def. 1e-4, AP cfg 6; PA cfg 0 usa 1e-3).")
    g.add_argument("--gamma", type=float, default=D("gamma", 0.7), help="Gamma de la variante gamma (def. 0.7).")
    g.add_argument("--mascara", choices=["auto", "ninguna", "elipse"], default=D("mascara", "auto"),
                   help="Mascara del paso 7. 'auto': elipse para gamma e invertida (def. auto).")
    g.add_argument("--cy", type=float, default=D("cy", 0.50), help="Centro vertical de la elipse (def. 0.50).")
    g.add_argument("--cx", type=float, default=D("cx", 0.50), help="Centro horizontal de la elipse (def. 0.50).")
    g.add_argument("--ry", type=float, default=D("ry", 0.46), help="Semieje vertical de la elipse (def. 0.46).")
    g.add_argument("--rx", type=float, default=D("rx", 0.42), help="Semieje horizontal de la elipse (def. 0.42).")
    g.add_argument("--suavidad", type=float, default=D("suavidad", 0.08),
                   help="Suavidad del borde de la elipse (def. 0.08).")
    g.add_argument("--n-muestras", type=int, default=30,
                   help="PNG de muestra por paso (def. 30).")
    g.add_argument("--semilla", type=int, default=D("semilla", 42), help="Semilla global (def. 42).")

    g = ap.add_argument_group("Parametros del paso 8 (baricentro; solo con --hasta 8)")
    g.add_argument("--clase", default="neumonia", help="Etiqueta de las imagenes sinteticas.")
    g.add_argument("--num-grupos", type=int, default=D("num_grupos", 5),
                   help="Imagenes nuevas por combinacion (def. 5, como la corrida de referencia).")
    g.add_argument("--tamanos-grupo", type=int, nargs="+", default=D("tamanos_grupo", [2]),
                   help="Imagenes por baricentro (def. 2).")
    g.add_argument("--regs", type=float, nargs="+", default=D("regs", [0.003]),
                   help="Regularizaciones de Sinkhorn (def. 0.003 = AP cfg 6; PA cfg 0 usa 0.005).")
    g.add_argument("--backends", nargs="+", choices=["cpu", "gpu"], default=None,
                   help="Backends de calculo (def. autodetectado: gpu si hay CUDA).")
    g.add_argument("--metodos", nargs="+", choices=["sinkhorn", "sinkhorn_log"],
                   default=D("metodos", ["sinkhorn"]), help="Metodos de Sinkhorn (def. sinkhorn).")
    g.add_argument("--reg-equivalente", action=argparse.BooleanOptionalAction,
                   default=D("reg_equivalente", False),
                   help="Escala reg por resolucion (solo util con varias resoluciones).")
    g.add_argument("--pesos", choices=["uniformes", "aleatorios"], default=D("pesos", "uniformes"),
                   help="Pesos del baricentro (def. uniformes).")
    g.add_argument("--peso-min", type=float, default=D("peso_min", 0.2),
                   help="Peso minimo con pesos aleatorios (def. 0.2).")
    g.add_argument("--formato-salida", choices=["png", "dcm"], default="png",
                   help="Formato de las imagenes sinteticas (def. png).")
    g.add_argument("--escala-salida", choices=["suma_pre", "percentil"], default=D("escala_salida", "suma_pre"),
                   help="Escala de posprocesamiento (def. suma_pre).")
    g.add_argument("--sin-npy", action="store_true",
                   help="No guardar el baricentro crudo en .npy.")

    g = ap.add_argument_group("Parametros del paso 8 que el grid search ajusta en config.py")
    g.add_argument("--stop-thr", type=float, default=D("stop_thr", 1e-4),
                   help="Tolerancia de parada de Sinkhorn (def. 1e-4).")
    g.add_argument("--num-iter-max", type=int, default=D("num_iter_max", 200000),
                   help="Maximo de iteraciones de Sinkhorn (def. 200000).")
    g.add_argument("--stab-thr", type=str, default=D("stab_thr", None),
                   help="Umbral de estabilizacion de POT; 'none' = default de POT (def. none).")
    g.add_argument("--percentil-escala", type=float, default=D("percentil_escala", 99.5),
                   help="Percentil usado si escala_salida == 'percentil' (def. 99.5).")
    g.add_argument("--clahe-clip", type=float, default=D("clahe_clip", 1.0),
                   help="Limite de contraste de CLAHE (def. 1.0 = AP cfg 6; PA cfg 0 usa 0.5).")
    g.add_argument("--clahe-grid", type=int, default=D("clahe_grid", 8),
                   help="Tamano de la rejilla de CLAHE (def. 8 = AP cfg 6; PA cfg 0 usa 4).")
    g.add_argument("--reg-resolucion-referencia", type=float, default=224,
                   help="Resolucion de referencia con reg_equivalente (def. 224).")

    args = ap.parse_args(argv)
    if args.desde > args.hasta:
        ap.error("--desde no puede ser mayor que --hasta")
    if args.limite < 0:
        ap.error("--limite debe ser >= 0")
    if args.revision_muestras <= 0:
        ap.error("--revision-muestras debe ser > 0")
    if args.backends is None:
        args.backends = detectar_backend()
    args._gridsearch_json = str(ruta_grid) if ruta_grid is not None else None
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    args = parsear_argumentos()
    entrada = args.dir_entrada.resolve()
    salida = args.dir_salida.resolve()
    salida.mkdir(parents=True, exist_ok=True)

    # En dry-run no se escribe nada en la carpeta de salida: el manifiesto real debe
    # seguir reflejando la ultima corrida ejecutada, no una simulacion.
    log = Registro(None if args.dry_run else salida / "run_all.log")
    manifiesto: list[dict] = []
    duraciones: dict[str, float] = {}
    inicio = time.time()

    log.linea("=" * 78)
    log.linea(f"FLUJO DE PREPROCESAMIENTO (pasos {args.desde} a {args.hasta})")
    log.linea("=" * 78)
    log.linea(f"Inicio:        {dt.datetime.now().isoformat(timespec='seconds')}")
    log.linea(f"Entrada:       {ruta_corta(entrada)}")
    log.linea(f"Salida:        {ruta_corta(salida)}")
    log.linea(f"Pasos:         {args.desde}..{args.hasta}")
    log.linea(f"Vistas:        {', '.join(args.vistas)}")
    log.linea(f"Variantes:     {', '.join(args.variantes)}")
    log.linea(f"Backends:      {', '.join(args.backends)}")
    if args._gridsearch_json:
        log.linea(f"GridSearch:    {ruta_corta(args._gridsearch_json)}")
    if args.limite:
        log.linea(f"MODO PRUEBA:   {args.limite} imagenes por paso")
    if args.dry_run:
        log.linea("MODO DRY-RUN:  no se ejecuta ningun script")

    try:
        if not args.sin_limpiar:
            limpiar_salidas(args, entrada, salida, log)
        else:
            log.linea("Limpieza omitida (--sin-limpiar)")

        for paso in range(args.desde, args.hasta + 1):
            t0 = time.time()
            if paso == 2:
                paso_2(args, entrada, salida, log, manifiesto)
                if args.con_revision:
                    revision_paso_2(args, entrada, salida, log, manifiesto)
            elif paso == 3:
                paso_3(args, salida, log, manifiesto)
                if args.con_revision:
                    revision_paso_3(args, salida, log, manifiesto)
            elif paso == 4:
                paso_4(args, salida, log, manifiesto)
            elif paso == 5:
                paso_5(args, salida, log, manifiesto)
            elif paso == 6:
                paso_6(args, salida, log, manifiesto)
            elif paso == 7:
                paso_7(args, salida, log, manifiesto)
            elif paso == 8:
                paso_8(args, salida, log, manifiesto)
            duraciones[f"paso {paso}"] = duraciones.get(f"paso {paso}", 0.0) + (time.time() - t0)

        resumen(args, salida, log, duraciones)
        estado = "ok"
    except BaseException as e:
        estado = "error"
        log.linea("")
        log.linea(f"FLUJO INTERRUMPIDO: {e}")
        raise
    finally:
        duraciones["TOTAL"] = time.time() - inicio
        log.linea("")
        if args.dry_run:
            log.linea("Dry-run: no se escribieron manifiesto ni log en la carpeta de salida.")
        else:
            meta = dict(
                fecha=dt.datetime.now().isoformat(timespec="seconds"),
                estado=estado,
                duracion_s=round(time.time() - inicio, 2),
                entrada=str(entrada),
                salida=str(salida),
                gridsearch=args._gridsearch_json,
                argumentos={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                pasos=manifiesto,
            )
            (salida / "run_all_manifest.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            log.linea(f"Manifiesto: {ruta_corta(salida / 'run_all_manifest.json')}")
            log.linea(f"Log:        {ruta_corta(salida / 'run_all.log')}")
        log.cerrar()

    return 0


if __name__ == "__main__":
    sys.exit(main())
