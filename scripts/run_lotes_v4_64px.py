#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_lotes_v4_64px.py — Ejecuta en secuencia:
  1. scripts/preparar_paso7_64px.py  (distribuciones paso 7 a 64px)
  2. scripts/generar_sinteticas_lotes_64px.py --vista AP --n 1390
  3. scripts/generar_sinteticas_lotes_64px.py --vista PA --n 371

Todo se escribe en data/processed/lotes_v4_64px/ y los logs en
results/lotes_v4_64px_run.log. No se modifica ningún archivo existente.
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results" / "lotes_v4_64px_run.log"

SCRIPTS = [
    ([sys.executable, "scripts/preparar_paso7_64px.py"], "Paso 7 a 64px"),
    ([sys.executable, "scripts/generar_sinteticas_lotes_64px.py",
      "--vista", "AP", "--n", "1390"], "Lote AP 64px"),
    ([sys.executable, "scripts/generar_sinteticas_lotes_64px.py",
      "--vista", "PA", "--n", "371"], "Lote PA 64px"),
]


def log(texto: str) -> None:
    línea = f"[{dt.datetime.now().isoformat(timespec='seconds')}] {texto}"
    print(línea, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(línea + "\n")


def main() -> int:
    log("=" * 70)
    log("INICIO: lote v4 a 64px (paso 7 + lotes AP + PA)")
    log("=" * 70)

    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    for cmd, nombre in SCRIPTS:
        log("")
        log("-" * 70)
        log(f"EJECUTANDO: {nombre}")
        log("-" * 70)
        log("  " + " ".join(str(c) for c in cmd))
        t0 = dt.datetime.now()
        try:
            resultado = subprocess.run(cmd, cwd=str(ROOT), check=True, env=env,
                                       capture_output=True, text=True)
            if resultado.stdout:
                for linea in resultado.stdout.strip().splitlines():
                    log(f"  {linea}")
            segundos = (dt.datetime.now() - t0).total_seconds()
            log(f"  OK: {nombre} en {segundos / 60:.1f} min")
        except subprocess.CalledProcessError as e:
            segundos = (dt.datetime.now() - t0).total_seconds()
            log(f"  ERROR: {nombre} falló con código {e.returncode} tras {segundos / 60:.1f} min")
            if e.stdout:
                for linea in e.stdout.strip().splitlines():
                    log(f"  STDOUT: {linea}")
            if e.stderr:
                for linea in e.stderr.strip().splitlines():
                    log(f"  STDERR: {linea}")
            return 1

    log("")
    log("=" * 70)
    log("COMPLETADO: lote v4 a 64px generado con éxito")
    log("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
