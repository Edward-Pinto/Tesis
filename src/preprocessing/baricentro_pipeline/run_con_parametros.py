# -*- coding: utf-8 -*-
"""run_con_parametros.py — wrapper del paso 8 con los parámetros del grid search.

`main.py` expone por línea de comandos casi todo el protocolo, pero hay seis valores que
viven como constantes de módulo y que el grid search (gridsearch/calidad_grid.py) ajusta
directamente en memoria:

    barycenter_pipeline.py : NUM_ITER_MAX, STOP_THR, STAB_THR
    config.py              : PERCENTIL_ESCALA, CLAHE_CLIP, CLAHE_GRID,
                             REG_RESOLUCION_REFERENCIA, NUM_ITER_MAX

Este wrapper los acepta como opciones extra, los aplica a los módulos y delega el resto de
los argumentos en `main.main()` sin duplicar su parser. Así `run_all.py` puede reproducir
exactamente una configuración ganadora sin editar archivos a mano.

Uso (desde la raíz del proyecto):

    python src/preprocessing/baricentro_pipeline/run_con_parametros.py \
        --data-dir data/processed/Final_preprocessed/step_7/invertida/AP/datos \
        --output-dir results/... --regs 0.001 --clahe-clip 2.0 --clahe-grid 8 \
        --num-iter-max 20000 --stop-thr 0.0001 --stab-thr none

Opciones extra (todas opcionales; si no se pasan, quedan los valores de config.py):
    --stop-thr, --num-iter-max, --stab-thr, --percentil-escala, --clahe-clip,
    --clahe-grid, --reg-resolucion-referencia
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
if str(AQUI) not in sys.path:
    sys.path.insert(0, str(AQUI))

import barycenter_pipeline as bary  # noqa: E402
import config  # noqa: E402
import main as pipeline_main  # noqa: E402


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _flotante_o_none(texto: str | None) -> float | None:
    """'none'/'null'/'auto'/'' -> None; en cualquier otro caso, float."""
    if texto is None or str(texto).strip().lower() in {"", "none", "null", "auto"}:
        return None
    return float(texto)


def separar_y_aplicar(argv: list[str]) -> list[str]:
    """Saca las opciones propias de `argv`, las aplica a los módulos y devuelve el resto."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--stop-thr", type=float, default=None)
    ap.add_argument("--num-iter-max", type=int, default=None)
    ap.add_argument("--stab-thr", type=_flotante_o_none, default=None)
    ap.add_argument("--percentil-escala", type=float, default=None)
    ap.add_argument("--clahe-clip", type=float, default=None)
    ap.add_argument("--clahe-grid", type=int, default=None)
    ap.add_argument("--reg-resolucion-referencia", type=float, default=None)
    extras, restantes = ap.parse_known_args(argv)

    if extras.stop_thr is not None:
        bary.STOP_THR = extras.stop_thr          # la función de bary lo lee como global
        config.STOP_THR = extras.stop_thr        # ...y main.py lo registra en el JSON
    if extras.num_iter_max is not None:
        bary.NUM_ITER_MAX = extras.num_iter_max
        config.NUM_ITER_MAX = extras.num_iter_max
    if extras.stab_thr is not None:
        bary.STAB_THR = extras.stab_thr
        config.STAB_THR = extras.stab_thr
    if extras.percentil_escala is not None:
        config.PERCENTIL_ESCALA = extras.percentil_escala
    if extras.clahe_clip is not None:
        config.CLAHE_CLIP = extras.clahe_clip
    if extras.clahe_grid is not None:
        config.CLAHE_GRID = extras.clahe_grid
    if extras.reg_resolucion_referencia is not None:
        config.REG_RESOLUCION_REFERENCIA = extras.reg_resolucion_referencia
    return restantes


def main() -> None:
    argv = separar_y_aplicar(sys.argv[1:])
    sys.argv = [sys.argv[0], *argv]
    pipeline_main.main()


if __name__ == "__main__":
    main()
