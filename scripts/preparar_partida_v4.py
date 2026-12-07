#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extrae la configuración ganadora corregida (v3) de cada vista y la deja como punto
de partida para la corrida v4 (etapas 8a/8b).

Entrada: results/gridsearch/reevaluacion_v3_<VISTA>_finalistas/configs.json
Salida:  results/gridsearch/v4_partida/<VISTA>.json  ->  {"mejor_config": {...}}
"""
from __future__ import annotations

import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
GANADORAS = {
    "AP": "reevaluacion_v3_AP_finalistas",
    "PA": "reevaluacion_v3_PA_finalistas",
}
CFG_GANADORA = {"AP": "6", "PA": "0"}


def main() -> int:
    destino = RAIZ / "results" / "gridsearch" / "v4_partida"
    destino.mkdir(parents=True, exist_ok=True)
    for vista, corrida in GANADORAS.items():
        configs = json.loads((RAIZ / "results" / "gridsearch" / corrida / "configs.json").read_text(encoding="utf-8"))
        cid = CFG_GANADORA[vista]
        if cid not in configs:
            raise SystemExit(f"{corrida}: no existe cfg {cid}")
        cfg = configs[cid]
        salida = destino / f"{vista}.json"
        salida.write_text(json.dumps({"mejor_config": cfg}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{vista}: cfg {cid} -> {salida}")
        print(f"   step7={cfg['7']['variante']} eps={cfg['7']['eps']} reg={cfg['8a']['reg']} "
              f"clahe=({cfg['8b']['clahe_clip']},{cfg['8b']['clahe_grid']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
