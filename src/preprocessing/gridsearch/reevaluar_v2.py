# -*- coding: utf-8 -*-
"""reevaluar_v2.py — PASO 2 del plan de sesiones: recalcular v2 sin GPU.

Los CSV por iteración de v2 guardan las métricas crudas (SSIM, PSNR, BRISQUE,
nitidez, referencia euclidiana). Este script vuelve a puntuar esas iteraciones
con el criterio corregido del Paso 1 (parametros_grid_v3) y compara ganadores.

No necesita CUDA: solo lee CSV. No modifica las corridas v2.

Limitaciones documentadas en la salida:
  - v2 muestreó `pesos` como parámetro de búsqueda (hoy están fijos en [0.2, 0.8]),
    así que la etapa 8a no es estrictamente comparable.
  - v2 no guardó `SSIM_max_vs_fuente`, por lo que esa restricción no se puede
    reaplicar sobre los resúmenes (sí se aplica la de nitidez y las tasas).

Uso:
  python src/preprocessing/gridsearch/reevaluar_v2.py
  python src/preprocessing/gridsearch/reevaluar_v2.py \
      --corridas results/gridsearch/corrida_v2_AP results/gridsearch/corrida_v2_PA
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
if str(AQUI) not in sys.path:
    sys.path.insert(0, str(AQUI))

import calidad_grid as cal                                    # noqa: E402
from gridsearch_preprocesamiento import cargar_parametros     # noqa: E402

RAIZ = Path(__file__).resolve().parents[3]


def _ganadores(df: pd.DataFrame, columna: str) -> dict[str, int]:
    """Mejor iteración por etapa según `columna` (desempate: la más temprana)."""
    out = {}
    for etapa, sub in df.groupby("etapa", sort=False):
        validas = sub[sub[columna].notna()]
        if validas.empty:
            continue
        mejor = validas.sort_values([columna, "iter_id"], ascending=[False, True]).iloc[0]
        out[str(etapa)] = int(mejor["iter_id"])
    return out


def _cambios(fila_v2: pd.Series, fila_v3: pd.Series, cols: list[str]) -> str:
    dif = []
    for c in cols:
        a, b = fila_v2.get(c), fila_v3.get(c)
        if pd.isna(a) and pd.isna(b):
            continue
        if str(a) != str(b):
            dif.append(f"{c}: {a} → {b}")
    return "; ".join(dif) if dif else "(sin cambios)"


def reevaluar_corrida(corrida: Path, P, salida: Path) -> Path:
    resumen = corrida / "resumenes" / "resumen_global.csv"
    if not resumen.exists():
        raise SystemExit(f"No existe {resumen}")
    df = pd.read_csv(resumen)
    df["score_v2"] = pd.to_numeric(df["score"], errors="coerce")
    scored = cal.puntuar(df, P)                      # añade cumple / score / ranking nuevos
    scored = scored.rename(columns={"score": "score_v3"})
    scored["delta_score"] = scored["score_v3"] - scored["score_v2"]
    vista = corrida.name.rsplit("_", 1)[-1]
    cols_params = [c for c in scored.columns if c.startswith("p") and c[1:2].isdigit() and "_" in c]

    detalle = scored[["iter_id", "ronda", "etapa", "score_v2", "score_v3", "delta_score",
                      "cumple", "seleccionada", "tiempo_s"] + list(P.METRICAS_SCORE)]
    detalle.to_csv(salida / f"reevaluacion_v2_{vista}_detalle.csv", index=False, encoding="utf-8-sig")

    seleccionadas = scored[scored["seleccionada"].fillna(False).astype(bool)]
    antiguos = {str(e): int(g.iloc[0]["iter_id"]) for e, g in seleccionadas.groupby("etapa", sort=False)}
    antiguos["baseline"] = 1
    nuevos = _ganadores(scored[scored["cumple"]], "score_v3")
    nuevos.setdefault("baseline", 1)
    filas = []
    for etapa in sorted(set(antiguos) | set(nuevos), key=lambda e: (len(e), e)):
        i_old, i_new = antiguos.get(etapa), nuevos.get(etapa)
        r_old = scored.loc[scored["iter_id"] == i_old].iloc[0] if i_old else None
        r_new = scored.loc[scored["iter_id"] == i_new].iloc[0] if i_new else None
        filas.append(dict(
            etapa=etapa,
            ganador_v2_iter=i_old, score_v2=float(r_old["score_v2"]) if r_old is not None else None,
            cumple_v3_ganador_v2=bool(r_old["cumple"]) if r_old is not None else None,
            ganador_v3_iter=i_new, score_v3=float(r_new["score_v3"]) if r_new is not None else None,
            score_v3_del_ganador_v2=float(r_old["score_v3"]) if r_old is not None else None,
            cambios=_cambios(r_old, r_new, cols_params) if r_old is not None and r_new is not None else "—",
        ))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(salida / f"reevaluacion_v2_{vista}.csv", index=False, encoding="utf-8-sig")

    cambió = [fila["etapa"] for fila in filas
              if fila["ganador_v2_iter"] != fila["ganador_v3_iter"]]
    lineas = [
        f"# Reevaluación de v2 ({vista}) con el criterio del Paso 1", "",
        f"- Fuente: `{corrida}` ({len(scored)} iteraciones).",
        f"- Cambiaron de ganador: {', '.join(cambió) if cambió else 'ninguna etapa'}.",
        "- Pesos del puntaje: " + ", ".join(f"{m} ({s:+d}, {w})" for m, (s, w) in P.METRICAS_SCORE.items()),
        "- Restricciones: tasa de válidos ≥ %s, convergencia ≥ %s, cobertura ≥ %s, nitidez [%s, %s]."
        % (P.MIN_TASA_VALIDO, P.MIN_TASA_CONVERGENCIA, P.MIN_COBERTURA_PARES,
           P.NITIDEZ_REL_MIN, P.NITIDEZ_REL_MAX), "",
        "## Ganadores por etapa", "", "| Etapa | v2 (score viejo) | v3 (score nuevo) | ¿cambió? |",
        "|---|---:|---:|---|",
    ]
    def fmt(valor):
        return f"{valor:.4f}" if isinstance(valor, (int, float)) and pd.notna(valor) else "—"

    def it(valor):
        return f"iter {valor}" if valor is not None else "ninguno cumple"

    for fila in filas:
        lineas.append(f"| {fila['etapa']} | {it(fila['ganador_v2_iter'])} ({fmt(fila['score_v2'])}) | "
                      f"{it(fila['ganador_v3_iter'])} ({fmt(fila['score_v3'])}) | "
                      f"{'sí' if fila['ganador_v2_iter'] != fila['ganador_v3_iter'] else 'no'} |")
    lineas += ["", "## Limitaciones", "",
               "- v2 exploró `pesos` como parámetro; hoy están fijos en [0.2, 0.8]. La etapa 8a no es comparable.",
               "- v2 no guardó `SSIM_max_vs_fuente`; esa restricción no se pudo reaplicar sobre los resúmenes.",
               "- Solo se reevalúan etapas con ganador registrado en `resumen_global.csv`."]
    (salida / f"reevaluacion_v2_{vista}.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return tabla


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corridas", nargs="+", type=Path, default=[
        RAIZ / "results" / "gridsearch" / "corrida_v2_AP",
        RAIZ / "results" / "gridsearch" / "corrida_v2_PA",
    ])
    ap.add_argument("--parametros", default="parametros_grid_v3",
                    help="Módulo con el criterio corregido (def. parametros_grid_v3).")
    ap.add_argument("--salida", type=Path, default=RAIZ / "results" / "gridsearch" / "reevaluacion_v2")
    args = ap.parse_args()

    P = cargar_parametros(args.parametros)
    args.salida.mkdir(parents=True, exist_ok=True)
    for corrida in args.corridas:
        tabla = reevaluar_corrida(corrida, P, args.salida)
        print(f"{corrida.name}: {len(tabla)} etapas reevaluadas -> {args.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
