# -*- coding: utf-8 -*-
"""Paso 5 · Inspección visual de baricentros (grid search v3 corregido).

Genera, por cada combinación (vista, resolución), 30 baricentros (10 por clase) con
la configuración ganadora de la reevaluación corregida, y una figura de 4 paneles por
par: fuente A, fuente B, baricentro y promedio euclidiano.

Las imágenes de los cuatro paneles salen de `calidad_grid.evaluar_posproceso()`, así
que son exactamente las que se usaron para calcular las métricas. El criterio de paso
(estructuras anatómicas, artefactos, plausibilidad y superioridad visual frente al
promedio euclidiano) es HUMANO: este script solo prepara el material y marca señales
automáticas. La revisión con el director se registra en `pares.csv`.

Uso
---
    python src/validation/inspeccion_visual.py
    python src/validation/inspeccion_visual.py --solo-res 224 --solo-vista AP
    python src/validation/inspeccion_visual.py --n-por-clase 10 --semilla 42
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:  # consola de Windows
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

CONFIGS = (
    ("corrida_v3_AP", "AP", 224),
    ("corrida_v3_PA", "PA", 224),
    ("corrida_v3_AP_64", "AP", 64),
    ("corrida_v3_PA_64", "PA", 64),
)

CLASE_CORTA = {
    "Lung Opacity": "Lung Opacity",
    "No Lung Opacity / Not Normal": "No Lung Opacity",
    "Normal": "Normal",
}


def config_ganador(corrida: Path) -> tuple[dict, str]:
    """Lee la configuración ganadora corregida; si no existe, usa la v3 original."""
    nombre_reev = f"reevaluacion_{corrida.name.replace('corrida_v3', 'v3')}_finalistas"
    reev = RAIZ / "results" / "gridsearch" / nombre_reev
    resumen = reev / "resumen_configs.csv"
    configs = reev / "configs.json"
    if resumen.exists() and configs.exists():
        df = pd.read_csv(resumen)
        df = df.sort_values(["ranking", "cfg_id"], na_position="last")
        cfg_id = int(df.iloc[0]["cfg_id"])
        cfg = json.loads(configs.read_text(encoding="utf-8"))[str(cfg_id)]
        return cfg, f"{nombre_reev} (cfg {cfg_id})"
    datos = json.loads((corrida / "mejores_parametros.json").read_text(encoding="utf-8"))
    return datos["mejor_config"], "v3 original (sin reevaluación corregida)"


def banderas(fila: pd.Series, nit_min: float, nit_max: float) -> tuple[str, str]:
    avisos = []
    if str(fila.get("estado", "ok")) != "ok":
        avisos.append(f"estado={fila.get('estado')}")
    if float(fila.get("SSIM_max_vs_fuente", 0)) >= 0.95:
        avisos.append("copia_fuente")
    nit = float(fila.get("nitidez_rel", float("nan")))
    if np.isfinite(nit) and not (nit_min <= nit <= nit_max):
        avisos.append("nitidez_fuera_rango")
    if float(fila.get("frac_saturada", 0)) > 0.02:
        avisos.append("saturacion")
    if float(fila.get("delta_SSIM_vs_euclid_ref", 0)) <= 0:
        avisos.append("inferior_a_euclidiano")
    criticas = [a for a in avisos if a != "inferior_a_euclidiano"]
    return ("; ".join(avisos) or "ninguna"), ("alta" if criticas else "normal")


def elegir_figura(fila: pd.Series, dir_imagenes: Path, mods) -> list[np.ndarray]:
    sufijo = f"g{int(fila['grupo_idx']):04d}"
    ids = str(fila["imagenes_usadas"]).split(";")
    fuentes = [mods.post.leer_imagen_final(dir_imagenes / f"fuente_{mods.io.slug(i)}.png") for i in ids]
    baricentro = mods.post.leer_imagen_final(dir_imagenes / f"baricentro_{sufijo}.png")
    euclidiano = mods.post.leer_imagen_final(dir_imagenes / f"euclidiano_{sufijo}.png")
    return fuentes + [baricentro, euclidiano]


def dibujar_figura(imagenes: list[np.ndarray], fila: pd.Series, vista: str, res: int,
                   par_id: int, ruta: Path) -> None:
    titulos = ["Fuente A", "Fuente B", "Baricentro (Wasserstein)", "Promedio euclidiano"]
    fig, ejes = plt.subplots(1, 4, figsize=(13.2, 3.9))
    for ax, img, titulo in zip(ejes, imagenes, titulos):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(titulo, fontsize=10)
        ax.axis("off")

    ids = str(fila["imagenes_usadas"]).split(";")
    pesos = [float(w) for w in str(fila["pesos"]).split(";")]
    cls = CLASE_CORTA.get(str(fila.get("clase", "")), str(fila.get("clase", "")))
    pesos_txt = "/".join(f"{w:.2f}" for w in pesos)
    fig.suptitle(f"{vista} · {res}×{res} · {cls} · par {par_id:03d} · "
                 f"A={ids[0][:8]} B={ids[1][:8]} · pesos={pesos_txt}", fontsize=11)
    pies = (f"SSIM vs fuentes={float(fila['SSIM_vs_fuentes']):.3f}  |  "
            f"ΔSSIM (baricentro−euclid)={float(fila['delta_SSIM_vs_euclid_ref']):+.3f}  |  "
            f"ΔPSNR={float(fila['delta_PSNR_vs_euclid_ref']):+.2f} dB  |  "
            f"nitidez rel={float(fila['nitidez_rel']):.2f}  |  "
            f"SSIM máx vs fuente={float(fila['SSIM_max_vs_fuente']):.3f}")
    fig.text(0.5, 0.015, pies, ha="center", fontsize=8.5)
    fig.tight_layout(rect=[0, 0.06, 1, 0.90])
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def lamina_contacto(imagenes: list[np.ndarray], rutas: list[Path], ruta: Path,
                    titulo: str, columnas: int = 5) -> None:
    filas = int(np.ceil(len(imagenes) / columnas))
    fig, ejes = plt.subplots(filas, columnas, figsize=(2.35 * columnas, 2.6 * filas))
    ejes = np.atleast_1d(ejes).ravel()
    for ax in ejes:
        ax.axis("off")
    for i, (ax, img, ruta_par) in enumerate(zip(ejes, imagenes, rutas), start=1):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"par {i:03d}", fontsize=8)
        ax.axis("off")
    fig.suptitle(titulo, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def procesar_config(nombre: str, vista: str, res: int, args, mods, filas: list[dict]) -> dict:
    corrida = RAIZ / "results" / "gridsearch" / nombre
    salida = Path(args.salida).resolve()
    cfg, origen_cfg = config_ganador(corrida)
    manifiesto = json.loads((corrida / "manifiesto.json").read_text(encoding="utf-8"))
    ids_por_clase = manifiesto["ids_por_clase"]
    firma = pg.hash_obj({"ids_por_clase": ids_por_clase, "vista": vista})
    semilla = args.semilla
    n_esperados = args.n_por_clase * len(ids_por_clase)

    part = pd.read_csv(RAIZ / "data" / "processed" / "particion.csv", dtype={"patientId": str})
    elegibles = part[(part["particion"] == "train") & (~part["val_reservada"].astype(bool))]
    validos = set(elegibles["patientId"])
    clases = dict(zip(elegibles["patientId"], elegibles["class"]))
    for clase, ids in ids_por_clase.items():
        for pid in ids:
            if pid not in validos or clases[pid] != clase:
                raise SystemExit(f"{pid} no es train/{clase} válido en particion.csv")

    criterio = json.loads((corrida / "mejores_parametros.json").read_text(encoding="utf-8"))["criterio"]
    P = SimpleNamespace(
        NITIDEZ_REL_MIN=criterio["nitidez_rel_min"],
        NITIDEZ_REL_MAX=criterio["nitidez_rel_max"],
        MAX_SSIM_VS_FUENTE=criterio["max_ssim_vs_fuente"],
        MIN_TASA_VALIDO=criterio["min_tasa_valido"],
        MIN_TASA_CONVERGENCIA=criterio["min_tasa_convergencia"],
        MIN_COBERTURA_PARES=criterio["min_cobertura_pares"],
        METRICAS_SCORE=Pgrid.METRICAS_SCORE,
    )
    backend = args.backend
    if backend == "auto":
        backend = "gpu" if mods.bary_cfg.CUDA_AVAILABLE else "cpu"

    acumulado = {p: cfg[p] for p in pg.PASOS_IMAGEN}
    nodo7 = corrida / "work" / "step_7" / pg.hash_obj(
        {"muestra": firma, "semilla": semilla, "pasos": acumulado})
    if not (nodo7 / "_OK").exists():
        raise SystemExit(
            f"No existe el step_7 de la configuración ganadora ({vista} {res}): {nodo7}. "
            "Esa combinación no fue calculada en la v3; no se puede inspeccionar sin rehacer la cadena.")

    ctx = SimpleNamespace(
        P=P, mods=mods, work=corrida / "work", salida=salida, dir_muestra=corrida / "work" / "step_1_muestra",
        ids_muestra=sorted({i for v in ids_por_clase.values() for i in v}),
        ids_por_clase=ids_por_clase, firma_muestra=firma, semilla=semilla, semillas=[semilla],
        backend=backend, usar_brisque=True, num_grupos_eval=args.n_por_clase)

    h8a = pg.hash_obj({"8a": cfg["8a"], "ng": args.n_por_clase, "backend": backend,
                       "muestra": firma, "semilla": semilla})
    dir8a = salida / "work" / f"{vista}_{res}" / h8a
    dir_imagenes = salida / "imagenes" / f"{vista}_{res}"
    dir_figuras = salida / "figuras" / f"{vista}_{res}"
    dir_contactos = salida / "contactos" / f"{vista}_{res}"

    print("=" * 78)
    print(f"INSPECCIÓN {vista} {res}×{res} | {n_esperados} pares | {origen_cfg}")
    print("=" * 78)
    grupos = cal.armar_grupos(cfg["8a"], ctx)
    if len(grupos) != n_esperados:
        raise SystemExit(f"Se esperaban {n_esperados} grupos y se generaron {len(grupos)}")
    for g in grupos:
        if not all(0.2 - 1e-9 <= w <= 0.8 + 1e-9 for w in g["pesos"]):
            raise SystemExit(f"Peso fuera de [0.2, 0.8] en el par {g['idx']}")
    costos = cal.generar_baricentros(nodo7, grupos, cfg["8a"], ctx, dir8a)
    df = cal.evaluar_posproceso(nodo7, dir8a, costos, cfg["8b"], ctx, dir_imagenes=dir_imagenes)

    imagenes_bary: list[np.ndarray] = []
    imagenes_euc: list[np.ndarray] = []
    rutas_figuras: list[Path] = []
    for par_id, (_, fila) in enumerate(df.iterrows(), start=1):
        pesos_txt = "/".join(f"{float(w):.2f}" for w in str(fila["pesos"]).split(";"))
        slug_cls = (str(fila.get("clase", "")).lower()
                    .replace(" / ", "_").replace(" ", "_").replace("/", "_"))
        ruta_figura = dir_figuras / f"par_{par_id:03d}_{slug_cls}.png"
        imagenes = elegir_figura(fila, dir_imagenes, mods)
        dibujar_figura(imagenes, fila, vista, res, par_id, ruta_figura)
        imagenes_bary.append(imagenes[2])
        imagenes_euc.append(imagenes[3])
        rutas_figuras.append(ruta_figura)

        banderas_txt, prioridad = banderas(fila, P.NITIDEZ_REL_MIN, P.NITIDEZ_REL_MAX)
        registro = {c: fila.get(c) for c in (
            "estado", "clase", "imagenes_usadas", "pesos", "resolucion", "reg", "backend",
            "metodo_sinkhorn", "variante_bary", "valido", "convergio", "tiempo_s", "memoria_mb",
            "iteraciones", "SSIM_vs_fuentes", "PSNR_vs_fuentes", "SSIM_max_vs_fuente",
            "SSIM_vs_euclid", "PSNR_vs_euclid", "SSIM_euclid_vs_fuentes", "PSNR_euclid_vs_fuentes",
            "delta_SSIM_vs_euclid_ref", "delta_PSNR_vs_euclid_ref", "BRISQUE_generada",
            "BRISQUE_euclid", "BRISQUE_fuentes", "nitidez_generada", "nitidez_euclid",
            "nitidez_fuentes", "nitidez_rel", "error_nitidez_rel", "frac_saturada", "escala_usada")}
        ids = str(fila["imagenes_usadas"]).split(";")
        registro.update(
            vista=vista, resolucion=res, par_id=f"{vista}_{res}_{par_id:03d}",
            img_a=ids[0], img_b=ids[1], peso_a=pesos_txt.split("/")[0], peso_b=pesos_txt.split("/")[1],
            banderas_auto=banderas_txt, prioridad=prioridad,
            estructura_costillas="", silueta_cardiaca="", diafragma="", artefactos="",
            radiografia_plausible="", supera_euclidiano_visual="", revisado_por="",
            fecha_revision="", comentarios="", figura=str(ruta_figura.relative_to(salida)))
        filas.append(registro)

    lamina_contacto(imagenes_bary, rutas_figuras, dir_contactos / "baricentros.png",
                    f"{vista} {res}×{res} · baricentros (30 pares)")
    lamina_contacto(imagenes_euc, rutas_figuras, dir_contactos / "euclidianos.png",
                    f"{vista} {res}×{res} · promedios euclidianos (30 pares)")

    ok = df[df["estado"] == "ok"]
    return dict(
        vista=vista, resolucion=res, corrida=nombre, origen_config=origen_cfg,
        n_pares=len(df), n_ok=len(ok),
        SSIM_vs_fuentes=float(ok["SSIM_vs_fuentes"].mean()),
        delta_SSIM_vs_euclid_ref=float(ok["delta_SSIM_vs_euclid_ref"].mean()),
        delta_PSNR_vs_euclid_ref=float(ok["delta_PSNR_vs_euclid_ref"].mean()),
        nitidez_rel=float(ok["nitidez_rel"].mean()),
        SSIM_max_vs_fuente=float(ok["SSIM_max_vs_fuente"].mean()),
        tiempo_s=float(ok["tiempo_s"].mean()),
        config=cfg,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", default=RAIZ / "results" / "inspeccion_visual")
    ap.add_argument("--n-por-clase", type=int, default=10, help="Pares por clase (def. 10 → 30 por vista/resolución).")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--backend", choices=["auto", "cpu", "gpu"], default="auto")
    ap.add_argument("--solo-vista", choices=["AP", "PA"])
    ap.add_argument("--solo-res", type=int, choices=[64, 224])
    args = ap.parse_args()

    salida = Path(args.salida).resolve()
    salida.mkdir(parents=True, exist_ok=True)
    mods = pg.cargar_modulos(Pgrid)
    elegidas = [c for c in CONFIGS
                if (args.solo_vista is None or c[1] == args.solo_vista)
                and (args.solo_res is None or c[2] == args.solo_res)]
    if not elegidas:
        raise SystemExit("No hay combinaciones vista/resolución que cumplan los filtros.")

    filas: list[dict] = []
    resumenes: list[dict] = []
    inicio = dt.datetime.now()
    for nombre, vista, res in elegidas:
        resumenes.append(procesar_config(nombre, vista, res, args, mods, filas))

    pares = pd.DataFrame(filas)
    pares.to_csv(salida / "pares.csv", index=False, encoding="utf-8-sig")

    res_df = pd.DataFrame([{k: v for k, v in r.items() if k != "config"} for r in resumenes])
    res_df.to_csv(salida / "resumen_configs.csv", index=False, encoding="utf-8-sig")
    manifiesto = dict(
        fecha=dt.datetime.now().isoformat(timespec="seconds"),
        duracion_min=round((dt.datetime.now() - inicio).total_seconds() / 60, 2),
        paso="5 · inspección visual",
        semilla=args.semilla, n_por_clase=args.n_por_clase, backend=args.backend,
        total_pares=len(pares),
        resoluciones=sorted({r["resolucion"] for r in resumenes}),
        vistas=sorted({r["vista"] for r in resumenes}),
        configs=[{k: v for k, v in r.items() if k != "config"} for r in resumenes],
        criterio="Revisión humana: estructuras conservadas, sin artefactos, radiografía plausible "
                 "y mayoría claramente mejor que el promedio euclidiano.",
    )
    (salida / "manifiesto.json").write_text(
        json.dumps(manifiesto, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    lineas = [
        "# Paso 5 · Inspección visual de baricentros",
        "",
        f"Generado: {dt.datetime.now().isoformat(timespec='seconds')} · "
        f"{len(pares)} pares · duración {manifiesto['duracion_min']:.1f} min.",
        "",
        "## Configuración usada",
        "",
        "Cada grupo usa la configuración ganadora de la reevaluación corregida del grid search v3. "
        "Las imágenes de los cuatro paneles son las mismas que alimentaron las métricas.",
        "",
        "- Vista/resolución: " + ", ".join(f"{r['vista']} {r['resolucion']}" for r in resumenes),
        f"- Semilla de pares: {args.semilla}; pares por clase: {args.n_por_clase} (3 clases).",
        "- Pesos: aleatorios en [0.2, 0.8], verificados par a par.",
        "",
        "## Resumen automático",
        "",
        "| Vista | Res | Pares | Estado ok | SSIM vs fuentes | ΔSSIM vs euclid | ΔPSNR vs euclid | Nitidez rel | SSIM máx fuente |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in resumenes:
        lineas.append(
            f"| {r['vista']} | {r['resolucion']} | {r['n_pares']} | {r['n_ok']} | "
            f"{r['SSIM_vs_fuentes']:.4f} | {r['delta_SSIM_vs_euclid_ref']:+.4f} | "
            f"{r['delta_PSNR_vs_euclid_ref']:+.2f} | {r['nitidez_rel']:.3f} | "
            f"{r['SSIM_max_vs_fuente']:.3f} |")
    deltas = [r["delta_SSIM_vs_euclid_ref"] for r in resumenes]
    if all(d < 0 for d in deltas):
        lineas += [
            "",
            "> **Señal de alerta:** el ΔSSIM (baricentro − promedio euclidiano) es negativo en "
            "todas las configuraciones evaluadas. Es decir, el promedio euclidiano es más similar "
            "a las fuentes según SSIM. Eso no prueba que sea mejor clínicamente, pero hace que la "
            "inspección visual sea decisiva. Si el revisor no ve una mayoría de baricentros "
            "claramente superiores y sin artefactos, el plan indica volver al Paso 4.",
            "",
        ]
    elif any(d < 0 for d in deltas):
        lineas += [
            "",
            "> **Señal mixta:** el ΔSSIM es positivo en algunas configuraciones y negativo en "
            "otras. La inspección visual es decisiva: si una mayoría de baricentros no es "
            "claramente superior al euclidiano y está libre de artefactos, el plan indica "
            "volver al Paso 4.",
            "",
        ]
    else:
        lineas += [
            "",
            "> El ΔSSIM (baricentro − promedio euclidiano) es positivo en todas las "
            "configuraciones. Aun así, el criterio de paso es visual y humano: revisar "
            "estructuras, artefactos, plausibilidad y superioridad frente al euclidiano.",
            "",
        ]
    lineas += [
        "",
        "## Cómo revisar",
        "",
        "1. Abrir `contactos/<VISTA>_<RES>/baricentros.png` y `euclidianos.png` para una pasada rápida.",
        "2. Abrir las figuras individuales de `figuras/<VISTA>_<RES>/` (4 paneles: A, B, baricentro, euclidiano).",
        "3. En `pares.csv`, completar las columnas vacías: `estructura_costillas`, `silueta_cardiaca`, "
        "`diafragma`, `artefactos`, `radiografia_plausible`, `supera_euclidiano_visual`, "
        "`revisado_por`, `fecha_revision`, `comentarios`.",
        "4. Ordenar por `prioridad=alta` primero; `banderas_auto` indica copia a fuente, nitidez "
        "fuera de rango, saturación o inferioridad automática frente al euclidiano.",
        "",
        "## Criterio de paso (sección 7 del plan)",
        "",
        "- [ ] Costillas, silueta cardiaca y diafragma conservados en la mayoría.",
        "- [ ] Sin halos, ruido amplificado ni bordes duplicados en la mayoría.",
        "- [ ] La sintética parece una radiografía plausible en la mayoría.",
        "- [ ] La mayoría se ve claramente mejor que el promedio euclidiano.",
        "- [ ] Revisado con el director y, si es posible, con criterio clínico.",
        "",
        "**Estado:** pendiente de revisión humana. Este script no puede marcar el paso como aprobado.",
    ]
    (salida / "INFORME_INSPECCION.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"\nListo: {len(pares)} figuras en {salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
