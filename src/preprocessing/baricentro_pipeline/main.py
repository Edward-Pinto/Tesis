# -*- coding: utf-8 -*-
r"""main.py — Paso 8: baricentro estándar o debiased -> posprocesamiento -> CLAHE común.

Entrada : distribuciones del paso 7 (npy, suma 1). La carpeta --data-dir debe contener SOLO
          imágenes de entrenamiento con neumonía: el filtrado por clase y train/test ya se
          hizo antes, así que todas las imágenes se tratan como una única clase (--clase).
Flujo   : arma grupos aleatorios de N imágenes
          de ESA clase -> baricentro (--variantes-bary) por grupo (imagen nueva) -> mide
          tiempo/memoria/iteraciones/nitidez -> deshace la variante de masa ->
          CLAHE común -> guarda imagen final (PNG o DCM), baricentro crudo (npy),
          results.csv, sinteticas.csv, registro y 30 muestras PNG.

Uso:
    # 1) generar (prueba pequeña)
    python src/preprocessing/baricentro_pipeline/main.py --data-dir data/processed/Final_preprocessed/step_7/invertida/AP/datos \
                   --num-grupos 5 --output-dir data/processed/Final_preprocessed/step_8/baricentro_test_1/invertida/AP

E:\Tesis\src\preprocessing\baricentro_pipeline                   


    # 2) dos resoluciones, pesos aleatorios, salida DICOM
    python main.py --data-dir .../step_7/invertida/AP_224/datos .../step_7/invertida/AP_64/datos \
                   --num-grupos 100 --pesos aleatorios --formato-salida dcm --reg-equivalente

La carpeta de resultados NO se borra: si ya tiene imágenes se aborta salvo --sobrescribir.
Ver --help para todas las opciones.
"""

import argparse
import datetime as dt
import itertools
import json
import platform
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import pandas as pd

import config
from barycenter_pipeline import medir_y_generar_barycenter
from io_utils import (
    cargar_distribucion, crear_grupos_por_clase, leer_registro_masa,
    listar_distribuciones, preparar_carpetas_salida, preparar_lote, slug,
    varianza_laplaciano, varianza_laplaciano_u8,
)
from postproceso import distribucion_a_imagen_final, guardar_imagen, leer_imagen_final


def parsear_argumentos():
    ap = argparse.ArgumentParser(description="Paso 8: baricentro de Wasserstein (estándar o debiased, POT) + posprocesamiento + CLAHE.")
    ap.add_argument("--data-dir", nargs="+", default=config.CARPETAS_DATOS_DEFAULT,
                    help="Carpeta(s) `datos` del paso 7; una por resolución (se infiere de la forma).")
    ap.add_argument("--clase", default=config.CLASE_DEFAULT,
                    help="Etiqueta de las imágenes sintéticas (todas las de --data-dir son de esta clase).")
    ap.add_argument("--num-grupos", type=int, default=config.NUM_GRUPOS_DEFAULT,
                    help="Imágenes nuevas por combinación.")
    ap.add_argument("--tamanos-grupo", type=int, nargs="+", default=config.TAMANOS_GRUPO)
    ap.add_argument("--regs", type=float, nargs="+", default=config.REGULARIZACIONES)
    ap.add_argument("--reg-equivalente", action="store_true",
                    help=f"Escala reg por (res_ref/res)^2 para igualar el desenfoque en píxeles ({config.REG_RESOLUCION_REFERENCIA}).")
    ap.add_argument("--backends", nargs="+", choices=["cpu", "gpu"], default=config.BACKENDS)
    ap.add_argument("--metodos", nargs="+", choices=["sinkhorn", "sinkhorn_log"], default=config.METODOS_SINKHORN)
    ap.add_argument("--variantes-bary", nargs="+", choices=config.VARIANTES_BARY,
                    default=config.VARIANTES_BARY,
                    help="Formulación: debiased (histórica) y/o estandar (POT convolutional_barycenter2d).")
    ap.add_argument("--repeticiones", type=int, default=config.REPETICIONES)
    ap.add_argument("--pesos", choices=["uniformes", "aleatorios"], default=config.PESOS_DEFAULT)
    ap.add_argument("--peso-min", type=float, default=config.PESO_MIN_DEFAULT)
    ap.add_argument("--semilla", type=int, default=config.SEMILLA_DEFAULT)
    ap.add_argument("--output-dir", default=config.CARPETA_RESULTADOS_DEFAULT)
    ap.add_argument("--formato-salida", choices=["png", "dcm"], default=config.FORMATO_IMAGEN_SALIDA)
    ap.add_argument("--escala-salida", choices=["suma_pre", "percentil"], default=config.ESCALA_SALIDA_DEFAULT)
    ap.add_argument("--sin-npy", action="store_true", help="No guardar el baricentro crudo (npy).")
    ap.add_argument("--sobrescribir", action="store_true", help="Borra y regenera imágenes y registros previos.")
    ap.add_argument("--n-muestras", type=int, default=config.NUM_MUESTRAS_DEFAULT)
    # Solo si falta registro_masa.json del paso 7 (normalmente se lee de ahí):
    ap.add_argument("--variante", choices=["directa", "invertida", "gamma"], default=None)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--eps", type=float, default=None)
    ap.add_argument("--mlflow", action="store_true")
    return ap.parse_args()


def verificar_gpu(backends):
    """Aborta con mensaje claro si se pide GPU pero no hay CUDA (antes de escribir nada)."""
    if "gpu" not in backends or config.CUDA_AVAILABLE:
        return
    detalle = "PyTorch no está instalado."
    if config.TORCH_AVAILABLE:
        import torch
        detalle = (f"PyTorch {torch.__version__} (CUDA de la compilación: {torch.version.cuda}). "
                   "Si termina en '+cpu' o CUDA es None, es build solo-CPU.")
    raise SystemExit(
        "ERROR: se pidió GPU pero PyTorch no detecta CUDA.\n"
        f"  Detectado: {detalle}\n"
        "  Revisa nvidia-smi / reinstala PyTorch con CUDA, o usa --backends cpu."
    )


def preparar_fuente(carpeta, args):
    """Contexto de una resolución: rutas, parámetros del paso 7, suma_pre y ids (una sola clase)."""
    rutas = listar_distribuciones(carpeta, config.EXTENSION_ENTRADA)
    params, suma_pre = leer_registro_masa(carpeta)
    params = dict(params or {})
    for k, v in (("variante", args.variante), ("gamma", args.gamma), ("eps", args.eps)):
        if v is not None:
            params[k] = v
    if "variante" not in params:
        raise SystemExit(f"No encontré registro_masa.json junto a '{carpeta}'. Indica --variante (y --gamma/--eps).")
    params.setdefault("gamma", 0.7)
    params.setdefault("eps", 1e-4)
    params.setdefault("mascara", "ninguna")
    if args.escala_salida == "suma_pre" and not suma_pre:
        print(f"Aviso: sin registro_masa.csv en '{carpeta}'; se usará escala 'percentil'.")
    res = cargar_distribucion(next(iter(rutas.values()))).shape[0]
    ids_por_clase = {args.clase: sorted(rutas)}
    return dict(carpeta=carpeta, rutas=rutas, params=params, suma_pre=suma_pre,
                resolucion=res, ids_por_clase=ids_por_clase)


def tira_muestra(fila, fuente, args):
    """Tríptico/tira: fuentes (misma cadena posproceso+CLAHE) | baricentro final leído de disco."""
    tiras = []
    for i in fila["ids"][:3]:
        p = cargar_distribucion(fuente["rutas"][i])
        escala = args.escala_salida if i in fuente["suma_pre"] else "percentil"
        _, u8, _ = distribucion_a_imagen_final(p, fuente["suma_pre"].get(i), fuente["params"], escala)
        tiras.append(u8)
    final = leer_imagen_final(Path(fila["archivo_imagen"]))
    h = final.shape[0]
    sep = np.full((h, 4), 255, np.uint8)
    partes = []
    for t in tiras + [final]:
        partes += [t, sep]
    return np.hstack(partes[:-1]), final


def main():
    args = parsear_argumentos()
    backends = args.backends
    verificar_gpu(backends)

    fuentes = [preparar_fuente(d, args) for d in args.data_dir]
    for f in fuentes:
        print(f"Fuente {f['carpeta']}: res={f['resolucion']} variante={f['params']['variante']} "
              f"máscara={f['params']['mascara']} | " + ", ".join(f"{c}={len(v)}" for c, v in f["ids_por_clase"].items()))
    print(f"Backends: {backends} | Métodos: {args.metodos} | Variantes: {args.variantes_bary} | "
          f"reg: {args.regs} | grupos: {args.tamanos_grupo}")

    out = preparar_carpetas_salida(
        args.output_dir, [config.SUBCARPETA_IMAGENES, config.SUBCARPETA_NPY, config.SUBCARPETA_MUESTRAS],
        args.sobrescribir)

    resultados, sinteticas = [], []
    contexto = {}   # archivo_imagen -> fuente (para las muestras)
    for fuente in fuentes:
        res = fuente["resolucion"]
        for tg in args.tamanos_grupo:
            grupos = crear_grupos_por_clase(fuente["ids_por_clase"], tg, args.num_grupos,
                                            args.semilla, args.pesos, args.peso_min)
            if not grupos:
                print(f"Saltando res={res} grp={tg}: no hay imágenes suficientes para formar grupos.")
                continue
            combinaciones = itertools.product(args.regs, backends, args.metodos, args.variantes_bary)
            for reg, backend, metodo, variante_bary in combinaciones:
                reg_ef = reg * (config.REG_RESOLUCION_REFERENCIA / res) ** 2 if args.reg_equivalente else reg
                print(f"\n--- res={res} grp={tg} reg={reg} (efectivo {reg_ef:.5g}) {backend}/{metodo} "
                      f"{variante_bary} -> {len(grupos)} nueva(s) ---")
                for g in grupos:
                    clase, idx, ids, pesos = g["clase"], g["idx"], g["ids"], g["pesos"]
                    try:
                        lote = preparar_lote([fuente["rutas"][i] for i in ids])
                    except Exception as e:
                        print(f"  Error preparando {clase} g{idx}: {e}")
                        continue

                    nombre = (f"bary_{slug(clase)}_res{res}_grp{tg}_reg{reg:g}_{backend}_{metodo}"
                              f"_{variante_bary}_g{idx:04d}").replace(".", "p")
                    base = dict(
                        resolucion=res, tamano_grupo=tg, reg=reg, reg_efectivo=round(reg_ef, 6),
                        backend=backend, metodo_sinkhorn=metodo, variante_bary=variante_bary, clase=clase,
                        grupo_idx=idx,
                        imagenes_usadas=";".join(ids), pesos=";".join(f"{w:.4f}" for w in pesos),
                        variante=fuente["params"]["variante"], mascara=fuente["params"]["mascara"],
                    )

                    bary_final, estado = None, "ok"
                    for rep in range(args.repeticiones):
                        try:
                            bary, tiempo, memoria, iteraciones = medir_y_generar_barycenter(
                                lote, reg_ef, backend, metodo=metodo, pesos=np.asarray(pesos),
                                variante=variante_bary)
                        except Exception as e:
                            print(f"  Error en {clase} g{idx} rep {rep + 1}: {e}")
                            estado = f"ERROR: {e!r}"
                            continue
                        bary_final = bary
                        valido = bool(np.isfinite(bary).all() and bary.sum() > 0)
                        convergio = iteraciones is not None and iteraciones < config.NUM_ITER_MAX - 1
                        nitidez = varianza_laplaciano(bary) if valido else float("nan")
                        print(f"  {clase[:12]:12s} g{idx:04d} rep {rep + 1}/{args.repeticiones}: "
                              f"{tiempo:.3f}s, {memoria:.1f}MB, {iteraciones} it, nitidez={nitidez:.2f}"
                              + ("" if convergio else "  [NO CONVERGIÓ]") + ("" if valido else "  [INVÁLIDO]"))
                        resultados.append({**base, "repeticion": rep + 1, "tiempo_s": round(tiempo, 4),
                                           "memoria_mb": round(memoria, 2), "iteraciones": iteraciones,
                                           "convergio": convergio, "valido": valido,
                                           "suma_bary": float(bary.sum()) if np.isfinite(bary).all() else float("nan"),
                                           "nitidez_laplaciano": round(nitidez, 4),
                                           "archivo_generado": nombre})
                    if bary_final is None or not (np.isfinite(bary_final).all() and bary_final.sum() > 0):
                        continue

                    # --- posprocesamiento + CLAHE + guardado ---
                    try:
                        p = bary_final / bary_final.sum()
                        sp = [fuente["suma_pre"].get(i) for i in ids]
                        suma_pre_g = float(np.dot(pesos, sp)) if all(s is not None for s in sp) else None
                        escala = args.escala_salida if suma_pre_g is not None else "percentil"
                        x, u8, frac_sat = distribucion_a_imagen_final(p, suma_pre_g, fuente["params"], escala)
                        sid = f"{nombre}"
                        coment = (f"Sintetica: baricentro Wasserstein {variante_bary}. clase={clase}; "
                                  f"fuentes={';'.join(ids)}; pesos={base['pesos']}; reg={reg_ef:.5g}; "
                                  f"variante_masa={base['variante']}")
                        ruta_img = guardar_imagen(u8, out / config.SUBCARPETA_IMAGENES / slug(clase) / nombre,
                                                  args.formato_salida, sid, coment)
                        ruta_npy = ""
                        if not args.sin_npy:
                            rn = out / config.SUBCARPETA_NPY / slug(clase) / f"{nombre}.npy"
                            rn.parent.mkdir(parents=True, exist_ok=True)
                            np.save(rn, p.astype(np.float32))
                            ruta_npy = str(rn)
                    except Exception as e:
                        print(f"  Error guardando {clase} g{idx}: {e}")
                        continue
                    for r in resultados[-args.repeticiones:]:
                        if r["archivo_generado"] == nombre:
                            r["frac_saturada"] = round(frac_sat, 5)
                            r["escala_usada"] = escala
                            r["nitidez_final"] = round(varianza_laplaciano_u8(u8), 3)
                    fila = {**base, "id_sintetico": nombre, "ids": ids, "archivo_imagen": str(ruta_img),
                            "archivo_npy": ruta_npy, "escala_usada": escala, "frac_saturada": round(frac_sat, 5)}
                    sinteticas.append(fila)
                    contexto[str(ruta_img)] = fuente

    if not resultados:
        raise SystemExit("\nSin resultados. Revisa los errores de arriba.")

    # --- CSV ---
    df_res = pd.DataFrame(resultados)
    df_res.to_csv(out / config.NOMBRE_CSV, index=False)
    df_sin = pd.DataFrame([{k: (";".join(v) if k == "ids" else v) for k, v in s.items()} for s in sinteticas])
    df_sin = df_sin.rename(columns={"ids": "imagenes_fuente"})
    df_sin.to_csv(out / config.NOMBRE_CSV_SINTETICAS, index=False)
    print(f"\nListo. {len(df_res)} filas en '{out / config.NOMBRE_CSV}' y {len(df_sin)} imágenes en "
          f"'{out / config.NOMBRE_CSV_SINTETICAS}'.")

    # --- muestras PNG ---
    muestras = []
    if sinteticas:
        rng = random.Random(args.semilla)
        elegidas = rng.sample(sinteticas, min(args.n_muestras, len(sinteticas)))
        finales = []
        for fila in elegidas:
            try:
                tira, final = tira_muestra(fila, contexto[fila["archivo_imagen"]], args)
            except Exception as e:
                print(f"  Muestra omitida ({fila['id_sintetico']}): {e}")
                continue
            ruta_t = out / config.SUBCARPETA_MUESTRAS / f"{fila['id_sintetico']}.png"
            cv2.imwrite(str(ruta_t), tira)
            muestras.append(dict(id=fila["id_sintetico"], clase=fila["clase"], pesos=fila["pesos"],
                                 archivo_png=f"{config.SUBCARPETA_MUESTRAS}/{fila['id_sintetico']}.png"))
            finales.append((fila, final))
        _montaje(finales, out / "montaje_muestra.png")

    # --- registro ---
    ok = df_res[df_res["valido"]]
    resumen = dict(
        n_imagenes_generadas=len(df_sin), n_filas_costo=len(df_res),
        n_no_validas=int((~df_res["valido"]).sum()),
        n_no_convergio=int((~df_res["convergio"]).sum()),
        por_clase={k: int(v) for k, v in df_sin["clase"].value_counts().items()},
        tiempo_s_medio=float(ok["tiempo_s"].mean()) if len(ok) else 0.0,
        iteraciones_medias=float(ok["iteraciones"].mean()) if len(ok) else 0.0,
        memoria_mb_media=float(ok["memoria_mb"].mean()) if len(ok) else 0.0,
        frac_saturada_media=float(df_sin["frac_saturada"].mean()) if len(df_sin) else 0.0,
    )
    meta = dict(
        fecha=dt.datetime.now().isoformat(timespec="seconds"),
        parametros={**{k: v for k, v in vars(args).items()}, "clahe_clip": config.CLAHE_CLIP,
                    "clahe_grid": config.CLAHE_GRID, "stop_thr": config.STOP_THR,
                    "num_iter_max": config.NUM_ITER_MAX},
        fuentes=[dict(carpeta=f["carpeta"], resolucion=f["resolucion"], paso7=f["params"]) for f in fuentes],
        versiones=dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                       pandas=pd.__version__, pot=__import__("ot").__version__),
        resumen=resumen, ids_muestra=[m["id"] for m in muestras],
    )
    (out / "registro_generacion.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                                                  encoding="utf-8")
    _escribir_md(out / "registro_generacion.md", meta, muestras)
    print("Resumen:", json.dumps(resumen, indent=2, ensure_ascii=False))

    if args.mlflow:
        import mlflow
        mlflow.set_experiment("baricentros_wasserstein")
        with mlflow.start_run():
            mlflow.log_params({k: str(v)[:250] for k, v in meta["parametros"].items()})
            mlflow.log_metrics({k: v for k, v in resumen.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(out / config.NOMBRE_CSV))
            mlflow.log_artifact(str(out / config.NOMBRE_CSV_SINTETICAS))
            mlflow.log_artifact(str(out / "registro_generacion.json"))


def _montaje(finales, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not finales:
        return
    ncols = 6
    nrows = int(np.ceil(len(finales) / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.8 * nrows), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, (fila, img) in zip(ax.ravel(), finales):
        a.imshow(img, cmap="gray", vmin=0, vmax=255)
        a.set_title(f"{fila['clase'][:14]}\nres{fila['resolucion']} g{fila['grupo_idx']}", fontsize=7)
    fig.suptitle(f"Muestra de {len(finales)} imágenes sintéticas finales (leídas desde disco)", fontsize=10)
    plt.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def _escribir_md(ruta, meta, muestras):
    r, p = meta["resumen"], meta["parametros"]
    L = ["# Registro del paso 8: baricentros de Wasserstein", "",
         f"- **Fecha:** {meta['fecha']}",
         f"- **Clase:** `{p['clase']}` | **Pesos:** {p['pesos']} (mín {p['peso_min']})",
         f"- **reg:** {p['regs']} (equivalente entre resoluciones: {p['reg_equivalente']}) | **Métodos:** {p['metodos']} | "
         f"**Variantes del baricentro:** {p['variantes_bary']} | **Backends:** {p['backends']}",
         f"- **Tamaños de grupo:** {p['tamanos_grupo']} | **Grupos por combinación:** {p['num_grupos']} | **Semilla:** {p['semilla']}",
         f"- **Escala de salida:** `{p['escala_salida']}` | **CLAHE:** clip {p['clahe_clip']}, grid {p['clahe_grid']}",
         f"- **Formato de salida:** `{p['formato_salida']}`", ""]
    for f in meta["fuentes"]:
        L.append(f"- Fuente `{f['carpeta']}`: res {f['resolucion']}, variante `{f['paso7']['variante']}`, "
                 f"máscara `{f['paso7']['mascara']}`, eps {f['paso7']['eps']}")
    L += ["", "## Resumen", "", "| Métrica | Valor |", "|---|---|"]
    L += [f"| Imágenes generadas | {r['n_imagenes_generadas']} |", f"| Filas de costo | {r['n_filas_costo']} |",
          f"| No válidas (NaN/ceros) | {r['n_no_validas']} |", f"| No convergió | {r['n_no_convergio']} |",
          f"| Tiempo medio (s) | {r['tiempo_s_medio']:.3f} |", f"| Iteraciones medias | {r['iteraciones_medias']:.0f} |",
          f"| Memoria pico media (MB) | {r['memoria_mb_media']:.1f} |",
          f"| Fracción saturada media (>1 antes de acotar) | {r['frac_saturada_media']:.4f} |", ""]
    L += ["### Por clase", "", "| Clase | Imágenes |", "|---|---|"] + [f"| {k} | {v} |" for k, v in r["por_clase"].items()]
    L += ["", "## Entorno", "", "| Componente | Versión |", "|---|---|"] + [f"| {k} | {v} |" for k, v in meta["versiones"].items()]
    L += ["", "## Muestra", "", "![Montaje](montaje_muestra.png)", "",
          "Cada PNG de `muestras_png/` muestra: fuentes (con la misma cadena posproceso+CLAHE) | baricentro final.", "",
          "| ID | Clase | Pesos | PNG |", "|---|---|---|---|"]
    L += [f"| {m['id']} | {m['clase']} | {m['pesos']} | [{m['archivo_png']}]({m['archivo_png']}) |" for m in muestras]
    ruta.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()