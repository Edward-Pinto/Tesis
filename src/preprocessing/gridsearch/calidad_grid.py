# -*- coding: utf-8 -*-
"""calidad_grid.py — Paso 8 dentro del grid search: baricentros + métricas de calidad.

Dos funciones separadas (por eso el paso 8 se divide en 8a y 8b):

  generar_baricentros()   8a. Calcula los baricentros (estándar o debiased) de los pares fijos (CARO) y los guarda
                          en .npy junto con el costo (tiempo, iteraciones, memoria, convergencia).
                          Se cachea por hash: no se repite al probar otros parámetros de 8b.
  evaluar_posproceso()    8b. Lleva cada baricentro a imagen (masa -> intensidad -> CLAHE) y mide
                          calidad (BARATO).

Referencia de comparación = las imágenes FUENTE llevadas por LA MISMA cadena (paso 7 -> masa a
intensidad -> CLAHE), igual que hace main.py en sus muestras. No se compara contra los DICOM
originales del step_1 (como hace evaluar_calidad_baricentro.py) porque el recorte del paso 2
cambia la geometría y esa comparación perdería sentido al variar los parámetros del recorte.

Métricas por par (una fila por baricentro):
    PSNR / SSIM de la imagen generada contra cada fuente (se promedian) y contra el promedio
    euclidiano de las fuentes (la línea base que el baricentro debe superar, misma cadena).
    BRISQUE de la generada, del promedio euclidiano y de las fuentes (sin referencia; menor = mejor).
    Nitidez (varianza del Laplaciano del uint8 final) y su razón respecto a las fuentes.
"""

from __future__ import annotations

import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

try:
    import metricas_extra as me
except ImportError:                                   # importado desde otra carpeta
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import metricas_extra as me

# Columnas numéricas de cada fila de par (se promedian en el resumen de la iteración)
COLS_METRICAS = [
    "SSIM_vs_fuentes", "PSNR_vs_fuentes", "SSIM_max_vs_fuente", "SSIM_vs_euclid", "PSNR_vs_euclid",
    "SSIM_euclid_vs_fuentes", "PSNR_euclid_vs_fuentes",
    "delta_SSIM_vs_euclid_ref", "delta_PSNR_vs_euclid_ref",
    "BRISQUE_generada", "BRISQUE_euclid", "BRISQUE_fuentes", "delta_BRISQUE_vs_euclid",
    "nitidez_generada", "nitidez_euclid", "nitidez_fuentes", "nitidez_rel", "error_nitidez_rel",
    "densidad_generada", "densidad_euclid", "dens_ref", "dens_rel_generada", "dens_rel_euclid",
    "delta_dens_rel_vs_euclid", "error_dens_rel",
    "frac_saturada",
]
COLS_COSTO = ["tiempo_s", "memoria_mb", "iteraciones"]
COLS_STD = ["SSIM_vs_fuentes", "PSNR_vs_fuentes", "BRISQUE_generada", "error_nitidez_rel", "error_dens_rel"]


# ----------------------------------------------------------------------------
# BRISQUE (opcional)
# ----------------------------------------------------------------------------
_BRISQUE = {"fn": None, "intentado": False}


def _cargar_brisque():
    if _BRISQUE["intentado"]:
        return _BRISQUE["fn"]
    _BRISQUE["intentado"] = True
    try:
        import piq
        import torch

        def f(u8: np.ndarray) -> float:
            t = torch.from_numpy(u8.astype(np.float32) / 255.0)[None, None].repeat(1, 3, 1, 1)
            return float(piq.brisque(t, data_range=1.0, reduction="none").item())

        _BRISQUE["fn"] = f
    except ImportError:
        print("[aviso] piq/torch no disponibles: BRISQUE se omite (instala con `pip install piq`). "
              "Se renormalizan los pesos del puntaje sin esa métrica.")
    return _BRISQUE["fn"]


def brisque(u8: np.ndarray, activo: bool) -> float:
    fn = _cargar_brisque() if activo else None
    if fn is None:
        return float("nan")
    try:
        return fn(u8)
    except Exception:                                  # noqa: BLE001  (imagen degenerada)
        return float("nan")


def _psnr(ref: np.ndarray, img: np.ndarray) -> float:
    return float(min(peak_signal_noise_ratio(ref, img, data_range=1.0), 100.0))


def _ssim(ref: np.ndarray, img: np.ndarray) -> float:
    win = max(3, min(7, min(img.shape) // 2 * 2 - 1))
    return float(structural_similarity(ref, img, data_range=1.0, win_size=win))


# ----------------------------------------------------------------------------
# Paso 8a: baricentros (cacheados)
# ----------------------------------------------------------------------------
def _crear_grupos_por_edad(ids_por_edad: dict[str, list[str]], tamano_grupo: int, num_grupos: int,
                           semilla, modo_pesos: str, peso_min: float, ctx) -> list[dict]:
    """Pares de la MISMA clase y del MISMO rango de edad (vista ya separada en la muestra).

    Reparte los `num_grupos` de forma round-robin entre los rangos con al menos
    `tamano_grupo` imágenes, de modo que ningún rango quede fuera. Determinista por
    (semilla, tamaño de grupo).
    """
    bins = sorted(b for b, ids in ids_por_edad.items() if len(ids) >= tamano_grupo)
    if not bins:
        return []
    rng = random.Random(f"{semilla}|edad|{tamano_grupo}")
    colas = {}
    for b in bins:
        pool = list(ids_por_edad[b])
        rng.shuffle(pool)
        colas[b] = pool

    grupos, idx, i = [], 0, 0
    while len(grupos) < num_grupos:
        b = bins[i % len(bins)]
        i += 1
        cola = colas[b]
        if len(cola) < tamano_grupo:                 # se repite la celda cuando se agota
            pool = list(ids_por_edad[b])
            rng.shuffle(pool)
            cola[:] = pool
        ids = [cola.pop() for _ in range(tamano_grupo)]
        grupos.append(dict(clase="Lung Opacity", grupo_edad=b, idx=idx, ids=ids,
                           pesos=ctx.mods.io.generar_pesos(tamano_grupo, modo_pesos, peso_min, rng)))
        idx += 1
    return grupos


def armar_grupos(p8a: dict, ctx) -> list[dict]:
    """Pares fijos: mismos grupos en todas las iteraciones.

    Si `ctx.ids_por_edad` existe, los pares se forman dentro del mismo rango de edad
    (requisito del manifiesto de pares) y la vista ya viene separada por la muestra.
    """
    ids_por_edad = getattr(ctx, "ids_por_edad", None)
    modo_pesos = p8a.get("pesos", "aleatorios")
    peso_min = float(p8a.get("peso_min", 0.2))
    if ids_por_edad:
        return _crear_grupos_por_edad(ids_por_edad, int(p8a["tamano_grupo"]), ctx.num_grupos_eval,
                                      ctx.semilla, modo_pesos, peso_min, ctx)
    ids_por_clase = getattr(ctx, "ids_por_clase", None)
    if not ids_por_clase:
        ids_por_clase = {getattr(ctx, "clase", "neumonia"): list(ctx.ids_muestra)}
    return ctx.mods.io.crear_grupos_por_clase(
        ids_por_clase, int(p8a["tamano_grupo"]), ctx.num_grupos_eval,
        ctx.semilla, modo_pesos, peso_min)


def generar_baricentros(nodo7: Path, grupos: list[dict], p8a: dict, ctx, destino: Path) -> pd.DataFrame:
    """Calcula (o recupera de caché) los baricentros. Devuelve una fila de costo por grupo."""
    destino = Path(destino)
    if (destino / "_OK").exists():
        costos = pd.read_csv(destino / "costos.csv", dtype={"imagenes_usadas": str, "pesos": str})
        # Cachés generadas antes de la corrección del índice de grupos tienen `grupo_idx`
        # repetido por clase y solo tantos .npy como grupos de UNA clase: se descartan.
        idx_unicos = costos["grupo_idx"].nunique() if "grupo_idx" in costos.columns else 0
        n_py = len(list(destino.glob("g*.npy")))
        if idx_unicos == len(costos) and n_py >= len(costos):
            return costos
        print(f"[aviso] caché incompleta en {destino}: {len(costos)} filas, "
              f"{idx_unicos} índices únicos, {n_py} .npy. Se recalcula.")
        shutil.rmtree(destino)
    if destino.exists():
        shutil.rmtree(destino)
    destino.mkdir(parents=True)

    m = ctx.mods
    rutas = m.io.listar_distribuciones(nodo7 / "datos", ".npy")
    res = m.io.cargar_distribucion(next(iter(rutas.values()))).shape[0]
    reg = float(p8a["reg"])
    reg_ef = reg * (ctx.P.REG_RESOLUCION_REFERENCIA / res) ** 2 if p8a["reg_equivalente"] else reg
    variante = p8a.get("variante_bary", "debiased")   # "debiased" (v2/v3) o "estandar"

    # barycenter_pipeline lee estas constantes al llamar: se fijan para esta iteración
    m.bary.NUM_ITER_MAX = int(p8a["num_iter_max"])
    m.bary.STOP_THR = float(p8a["stop_thr"])
    m.bary.STAB_THR = p8a["stab_thr"]

    filas = []
    for g in grupos:
        fila = dict(grupo_idx=g["idx"], clase=g.get("clase", ""), grupo_edad=g.get("grupo_edad", ""),
                    imagenes_usadas=";".join(g["ids"]),
                    pesos=";".join(f"{w:.4f}" for w in g["pesos"]), resolucion=res, reg=reg,
                    reg_efectivo=round(reg_ef, 6), backend=ctx.backend, metodo_sinkhorn=p8a["metodo"],
                    variante_bary=variante, valido=False, convergio=False, estado="ok")
        faltan = [i for i in g["ids"] if i not in rutas]
        if faltan:
            fila["estado"] = f"falta_imagen: {','.join(i[:8] for i in faltan)}"
            filas.append(fila)
            continue
        try:
            lote = m.io.preparar_lote([rutas[i] for i in g["ids"]])
            bary, t, mem, it = m.bary.medir_y_generar_barycenter(
                lote, reg_ef, ctx.backend, metodo=p8a["metodo"], pesos=np.asarray(g["pesos"]),
                variante=variante)
        except Exception as e:                         # noqa: BLE001
            fila["estado"] = f"ERROR_baricentro: {type(e).__name__}: {e}"[:300]
            filas.append(fila)
            continue
        valido = bool(np.isfinite(bary).all() and bary.sum() > 0)
        fila.update(tiempo_s=round(t, 4), memoria_mb=round(mem, 2), iteraciones=it, valido=valido,
                    convergio=bool(it is not None and it < int(p8a["num_iter_max"]) - 1))
        if valido:
            np.save(destino / f"g{g['idx']:04d}.npy", (bary / bary.sum()).astype(np.float32))
        else:
            fila["estado"] = "baricentro_invalido"
        filas.append(fila)

    df = pd.DataFrame(filas)
    df.to_csv(destino / "costos.csv", index=False)
    (destino / "_OK").write_text("ok", encoding="utf-8")
    return df


# ----------------------------------------------------------------------------
# Paso 8b: posproceso + CLAHE + métricas
# ----------------------------------------------------------------------------
def evaluar_posproceso(nodo7: Path, dir8a: Path, costos: pd.DataFrame, p8b: dict, ctx,
                       dir_imagenes: Path | None = None) -> pd.DataFrame:
    """Una fila por par con métricas. Si el par no se pudo calcular, la fila lleva el estado.

    Si se pasa `dir_imagenes`, guarda las imágenes finales (fuente A/B, baricentro y
    promedio euclidiano) en PNG para la inspección visual. Son exactamente las mismas
    imágenes que entran al cálculo de métricas.
    """
    m = ctx.mods
    m.bary_cfg.PERCENTIL_ESCALA = float(p8b["percentil_escala"])     # lo lee postproceso al llamar
    clip, grid = float(p8b["clahe_clip"]), int(p8b["clahe_grid"])
    params7, suma_pre = m.io.leer_registro_masa(nodo7 / "datos")
    if params7 is None:
        raise RuntimeError(f"No hay registro_masa.json junto a {nodo7 / 'datos'}")
    rutas = m.io.listar_distribuciones(nodo7 / "datos", ".npy")

    cache_fuentes: dict[tuple, np.ndarray] = {}
    mascara_cache: dict[tuple, np.ndarray] = {}
    detector = dict(sigma=me.SIGMA_DEFECTO, k_alto=me.K_ALTO_DEFECTO, k_bajo=me.K_BAJO_DEFECTO)
    dir_imagenes = Path(dir_imagenes) if dir_imagenes is not None else None
    if dir_imagenes is not None:
        dir_imagenes.mkdir(parents=True, exist_ok=True)

    def fuente_u8(i: str, escala: str):
        clave = (i, escala)
        if clave not in cache_fuentes:
            p = m.io.cargar_distribucion(rutas[i])
            x, _ = m.post.masa_a_intensidad(p, suma_pre.get(i), params7, escala if suma_pre.get(i) is not None else "percentil")
            cache_fuentes[clave] = m.post.clahe_comun(x, clip, grid)
            if dir_imagenes is not None:
                m.post.guardar_png(cache_fuentes[clave], dir_imagenes / f"fuente_{m.io.slug(i)}.png")
        return cache_fuentes[clave]

    filas = []
    for _, c in costos.iterrows():
        fila = c.to_dict()
        npy = Path(dir8a) / f"g{int(c['grupo_idx']):04d}.npy"
        if not (bool(c["valido"]) and npy.exists()):
            fila["estado"] = c["estado"] if c["estado"] != "ok" else "sin_baricentro"
            filas.append(fila)
            continue
        ids = str(c["imagenes_usadas"]).split(";")
        pesos = np.array([float(w) for w in str(c["pesos"]).split(";")])
        pesos = pesos / pesos.sum()

        sp = [suma_pre.get(i) for i in ids]
        suma_g = float(np.dot(pesos, sp)) if all(s is not None for s in sp) else None
        escala = p8b["escala_salida"] if suma_g is not None else "percentil"

        p_gen = np.load(npy).astype(np.float64)
        p_gen /= p_gen.sum()
        p_euc = np.tensordot(pesos, np.stack([m.io.cargar_distribucion(rutas[i]) for i in ids]), axes=1)
        x_gen, frac_sat = m.post.masa_a_intensidad(p_gen, suma_g, params7, escala)
        x_euc, _ = m.post.masa_a_intensidad(p_euc, suma_g, params7, escala)
        u_gen, u_euc = m.post.clahe_comun(x_gen, clip, grid), m.post.clahe_comun(x_euc, clip, grid)
        if dir_imagenes is not None:
            sufijo = f"g{int(c['grupo_idx']):04d}"
            m.post.guardar_png(u_gen, dir_imagenes / f"baricentro_{sufijo}.png")
            m.post.guardar_png(u_euc, dir_imagenes / f"euclidiano_{sufijo}.png")
        u_src = [fuente_u8(i, p8b["escala_salida"]) for i in ids]

        g01, e01 = u_gen / 255.0, u_euc / 255.0
        s01 = [u / 255.0 for u in u_src]
        ssim_f = [_ssim(s, g01) for s in s01]
        psnr_f = [_psnr(s, g01) for s in s01]
        ssim_ef = [_ssim(s, e01) for s in s01]
        psnr_ef = [_psnr(s, e01) for s in s01]
        b_gen = brisque(u_gen, ctx.usar_brisque)
        b_euc = brisque(u_euc, ctx.usar_brisque)
        b_src = float(np.nanmean([brisque(u, ctx.usar_brisque) for u in u_src])) if ctx.usar_brisque else float("nan")
        n_gen, n_euc = m.io.varianza_laplaciano_u8(u_gen), m.io.varianza_laplaciano_u8(u_euc)
        n_src = float(np.mean([m.io.varianza_laplaciano_u8(u) for u in u_src]))
        rel = n_gen / n_src if n_src > 0 else float("nan")

        # Densidad de bordes relativa (misma máscara y detector para baricentro y euclidiano).
        # dens_rel ~ 1: una sola anatomía; > 1: contornos duplicados; < 1: demasiado suave.
        try:
            if u_gen.shape not in mascara_cache:
                mascara_cache[u_gen.shape] = me.mascara_toracica(u_gen.shape)
            mascara = mascara_cache[u_gen.shape]
            r_gen = me.densidad_bordes_relativa(u_gen, u_src, pesos=pesos, mascara=mascara, **detector)
            r_euc = me.densidad_bordes_relativa(u_euc, u_src, pesos=pesos, mascara=mascara, **detector)
            dens = dict(densidad_generada=r_gen["dens_sintetica"], densidad_euclid=r_euc["dens_sintetica"],
                        dens_ref=r_gen["dens_ref"], dens_rel_generada=r_gen["dens_rel"],
                        dens_rel_euclid=r_euc["dens_rel"],
                        delta_dens_rel_vs_euclid=r_euc["dens_rel"] - r_gen["dens_rel"],
                        error_dens_rel=abs(r_gen["dens_rel"] - 1.0))
        except Exception:                                  # noqa: BLE001  (par degenerado)
            dens = dict(densidad_generada=float("nan"), densidad_euclid=float("nan"),
                        dens_ref=float("nan"), dens_rel_generada=float("nan"),
                        dens_rel_euclid=float("nan"), delta_dens_rel_vs_euclid=float("nan"),
                        error_dens_rel=float("nan"))

        nit_min = getattr(ctx.P, "NITIDEZ_REL_MIN", 0.7)
        nit_max = getattr(ctx.P, "NITIDEZ_REL_MAX", 1.5)
        max_ssim_fuente = getattr(ctx.P, "MAX_SSIM_VS_FUENTE", 0.95)
        ssim_max_fuente = float(np.max(ssim_f))
        estado = "ok"
        if rel <= 0 or not np.isfinite(rel):
            estado = "nitidez_invalida"
        elif rel < nit_min or rel > nit_max:
            estado = "nitidez_fuera_rango"
        if ssim_max_fuente >= max_ssim_fuente:
            estado = "copia_fuente"

        fila.update(
            SSIM_vs_fuentes=float(np.mean(ssim_f)), PSNR_vs_fuentes=float(np.mean(psnr_f)),
            SSIM_max_vs_fuente=ssim_max_fuente,
            SSIM_vs_euclid=_ssim(e01, g01), PSNR_vs_euclid=_psnr(e01, g01),
            SSIM_euclid_vs_fuentes=float(np.mean(ssim_ef)), PSNR_euclid_vs_fuentes=float(np.mean(psnr_ef)),
            delta_SSIM_vs_euclid_ref=float(np.mean(ssim_f) - np.mean(ssim_ef)),
            delta_PSNR_vs_euclid_ref=float(np.mean(psnr_f) - np.mean(psnr_ef)),
            BRISQUE_generada=b_gen, BRISQUE_euclid=b_euc, BRISQUE_fuentes=b_src,
            delta_BRISQUE_vs_euclid=b_gen - b_euc,
            nitidez_generada=n_gen, nitidez_euclid=n_euc, nitidez_fuentes=n_src, nitidez_rel=rel,
            error_nitidez_rel=min(abs(rel - 1.0), 1.0) if rel and rel > 0 else float("nan"),
            frac_saturada=round(frac_sat, 5), escala_usada=escala, estado=estado, **dens)
        filas.append(fila)
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# Resumen por iteración y puntaje entre iteraciones
# ----------------------------------------------------------------------------
def resumir(df: pd.DataFrame, n_esperados: int) -> dict:
    """Promedia las métricas de los pares evaluados con éxito."""
    ok = df[df["estado"] == "ok"] if "estado" in df.columns else df.iloc[0:0]
    r = dict(n_pares_esperados=n_esperados, n_pares_eval=len(ok),
             cobertura_pares=len(ok) / n_esperados if n_esperados else 0.0,
             tasa_valido=float(df["valido"].astype(bool).mean()) if "valido" in df.columns and len(df) else 0.0,
             tasa_convergio=float(df["convergio"].astype(bool).mean()) if "convergio" in df.columns and len(df) else 0.0)
    for c in COLS_COSTO + COLS_METRICAS:
        r[c] = float(ok[c].mean()) if c in ok.columns and len(ok) else float("nan")
    for c in COLS_STD:
        r[f"{c}_std"] = float(ok[c].std(ddof=0)) if c in ok.columns and len(ok) else float("nan")
    return r


def resumir_por_clase(df: pd.DataFrame) -> pd.DataFrame:
    """Resumen por clase (si la columna `clase` existe)."""
    if "clase" not in df.columns or df["clase"].dropna().eq("").all():
        return pd.DataFrame()
    filas = []
    for clase, sub in df.groupby("clase"):
        ok = sub[sub["estado"] == "ok"] if "estado" in sub.columns else sub.iloc[0:0]
        fila = {"clase": clase, "n_pares": len(sub), "n_pares_eval": len(ok),
                "tasa_valido": float(sub["valido"].astype(bool).mean()) if "valido" in sub.columns and len(sub) else float("nan")}
        for c in COLS_COSTO + COLS_METRICAS:
            fila[c] = float(ok[c].mean()) if c in ok.columns and len(ok) else float("nan")
        filas.append(fila)
    return pd.DataFrame(filas)


def puntuar(res: pd.DataFrame, P) -> pd.DataFrame:
    """Añade `cumple`, `score` (0-1) y `ranking` a un DataFrame con una fila por iteración.

    Cada métrica se normaliza min-max SOLO entre las iteraciones que cumplen las restricciones.
    Las métricas sin dato (p. ej. BRISQUE sin piq) se omiten y los pesos se renormalizan.
    """
    res = res.copy()
    nit_min = getattr(P, "NITIDEZ_REL_MIN", 0.7)
    nit_max = getattr(P, "NITIDEZ_REL_MAX", 1.5)
    max_ssim_fuente = getattr(P, "MAX_SSIM_VS_FUENTE", 0.95)
    res["cumple"] = ((res["tasa_valido"] >= P.MIN_TASA_VALIDO)
                     & (res["tasa_convergio"] >= P.MIN_TASA_CONVERGENCIA)
                     & (res["cobertura_pares"] >= P.MIN_COBERTURA_PARES)
                     & (res["n_pares_eval"] > 0))
    if "nitidez_rel" in res.columns:
        res["cumple"] &= res["nitidez_rel"].between(nit_min, nit_max) | res["nitidez_rel"].isna()
    if "SSIM_max_vs_fuente" in res.columns:
        res["cumple"] &= (res["SSIM_max_vs_fuente"] < max_ssim_fuente) | res["SSIM_max_vs_fuente"].isna()

    num = pd.Series(0.0, index=res.index)
    den = 0.0
    usadas = []
    for metrica, (signo, peso) in P.METRICAS_SCORE.items():
        if metrica not in res.columns or peso == 0:
            continue
        v = res[metrica].where(res["cumple"])
        if v.notna().sum() == 0:
            continue
        lo, hi = v.min(), v.max()
        tol = getattr(P, "TOL_EMPATE_REL", 1e-3) * max(abs(lo), abs(hi), 1e-12)
        # min-max amplifica diferencias ínfimas: si todo el rango está dentro de la tolerancia es un empate
        norm = pd.Series(0.5, index=res.index) if (hi - lo) <= tol else (v - lo) / (hi - lo)
        if signo < 0:
            norm = 1.0 - norm
        num += peso * norm.fillna(0.0)
        den += peso
        usadas.append(metrica)
    score = (num / den) if den > 0 else pd.Series(float("nan"), index=res.index)
    res["score"] = score.round(6)
    res.loc[~res["cumple"], "score"] = float("nan")
    res.attrs["metricas_usadas"] = usadas
    res.attrs["restricciones"] = {
        "nitidez_rel": [nit_min, nit_max],
        "SSIM_max_vs_fuente_lt": max_ssim_fuente,
    }
    # empate de puntaje -> gana la iteración que se evaluó antes (la más cercana al valor por defecto)
    orden = res.sort_values(["score", "iter_id"], ascending=[False, True], na_position="last").index
    res["ranking"] = pd.Series(range(1, len(orden) + 1), index=orden)
    return res
