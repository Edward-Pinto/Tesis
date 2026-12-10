#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Paso 6 del plan: ``data/processed/manifiesto_pares_v4.csv``.

Reglas del paso 6 (heredadas de v3, se mantienen):
-----------------
1. Solo clase ``Lung Opacity``.
2. Mismo ``vista`` y mismo rango de edad dentro de cada par.
3. Solo ``train`` con ``val_reservada == False``.
4. Pesos en [0.2, 0.8], un par no se repite, niveles anidados por
   ``rango_clase`` (``nivel_n`` y ``rango_max``).
5. Dentro de cada celda (vista x edad) se empareja por vecino mas cercano en
   el espacio de caracteristicas de una red preentrenada. Se usa AlexNet
   (pesos ImageNet, ya cacheados en la maquina) sobre la imagen de intensidad
   final (masa -> intensidad -> CLAHE por vista). La similitud es el coseno
   entre embeddings L2-normalizados.
6. Se agregan ``grupo_edad``, ``similitud_fuentes`` (SSIM entre las fuentes,
   misma definicion que el analisis por terciles del paso 3),
   ``similitud_embedding`` (coseno usado para emparejar) y ``esquema``.

Novedad de v4:
--------------
7. Cada imagen elegible puede aparecer como MAXIMO 1 vez en todo el manifiesto.
   Se forma un matching disjunto (voraz por similitud descendente) por celda
   (vista x edad) sobre todas las imágenes del nivel máximo, y cada par se
   asigna al nivel mas pequeño que contenga a ambas fuentes (según
   ``rango_max``). De este modo los niveles permanecen anidados (N=100 ⊆ N=500
   ⊆ N=1000) pero ninguna imagen se reusa entre pares ni entre niveles.
   El objetivo de cada celda es el máximo de pares disjuntos posibles
   (aprox. floor(n/2)), en vez del n * k de v3.

Además genera el experimento pequeño del plan:
``data/processed/manifiesto_experimento_similitud_vs_azar_v4.csv`` con 30 pares
por similitud y 30 al azar, emparejados por celda y por pesos, usando imagenes
que no se consumieron en el manifiesto principal (cada imagen max 1 vez).

El manifiesto v2 y v3 NO se tocan.

Uso
---
    python src/preprocessing/generar_manifiesto_pares_v4.py
    python src/preprocessing/generar_manifiesto_pares_v4.py --recalcular-embeddings
    python src/preprocessing/generar_manifiesto_pares_v4.py --esquema azar
    python src/preprocessing/generar_manifiesto_pares_v4.py --sin-experimento
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "preprocessing" / "baricentro_pipeline"))

import config  # noqa: E402
from io_utils import generar_pesos, leer_registro_masa  # noqa: E402
from postproceso import clahe_comun, masa_a_intensidad  # noqa: E402

PROC = ROOT / "data" / "processed"
PARTICION_CSV = PROC / "particion.csv"
EDADES_CSV = PROC / "edades_pacientes.csv"

OUT_MANIFEST = PROC / "manifiesto_pares_v4.csv"
OUT_REPORT_JSON = PROC / "manifiesto_pares_v4_reporte.json"
OUT_REPORT_MD = ROOT / "results" / "manifiesto_pares_v4.md"
OUT_EXPERIMENT = PROC / "manifiesto_experimento_similitud_vs_azar_v4.csv"
EMB_CACHE = PROC / "embeddings_alexnet_lung_opacity.npz"

CLASE = "Lung Opacity"
CODIGO_CLASE = "LO"
INTERVALOS = ["0-19", "20-39", "40-59", "60+"]
NIVELES_DEFAULT = [100, 500, 1000]
SEED_DEFAULT = 42
PROPORCION_DEFAULT = "1:1"
FACTOR_PROPORCION = {"1:1": 1, "2:1": 2}
PESO_MIN = 0.2
ESTADO_INICIAL = "pendiente"
PARES_POR_IMAGEN_DEFAULT = 1  # v4: cada imagen max 1 vez

COLUMNAS = [
    "pair_id",
    "img_a",
    "img_b",
    "rango_a",
    "rango_b",
    "rango_max",
    "nivel_n",
    "clase",
    "vista",
    "peso_a",
    "peso_b",
    "semilla_par",
    "estado",
    "grupo_edad",
    "similitud_fuentes",
    "similitud_embedding",
    "esquema",
]


# ---------------------------------------------------------------------------
# Base de imagenes elegibles
# ---------------------------------------------------------------------------
def bool_columna(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "t"})


def construir_base() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    particion = pd.read_csv(PARTICION_CSV, dtype={"patientId": str})
    edades = pd.read_csv(EDADES_CSV, dtype={"patientId": str})
    particion["patientId"] = particion["patientId"].astype(str)
    edades["patientId"] = edades["patientId"].astype(str)
    particion["val_reservada"] = bool_columna(particion["val_reservada"])
    particion["rango_clase"] = pd.to_numeric(particion["rango_clase"], errors="coerce")

    df = particion.merge(
        edades[["patientId", "vista", "edad", "intervalo_edad"]],
        on="patientId",
        how="left",
        validate="one_to_one",
    )

    base = df[
        (df["class"] == CLASE)
        & (df["particion"] == "train")
        & (~df["val_reservada"])
        & (df["rango_clase"] > 0)
        & (df["intervalo_edad"].isin(INTERVALOS))
    ].copy()
    base["rango_clase"] = base["rango_clase"].astype(int)

    # Solo imagenes con .npy del paso 7.
    def _tiene_npy(pid: str, vista: str) -> bool:
        if not isinstance(vista, str) or vista not in config.RUTA_PASO7_POR_VISTA:
            return False
        return (Path(config.RUTA_PASO7_POR_VISTA[vista]) / f"{pid}.npy").exists()

    base["tiene_npy"] = [
        _tiene_npy(pid, vista) for pid, vista in zip(base["patientId"], base["vista"])
    ]
    sin_npy = base[~base["tiene_npy"]].copy()
    base = base[base["tiene_npy"]].drop(columns=["tiene_npy"]).reset_index(drop=True)

    info = df.set_index("patientId")[
        ["class", "particion", "val_reservada", "rango_clase", "vista", "intervalo_edad"]
    ].to_dict("index")
    return base, info, sin_npy


# ---------------------------------------------------------------------------
# Imagen de intensidad final (misma cadena que el paso 8)
# ---------------------------------------------------------------------------
def cargar_registros() -> tuple[dict, dict]:
    params_por_vista: dict[str, dict] = {}
    suma_pre_por_vista: dict[str, dict] = {}
    for vista, ruta in config.RUTA_PASO7_POR_VISTA.items():
        params, suma_pre = leer_registro_masa(ruta)
        if params is None:
            raise RuntimeError(
                f"No se encontro registro_masa.json para {vista} en "
                f"{Path(ruta).parent / 'registro'}"
            )
        params_por_vista[vista] = params
        suma_pre_por_vista[vista] = suma_pre
    return params_por_vista, suma_pre_por_vista


def render_u8(pid: str, vista: str, params: dict, suma_pre: dict) -> np.ndarray:
    p = np.load(Path(config.RUTA_PASO7_POR_VISTA[vista]) / f"{pid}.npy").astype(
        np.float64
    )
    x, _ = masa_a_intensidad(p, suma_pre.get(pid), params, escala="suma_pre")
    cfg = config.CFG_POR_VISTA[vista]
    return clahe_comun(x, cfg["clahe_clip"], cfg["clahe_grid"])


# ---------------------------------------------------------------------------
# Embeddings AlexNet
# ---------------------------------------------------------------------------
def firma_embeddings(params_por_vista: dict) -> dict:
    return {
        "modelo": "torchvision.models.alexnet",
        "pesos": "AlexNet_Weights.DEFAULT (alexnet-owt-7be5be79.pth)",
        "capa": "classifier[0:2] -> 4096",
        "entrada": "masa_a_intensidad(suma_pre)+CLAHE por vista, 224x224, RGB, normalizacion ImageNet",
        "variante_por_vista": {
            v: params_por_vista[v].get("variante") for v in params_por_vista
        },
        "clahe_por_vista": {
            v: [config.CFG_POR_VISTA[v]["clahe_clip"], config.CFG_POR_VISTA[v]["clahe_grid"]]
            for v in config.CFG_POR_VISTA
        },
    }


def _cargar_modelo(device):
    import torch
    from torchvision.models import AlexNet_Weights, alexnet

    try:
        modelo = alexnet(weights=AlexNet_Weights.DEFAULT)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "No se pudieron cargar los pesos de AlexNet. Se necesita "
            "'alexnet-owt-7be5be79.pth' en la cache de torch o conexion a internet."
        ) from exc
    modelo.classifier = torch.nn.Sequential(*list(modelo.classifier.children())[:2])
    modelo.eval().to(device)
    return modelo


def _lote_a_tensor(u8s: list[np.ndarray], device, mean, std):
    import torch

    x = np.stack(u8s).astype(np.float32) / 255.0  # B,H,W
    x = np.repeat(x[:, None, :, :], 3, axis=1)  # B,3,H,W
    t = torch.from_numpy(x).to(device)
    return (t - mean) / std


def cargar_o_calcular_embeddings(
    base: pd.DataFrame,
    params_por_vista: dict,
    suma_pre_por_vista: dict,
    args,
) -> dict[str, np.ndarray]:
    import torch

    firma = firma_embeddings(params_por_vista)
    niveles_emb = list(args.niveles)
    if not getattr(args, "sin_experimento", False):
        niveles_emb.append(500)
    limite = max(niveles_emb)
    ids_necesarios = sorted(
        base.loc[base["rango_clase"] <= limite, "patientId"]
        .astype(str)
        .unique()
    )

    cache: dict[str, np.ndarray] = {}
    firma_previa = None
    if EMB_CACHE.exists() and not args.recalcular_embeddings:
        with np.load(EMB_CACHE, allow_pickle=False) as data:
            firma_previa = json.loads(str(data["firma"])) if "firma" in data else None
            if firma_previa == firma:
                cache = {
                    str(pid): np.asarray(vec, dtype=np.float32)
                    for pid, vec in zip(data["ids"].tolist(), data["features"])
                }
                print(f"Embeddings reutilizados: {len(cache)} ({EMB_CACHE})")
            else:
                print("Cache de embeddings incompatible con la firma actual; se recalcula.")

    faltan = [pid for pid in ids_necesarios if pid not in cache]
    if not faltan:
        return cache

    print(f"Calculando embeddings para {len(faltan)} imagenes...")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        ("cpu" if args.device == "auto" else args.device)
    )
    print(f"  dispositivo: {device}")
    modelo = _cargar_modelo(device)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    vista_por_id = dict(zip(base["patientId"].astype(str), base["vista"].astype(str)))
    t0 = time.time()
    hechos = 0
    for inicio in range(0, len(faltan), args.batch_size):
        lote_ids = faltan[inicio : inicio + args.batch_size]
        u8s = [
            render_u8(pid, vista_por_id[pid], params_por_vista[vista_por_id[pid]],
                      suma_pre_por_vista[vista_por_id[pid]])
            for pid in lote_ids
        ]
        tensor = _lote_a_tensor(u8s, device, mean, std)
        with torch.no_grad():
            features = modelo(tensor)
        features = torch.nn.functional.normalize(features, p=2, dim=1)
        features = features.detach().cpu().numpy().astype(np.float32)
        for pid, vec in zip(lote_ids, features):
            cache[pid] = vec
        hechos += len(lote_ids)
        if hechos % 256 == 0 or hechos == len(faltan):
            transcurrido = time.time() - t0
            ritmo = hechos / transcurrido if transcurrido > 0 else 0
            print(f"  {hechos}/{len(faltan)}  ({ritmo:.1f} img/s)", flush=True)

    ids_guardar = sorted(cache)
    features_guardar = np.stack([cache[pid] for pid in ids_guardar]).astype(np.float32)
    np.savez_compressed(
        EMB_CACHE,
        ids=np.array(ids_guardar, dtype=str),
        features=features_guardar,
        firma=json.dumps(firma, ensure_ascii=False),
    )
    print(f"Embeddings guardados: {EMB_CACHE} ({len(ids_guardar)})")
    del modelo
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache


# ---------------------------------------------------------------------------
# Similitudes
# ---------------------------------------------------------------------------
def matriz_similitud(ids: list[str], emb: dict[str, np.ndarray]) -> np.ndarray:
    E = np.stack([emb[pid] for pid in ids]).astype(np.float32)
    return E @ E.T


def ssim_fuentes(fa: np.ndarray, fb: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as ssim

    def n01(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        mn, mx = float(np.nanmin(a)), float(np.nanmax(a))
        if mx > mn + 1e-12:
            return (a - mn) / (mx - mn)
        return np.zeros_like(a)

    return float(ssim(n01(fa), n01(fb), data_range=1.0))


# ---------------------------------------------------------------------------
# Seleccion de pares (v4: matching disjunto, cada imagen max 1 vez)
# ---------------------------------------------------------------------------
def seleccionar_pares_disjuntos(
    ids: list[str],
    S: np.ndarray,
    cupo: int,
    usados_global: set[tuple[str, str]],
) -> list[tuple[float, str, str]]:
    """Selecciona hasta ``cupo`` pares disjuntos maximizando similitud.

    Ninguna imagen de ``ids`` se usa en mas de un par devuelto, y ninguno de los
    pares ya presentes en ``usados_global`` se repite. Voraz por similitud
    descendente.
    """
    n = len(ids)
    if cupo <= 0 or n < 2:
        return []

    ranked: list[tuple[float, str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = ids[i], ids[j]
            clave = (a, b) if a < b else (b, a)
            if clave in usados_global:
                continue
            ranked.append((float(S[i, j]), a, b))
    ranked.sort(key=lambda x: (-x[0], x[1], x[2]))
    objetivo = min(cupo, len(ranked))
    if objetivo <= 0:
        return []

    uso_local: set[str] = set()
    sel: list[tuple[float, str, str]] = []
    for sc, a, b in ranked:
        if len(sel) >= objetivo:
            break
        if a in uso_local or b in uso_local:
            continue
        clave = (a, b) if a < b else (b, a)
        if clave in usados_global:
            continue
        sel.append((sc, a, b))
        uso_local.add(a)
        uso_local.add(b)
        usados_global.add(clave)
    return sel


def seleccionar_pares_azar(
    ids: list[str], cupo: int, usados: set[tuple[str, str]], rng: random.Random
) -> list[tuple[float, str, str]]:
    n = len(ids)
    if cupo <= 0 or n < 2:
        return []
    candidatos = [
        (a, b)
        for i, a in enumerate(ids)
        for b in ids[i + 1 :]
        if ((a, b) if a < b else (b, a)) not in usados
    ]
    rng.shuffle(candidatos)
    return [(float("nan"), a, b) for a, b in candidatos[:cupo]]


def _nivel_para_rango(rango_max: int, niveles: list[int]) -> int | None:
    for nv in niveles:
        if rango_max <= nv:
            return nv
    return None


# ---------------------------------------------------------------------------
# Generacion del manifiesto principal (v4: disjunto)
# ---------------------------------------------------------------------------
def generar_manifest(
    base: pd.DataFrame, emb: dict, args
) -> tuple[list[dict], list[dict], set[str]]:
    factor = FACTOR_PROPORCION[args.proporcion]
    rango_por_id = dict(zip(base["patientId"].astype(str), base["rango_clase"].astype(int)))
    usados_global: set[tuple[str, str]] = set()
    filas: list[dict] = []
    cupos: list[dict] = []

    # Se forma el matching disjunto por celda (vista x edad) sobre todas las
    # imagenes del nivel máximo, y luego se asigna cada par al nivel mas pequeño
    # que contiene a ambas fuentes (según rango_max).
    for vista in ["AP", "PA"]:
        for edad in INTERVALOS:
            grupo_n = base[
                (base["rango_clase"] <= max(args.niveles))
                & (base["vista"] == vista)
                & (base["intervalo_edad"] == edad)
            ]
            ids_n = sorted(grupo_n["patientId"].astype(str).tolist())
            n = len(ids_n)
            max_pares = n * (n - 1) // 2
            # Cupo: máximo de pares disjuntos posibles en la celda (≈ floor(n/2)),
            # limitado por el máximo de pares únicos disponibles.
            cupo_solicitado = max(0, min(n // 2, max_pares))
            cupo = max(0, min(cupo_solicitado, max_pares - len(usados_global)))

            if cupo == 0 or n < 2:
                cupos.append(
                    dict(
                        nivel_n=max(args.niveles),
                        vista=vista,
                        grupo_edad=edad,
                        imagenes=n,
                        objetivo_acumulado=0,
                        pares_previos=0,
                        cupo=cupo_solicitado,
                        cupo_efectivo=0,
                        pares_generados=0,
                        deficit=0,
                        max_pares=max_pares,
                        similitud_media=None,
                    )
                )
                continue

            if args.esquema == "similitud":
                S = matriz_similitud(ids_n, emb)
                elegidos = seleccionar_pares_disjuntos(ids_n, S, cupo, usados_global)
            else:
                rng = random.Random(f"{args.semilla}|azar|{vista}|{edad}")
                elegidos = seleccionar_pares_azar(ids_n, cupo, usados_global, rng)

            etag = "E" + edad.replace("-", "_").replace("+", "mas")
            for idx, (sc, a, b) in enumerate(elegidos, start=1):
                ra, rb = int(rango_por_id[a]), int(rango_por_id[b])
                rango_max = max(ra, rb)
                nivel_n = _nivel_para_rango(rango_max, args.niveles)
                if nivel_n is None:
                    # Imagen fuera de los niveles previstos; salta el par.
                    continue
                pair_id = (
                    f"V4_N{nivel_n:04d}_{CODIGO_CLASE}_{vista}_{etag}_{idx:04d}"
                )
                rng_pesos = random.Random(f"{args.semilla}|pesos|{pair_id}")
                w = generar_pesos(2, "aleatorios", PESO_MIN, rng_pesos)
                peso_a = round(float(w[0]), 6)
                peso_b = round(1.0 - peso_a, 6)
                filas.append(
                    {
                        "pair_id": pair_id,
                        "img_a": a,
                        "img_b": b,
                        "rango_a": ra,
                        "rango_b": rb,
                        "rango_max": rango_max,
                        "nivel_n": int(nivel_n),
                        "clase": CLASE,
                        "vista": vista,
                        "peso_a": peso_a,
                        "peso_b": peso_b,
                        "semilla_par": f"{args.semilla}|{pair_id}",
                        "estado": ESTADO_INICIAL,
                        "grupo_edad": edad,
                        "similitud_fuentes": np.nan,
                        "similitud_embedding": None if np.isnan(sc) else round(sc, 6),
                        "esquema": args.esquema,
                    }
                )

            sims = [sc for sc, _, _ in elegidos if not np.isnan(sc)]
            cupos.append(
                dict(
                    nivel_n=max(args.niveles),
                    vista=vista,
                    grupo_edad=edad,
                    imagenes=n,
                    objetivo_acumulado=len(elegidos),
                    pares_previos=0,
                    cupo=cupo_solicitado,
                    cupo_efectivo=cupo,
                    pares_generados=len(elegidos),
                    deficit=cupo_solicitado - len(elegidos),
                    max_pares=max_pares,
                    similitud_media=round(float(np.mean(sims)), 4) if sims else None,
                )
            )

    filas.sort(
        key=lambda r: (
            r["nivel_n"],
            r["vista"],
            INTERVALOS.index(r["grupo_edad"]),
            r["pair_id"],
        )
    )
    return filas, cupos, usados_global


# ---------------------------------------------------------------------------
# Experimento 30 similitud vs 30 azar (v4: disjunto, imagenes no usadas)
# ---------------------------------------------------------------------------
def asignar_slots(celdas: list[tuple[str, str]], tamanos: dict, total: int) -> dict:
    """Reparte ``total`` slots proporcionalmente al tamano de cada celda."""
    if not celdas:
        return {}
    slots = {c: 1 for c in celdas}
    restante = max(0, total - len(celdas))
    if restante == 0:
        return slots
    peso_total = sum(tamanos[c] for c in celdas)
    cuotas = {c: restante * tamanos[c] / peso_total for c in celdas}
    asignado = {c: int(np.floor(cuotas[c])) for c in celdas}
    resto = restante - sum(asignado.values())
    orden = sorted(celdas, key=lambda c: (-(cuotas[c] - asignado[c]), c))
    for c in orden[:resto]:
        asignado[c] += 1
    for c in celdas:
        slots[c] += asignado[c]
    return slots


def generar_experimento(
    base: pd.DataFrame,
    emb: dict,
    args,
    imagenes_usadas: set[str],
    nivel: int = 500,
    total_por_esquema: int = 30,
) -> tuple[list[dict], dict]:
    rango_por_id = dict(zip(base["patientId"].astype(str), base["rango_clase"].astype(int)))
    celdas = []
    tamanos = {}
    for vista in ["AP", "PA"]:
        for edad in INTERVALOS:
            n = int(
                (
                    (base["rango_clase"] <= nivel)
                    & (base["vista"] == vista)
                    & (base["intervalo_edad"] == edad)
                    & (~base["patientId"].isin(imagenes_usadas))
                ).sum()
            )
            if n >= 2:
                celdas.append((vista, edad))
                tamanos[(vista, edad)] = n

    slots = asignar_slots(celdas, tamanos, total_por_esquema)
    filas: list[dict] = []
    detalle: list[dict] = []
    usados_exp: set[tuple[str, str]] = set()

    for vista, edad in celdas:
        grupo = base[
            (base["rango_clase"] <= nivel)
            & (base["vista"] == vista)
            & (base["intervalo_edad"] == edad)
            & (~base["patientId"].isin(imagenes_usadas))
        ]
        ids = sorted(grupo["patientId"].astype(str).tolist())
        n = len(ids)
        idx_id = {pid: i for i, pid in enumerate(ids)}
        max_pares = n * (n - 1) // 2
        k = min(slots[(vista, edad)], max_pares)
        # Cada imagen del experimento max 1 vez.
        k = min(k, n // 2)
        if k <= 0:
            continue

        S = matriz_similitud(ids, emb)
        sim_pares = seleccionar_pares_disjuntos(ids, S, k, usados_exp)
        usados_azar = {(a, b) if a < b else (b, a) for _, a, b in sim_pares}
        rng_azar = random.Random(f"{args.semilla}|exp-azar|{vista}|{edad}")
        azar_pares = seleccionar_pares_azar(ids, k, usados_azar, rng_azar)
        if len(azar_pares) < k:
            azar_pares = seleccionar_pares_azar(ids, k, set(), rng_azar)

        azar_con_sim = []
        for _, a, b in azar_pares:
            sc = float(S[idx_id[a], idx_id[b]])
            azar_con_sim.append((sc, a, b))

        rng_pesos = random.Random(f"{args.semilla}|exp-pesos|{vista}|{edad}")
        etag = "E" + edad.replace("-", "_").replace("+", "mas")
        for idx in range(min(k, len(sim_pares), len(azar_con_sim))):
            w = generar_pesos(2, "aleatorios", PESO_MIN, rng_pesos)
            peso_a = round(float(w[0]), 6)
            peso_b = round(1.0 - peso_a, 6)
            for arm, (sc, a, b) in (
                ("similitud", sim_pares[idx]),
                ("azar", azar_con_sim[idx]),
            ):
                ra, rb = int(rango_por_id[a]), int(rango_por_id[b])
                pair_id = (
                    f"EXP_N{nivel:04d}_{CODIGO_CLASE}_{vista}_{etag}_"
                    f"{idx + 1:04d}_{arm.upper()}"
                )
                filas.append(
                    {
                        "pair_id": pair_id,
                        "img_a": a,
                        "img_b": b,
                        "rango_a": ra,
                        "rango_b": rb,
                        "rango_max": max(ra, rb),
                        "nivel_n": int(nivel),
                        "clase": CLASE,
                        "vista": vista,
                        "peso_a": peso_a,
                        "peso_b": peso_b,
                        "semilla_par": f"{args.semilla}|{pair_id}",
                        "estado": ESTADO_INICIAL,
                        "grupo_edad": edad,
                        "similitud_fuentes": np.nan,
                        "similitud_embedding": round(sc, 6),
                        "esquema": arm,
                    }
                )
        detalle.append(
            dict(
                vista=vista,
                grupo_edad=edad,
                imagenes=n,
                slots=int(k),
                similitud_sim=round(float(np.mean([s for s, _, _ in sim_pares])), 4),
                similitud_azar=round(float(np.mean([s for s, _, _ in azar_con_sim])), 4),
            )
        )

    filas.sort(key=lambda r: (r["vista"], INTERVALOS.index(r["grupo_edad"]), r["pair_id"]))
    return filas, {"slots": {f"{v}|{e}": int(k) for (v, e), k in slots.items()}, "detalle": detalle}


# ---------------------------------------------------------------------------
# SSIM de las fuentes
# ---------------------------------------------------------------------------
def rellenar_ssim(filas: list[dict]) -> None:
    warnings.filterwarnings("ignore")
    cache: dict[tuple[str, str], np.ndarray] = {}
    for n, fila in enumerate(filas, start=1):
        vista = fila["vista"]
        claves = [(vista, fila["img_a"]), (vista, fila["img_b"])]
        imgs = []
        for clave in claves:
            if clave not in cache:
                cache[clave] = np.load(
                    Path(config.RUTA_PASO7_POR_VISTA[vista]) / f"{clave[1]}.npy"
                )
            imgs.append(cache[clave])
        fila["similitud_fuentes"] = round(ssim_fuentes(imgs[0], imgs[1]), 6)
        if len(cache) > 4000:
            cache.clear()
        if n % 250 == 0:
            print(f"  SSIM {n}/{len(filas)}", flush=True)


# ---------------------------------------------------------------------------
# Verificacion
# ---------------------------------------------------------------------------
def verificar(filas: list[dict], base: pd.DataFrame, info: dict, args) -> dict:
    errores: list[str] = []

    pair_ids = [str(r["pair_id"]) for r in filas]
    claves = [(min(str(r["img_a"]), str(r["img_b"])), max(str(r["img_a"]), str(r["img_b"]))) for r in filas]
    if len(set(pair_ids)) != len(pair_ids):
        errores.append("Hay pair_id repetidos.")
    if len(set(claves)) != len(claves):
        errores.append("Hay pares de imagenes repetidos.")
    if not filas:
        errores.append("El manifiesto quedo vacio.")

    for i, r in enumerate(filas):
        a, b = str(r["img_a"]), str(r["img_b"])
        if a == b:
            errores.append(f"Fila {i}: img_a == img_b.")
            continue
        if a not in info or b not in info:
            errores.append(f"Fila {i}: id no presente en la particion.")
            continue
        ia, ib = info[a], info[b]
        if ia["class"] != CLASE or ib["class"] != CLASE or r["clase"] != CLASE:
            errores.append(f"Fila {i}: clase distinta de Lung Opacity.")
        if ia["particion"] != "train" or ib["particion"] != "train":
            errores.append(f"Fila {i}: imagen de test.")
        if bool(ia["val_reservada"]) or bool(ib["val_reservada"]):
            errores.append(f"Fila {i}: imagen de validacion reservada.")
        if ia["vista"] != ib["vista"] or ia["vista"] != r["vista"]:
            errores.append(f"Fila {i}: vista inconsistente.")
        if ia["intervalo_edad"] != ib["intervalo_edad"] or ia["intervalo_edad"] != r["grupo_edad"]:
            errores.append(f"Fila {i}: grupo de edad inconsistente.")
        ra, rb = int(r["rango_a"]), int(r["rango_b"])
        if ra != int(ia["rango_clase"]) or rb != int(ib["rango_clase"]):
            errores.append(f"Fila {i}: rango_a/rango_b incorrectos.")
        if int(r["rango_max"]) != max(ra, rb):
            errores.append(f"Fila {i}: rango_max incorrecto.")
        if max(ra, rb) > int(r["nivel_n"]):
            errores.append(f"Fila {i}: rango > nivel_n.")
        nivel = int(r["nivel_n"])
        if nivel not in args.niveles:
            errores.append(f"Fila {i}: nivel_n no previsto.")
        ruta_a = Path(config.RUTA_PASO7_POR_VISTA[r["vista"]]) / f"{a}.npy"
        ruta_b = Path(config.RUTA_PASO7_POR_VISTA[r["vista"]]) / f"{b}.npy"
        if not ruta_a.exists() or not ruta_b.exists():
            errores.append(f"Fila {i}: falta .npy.")
        pa, pb = float(r["peso_a"]), float(r["peso_b"])
        if not (PESO_MIN - 1e-12 <= pa <= 1.0 - PESO_MIN + 1e-12):
            errores.append(f"Fila {i}: peso_a fuera de [0.2, 0.8].")
        if not (PESO_MIN - 1e-12 <= pb <= 1.0 - PESO_MIN + 1e-12):
            errores.append(f"Fila {i}: peso_b fuera de [0.2, 0.8].")
        if abs(pa + pb - 1.0) > 1e-6:
            errores.append(f"Fila {i}: pesos no suman 1.")
        if r["esquema"] not in {"similitud", "azar"}:
            errores.append(f"Fila {i}: esquema invalido.")
        if r["similitud_embedding"] is not None and not (-1.0 <= float(r["similitud_embedding"]) <= 1.0):
            errores.append(f"Fila {i}: similitud_embedding fuera de [-1, 1].")
        if not np.isfinite(float(r["similitud_fuentes"])):
            errores.append(f"Fila {i}: similitud_fuentes no finita.")

    # NUEVO v4: cada imagen como máximo 1 vez en todo el manifiesto.
    uso = Counter()
    for r in filas:
        uso[str(r["img_a"])] += 1
        uso[str(r["img_b"])] += 1
    repetidas = {pid: c for pid, c in uso.items() if c > 1}
    if repetidas:
        errores.append(
            f"{len(repetidas)} imagen(es) se reutilizan (v4 exige max 1 uso): "
            + ", ".join(sorted(repetidas)[:10])
            + (" ..." if len(repetidas) > 10 else "")
        )
    max_part = int(max(uso.values())) if uso else 0
    media_part = round(float(np.mean(list(uso.values()))), 2) if uso else 0

    return {
        "errores": errores,
        "chequeos": {
            "pares": len(filas),
            "pair_ids_unicos": len(set(pair_ids)),
            "pares_unicos": len(set(claves)),
            "niveles": sorted({int(r["nivel_n"]) for r in filas}),
            "n_errores": len(errores),
            "imagenes_usadas": len(uso),
            "max_participaciones_imagen": max_part,
            "media_participaciones_imagen": media_part,
            "pares_por_imagen_objetivo": 1,
        },
    }


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------
def bootstrap_media(x, nboot: int = 5000, seed: int = 42):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    medias = [float(np.mean(rng.choice(x, size=len(x), replace=True))) for _ in range(nboot)]
    return {
        "n": int(len(x)),
        "media": round(float(np.mean(x)), 4),
        "ic95": [round(float(np.percentile(medias, 2.5)), 4), round(float(np.percentile(medias, 97.5)), 4)],
    }


def construir_reporte(
    filas: list[dict],
    exp_filas: list[dict],
    base: pd.DataFrame,
    sin_npy: pd.DataFrame,
    cupos: list[dict],
    info: dict,
    verificacion: dict,
    args,
    exp_meta: dict,
    duracion: float,
    firma_emb: dict,
    imagenes_usadas: set[str],
) -> dict:
    df = pd.DataFrame(filas)
    exp = pd.DataFrame(exp_filas) if exp_filas else pd.DataFrame(columns=COLUMNAS)

    por_nivel = []
    for nivel in args.niveles:
        sub = df[df["nivel_n"] == nivel]
        acumulado = df[df["nivel_n"] <= nivel]
        por_nivel.append(
            dict(
                nivel_n=nivel,
                pares=int(len(sub)),
                pares_acumulados=int(len(acumulado)),
                imagenes_elegibles=int((base["rango_clase"] <= nivel).sum()),
                por_vista={v: int((sub["vista"] == v).sum()) for v in ["AP", "PA"]},
                por_edad={
                    e: int((sub["grupo_edad"] == e).sum()) for e in INTERVALOS
                },
            )
        )

    celda_tabla = []
    for (nivel, vista, edad), sub in df.groupby(["nivel_n", "vista", "grupo_edad"]):
        celda_tabla.append(
            dict(
                nivel_n=int(nivel),
                vista=vista,
                grupo_edad=edad,
                pares=int(len(sub)),
                rango_max=int(sub["rango_max"].max()) if len(sub) else None,
                sim_emb_media=round(float(sub["similitud_embedding"].mean()), 4) if len(sub) else None,
                sim_ssim_media=round(float(sub["similitud_fuentes"].mean()), 4) if len(sub) else None,
            )
        )

    uso = Counter()
    for r in filas:
        uso[str(r["img_a"])] += 1
        uso[str(r["img_b"])] += 1

    sim_global = bootstrap_media(df["similitud_embedding"].values, seed=args.semilla)
    ssim_global = bootstrap_media(df["similitud_fuentes"].values, seed=args.semilla)
    sim_por_nivel = {}
    for nivel in args.niveles:
        sim_por_nivel[str(nivel)] = bootstrap_media(
            df.loc[df["nivel_n"] == nivel, "similitud_embedding"].values, seed=args.semilla
        )

    exp_resumen = {}
    if len(exp):
        sim_arm = exp[exp["esquema"] == "similitud"].copy()
        azar_arm = exp[exp["esquema"] == "azar"].copy()
        patron = r"_(\d{4})_(SIMILITUD|AZAR)$"
        sim_arm["_idx"] = sim_arm["pair_id"].str.extract(patron)[0].astype(int)
        azar_arm["_idx"] = azar_arm["pair_id"].str.extract(patron)[0].astype(int)
        claves = ["vista", "grupo_edad", "_idx"]
        sim_arm = sim_arm.sort_values(claves).reset_index(drop=True)
        azar_arm = azar_arm.sort_values(claves).reset_index(drop=True)
        exp_resumen = {
            "n_similitud": int(len(sim_arm)),
            "n_azar": int(len(azar_arm)),
            "sim_emb_similitud": bootstrap_media(sim_arm["similitud_embedding"].values, seed=args.semilla),
            "sim_emb_azar": bootstrap_media(azar_arm["similitud_embedding"].values, seed=args.semilla),
            "ssim_similitud": bootstrap_media(sim_arm["similitud_fuentes"].values, seed=args.semilla),
            "ssim_azar": bootstrap_media(azar_arm["similitud_fuentes"].values, seed=args.semilla),
            "celdas": exp_meta.get("slots", {}),
            "detalle": exp_meta.get("detalle", []),
        }
        if len(sim_arm) == len(azar_arm) and len(sim_arm):
            iguales = (
                (sim_arm["vista"].values == azar_arm["vista"].values)
                & (sim_arm["grupo_edad"].values == azar_arm["grupo_edad"].values)
                & (sim_arm["_idx"].values == azar_arm["_idx"].values)
            )
            if iguales.all():
                dif = (
                    sim_arm["similitud_embedding"].values
                    - azar_arm["similitud_embedding"].values
                )
                exp_resumen["delta_sim_emb_sim_minus_azar"] = bootstrap_media(dif, seed=args.semilla)

    manifiesto_anterior = None
    for ant_nombre in ("manifiesto_pares_v3.csv", "manifiesto_pares_v2.csv"):
        ruta_ant = PROC / ant_nombre
        if ruta_ant.exists():
            ant = pd.read_csv(ruta_ant)
            manifiesto_anterior = {
                "ruta": str(ruta_ant),
                "pares": int(len(ant)),
                "version": 3 if "v3" in ant_nombre else 2,
                "por_nivel_clase": {
                    f"{int(n)}|{c}": int(k)
                    for (n, c), k in ant.groupby(["nivel_n", "clase"]).size().items()
                },
            }
            break

    return {
        "generado": datetime.now().isoformat(timespec="seconds"),
        "duracion_s": round(duracion, 1),
        "version": 4,
        "config": {
            "clase": CLASE,
            "niveles": args.niveles,
            "proporcion": args.proporcion,
            "factor_pares_por_imagen": FACTOR_PROPORCION[args.proporcion],
            "pares_por_imagen": 1,
            "semilla": args.semilla,
            "esquema": args.esquema,
            "peso_min": PESO_MIN,
            "intervalos": INTERVALOS,
            "emparejamiento": "matching disjunto voraz por similitud (AlexNet coseno); cada imagen max 1 vez",
            "similitud_fuentes": "SSIM entre las distribuciones .npy de las fuentes (min-max, data_range=1)",
            "fuente_imagenes": {v: str(p) for v, p in config.RUTA_PASO7_POR_VISTA.items()},
            "embeddings": firma_emb,
        },
        "base": {
            "imagenes_elegibles": int(len(base)),
            "sin_npy": int(len(sin_npy)),
            "por_vista": {v: int((base["vista"] == v).sum()) for v in ["AP", "PA"]},
            "por_edad": {e: int((base["intervalo_edad"] == e).sum()) for e in INTERVALOS},
            "por_nivel": {str(n): int((base["rango_clase"] <= n).sum()) for n in args.niveles},
        },
        "resumen": {
            "pares": int(len(df)),
            "por_nivel": por_nivel,
            "por_celda": celda_tabla,
            "imagenes_usadas": int(len(uso)),
            "max_participaciones_imagen": int(max(uso.values())) if uso else 0,
            "similitud_embedding_global": sim_global,
            "similitud_fuentes_global": ssim_global,
            "similitud_embedding_por_nivel": sim_por_nivel,
        },
        "cupos": cupos,
        "verificacion": verificacion,
        "experimento": {
            "archivo": str(OUT_EXPERIMENT),
            "nivel_base": 500,
            "pares_totales": int(len(exp)),
            **exp_resumen,
        },
        "manifiesto_anterior": manifiesto_anterior,
        "imagenes_disponibles_no_usadas": int(len(base) - len(imagenes_usadas)),
    }


def escribir_md(reporte: dict, filas: list[dict], exp_filas: list[dict], ruta: Path) -> None:
    r = reporte
    L: list[str] = []
    L.append("# Paso 6 - Manifiesto de pares v4 (solo neumonia, por edad, cada imagen 1 vez)")
    L.append("")
    L.append(f"Generado: {r['generado']}  |  duracion: {r['duracion_s']} s")
    L.append("")
    L.append("Entregable: `data/processed/manifiesto_pares_v4.csv`. Los manifiestos v2 y v3")
    L.append("se conservan sin tocar.")
    L.append("")
    L.append("## Diseno")
    L.append(f"- Version: {r['version']}.")
    L.append(f"- Clase: `{r['config']['clase']}` (unica clase).")
    L.append(f"- Niveles: {r['config']['niveles']} (anidados por `rango_clase`).")
    L.append(f"- Proporcion: {r['config']['proporcion']}.")
    L.append("- Pares por imagen: 1 (cada imagen elegible aparece como MAXIMO 1 vez).")
    L.append(f"- Esquema principal: `{r['config']['esquema']}`.")
    L.append(f"- Intervalos de edad: {', '.join(r['config']['intervalos'])}.")
    L.append(f"- Emparejamiento: {r['config']['emparejamiento']}.")
    L.append(f"- Similitud de fuentes: {r['config']['similitud_fuentes']}.")
    L.append("")
    L.append("## Imagenes elegibles")
    L.append("")
    L.append(f"- Total (Lung Opacity, train, `val_reservada == False`, con edad y `.npy`): **{r['base']['imagenes_elegibles']}**")
    for v in ["AP", "PA"]:
        L.append(f"- {v}: {r['base']['por_vista'][v]}")
    for e in r["config"]["intervalos"]:
        L.append(f"- {e}: {r['base']['por_edad'][e]}")
    L.append("")
    L.append("| Nivel | Imagenes elegibles | Pares del nivel | Pares acumulados | AP | PA |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for p in r["resumen"]["por_nivel"]:
        L.append(
            f"| N={p['nivel_n']} | {p['imagenes_elegibles']} | {p['pares']} | "
            f"{p['pares_acumulados']} | {p['por_vista']['AP']} | {p['por_vista']['PA']} |"
        )
    L.append("")
    L.append("> En v4 cada imagen se usa como máximo 1 vez, por lo que el número de pares es")
    L.append("> aproximadamente floor(n/2) por celda (matching disjunto), no n * k como en v3.")
    L.append("> Los niveles siguen anidados: un par asignado a N=100 también cuenta para N=500 y N=1000.")
    L.append("")
    L.append("## Pares por nivel, vista y grupo de edad")
    L.append("")
    L.append("| Nivel | Vista | Edad | Pares | rango_max | Sim. embedding (media) | SSIM fuentes (media) |")
    L.append("|---|---|---|---:|---:|---:|---:|")
    for c in sorted(r["resumen"]["por_celda"], key=lambda x: (x["nivel_n"], x["vista"], r["config"]["intervalos"].index(x["grupo_edad"]))):
        L.append(
            f"| {c['nivel_n']} | {c['vista']} | {c['grupo_edad']} | {c['pares']} | "
            f"{c['rango_max']} | {c['sim_emb_media']} | {c['sim_ssim_media']} |"
        )
    L.append("")
    L.append("## Similitud global")
    L.append("")
    g = r["resumen"]["similitud_embedding_global"]
    s = r["resumen"]["similitud_fuentes_global"]
    if g:
        L.append(f"- Similitud embedding (coseno): media {g['media']} (IC 95% {g['ic95'][0]}-{g['ic95'][1]}), n={g['n']}.")
    if s:
        L.append(f"- SSIM entre fuentes: media {s['media']} (IC 95% {s['ic95'][0]}-{s['ic95'][1]}), n={s['n']}.")
    L.append(f"- Imagenes distintas usadas: {r['resumen']['imagenes_usadas']}.")
    L.append(f"- Maximo de participaciones de una misma imagen: {r['resumen']['max_participaciones_imagen']} (debe ser 1 en v4).")
    L.append(f"- Imagenes elegibles no usadas: {r.get('imagenes_disponibles_no_usadas', 'n/a')}.")
    L.append("")
    L.append("## Cupos y deficits")
    L.append("")
    L.append("| Nivel | Vista | Edad | Imagenes | Objetivo | Cupo | Cupo efectivo | Generados | Deficit |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for c in r["cupos"]:
        if c["cupo"] == 0 and c["pares_generados"] == 0 and c["deficit"] == 0:
            continue
        L.append(
            f"| {c['nivel_n']} | {c['vista']} | {c['grupo_edad']} | {c['imagenes']} | "
            f"{c['objetivo_acumulado']} | {c['cupo']} | "
            f"{c.get('cupo_efectivo', c['cupo'])} | {c['pares_generados']} | {c['deficit']} |"
        )
    L.append("")
    L.append("> Un deficit aparece cuando no hay suficientes pares disjuntos para llenar el cupo.")
    L.append("")
    L.append("## Experimento: 30 pares por similitud vs 30 al azar")
    L.append("")
    ex = r["experimento"]
    if not ex["pares_totales"]:
        L.append("No generado en esta corrida (`--sin-experimento`).")
        L.append("")
    else:
        L.append(f"- Archivo: `{ex['archivo']}`.")
        L.append(f"- Pares: {ex.get('n_similitud', 0)} por similitud + {ex.get('n_azar', 0)} al azar (total {ex['pares_totales']}).")
        L.append("- Cada par al azar comparte celda (vista x edad) y pesos con su par por similitud.")
        L.append("- Usa imagenes no consumidas por el manifiesto principal (cada una max 1 vez).")
        L.append("")
    if ex.get("sim_emb_similitud") and ex.get("sim_emb_azar"):
        a = ex["sim_emb_similitud"]
        b = ex["sim_emb_azar"]
        d = ex.get("delta_sim_emb_sim_minus_azar")
        L.append("| Brazo | Sim. embedding media | IC 95% | SSIM fuentes media |")
        L.append("|---|---:|---|---:|")
        L.append(f"| Similitud | {a['media']} | {a['ic95'][0]}-{a['ic95'][1]} | {ex['ssim_similitud']['media'] if ex.get('ssim_similitud') else 'n/a'} |")
        L.append(f"| Azar | {b['media']} | {b['ic95'][0]}-{b['ic95'][1]} | {ex['ssim_azar']['media'] if ex.get('ssim_azar') else 'n/a'} |")
        L.append("")
        if d:
            L.append(f"- Diferencia apareada (similitud - azar): **{d['media']}** (IC 95% {d['ic95'][0]}-{d['ic95'][1]}).")
            L.append("")
    L.append("> El experimento es la comparacion solicitada en el plan. La pregunta final (si el")
    L.append("> emparejamiento por similitud mejora `dens_rel`, plausibilidad y preferencia) se")
    L.append("> responde con la inspeccion ciega y las metricas del paso 2 sobre ambos grupos.")
    L.append("")
    L.append("## Verificacion")
    L.append("")
    ch = r["verificacion"]["chequeos"]
    L.append(f"- Pares: {ch['pares']}")
    L.append(f"- `pair_id` unicos: {ch['pair_ids_unicos']}")
    L.append(f"- Pares unicos: {ch['pares_unicos']}")
    L.append(f"- Niveles: {ch['niveles']}")
    L.append(f"- Errores: {ch['n_errores']}")
    L.append(f"- Imagenes distintas usadas: {ch['imagenes_usadas']}")
    L.append(f"- Max participaciones por imagen: {ch['max_participaciones_imagen']}")
    L.append(f"- Media participaciones por imagen: {ch['media_participaciones_imagen']}")
    L.append("")
    if r["verificacion"]["errores"]:
        L.append("### Errores detectados")
        for e in r["verificacion"]["errores"][:50]:
            L.append(f"- {e}")
        L.append("")
    else:
        L.append("Sin errores: solo clase Lung Opacity, mismo vista y grupo de edad, solo train")
        L.append("no reservado, pesos en [0,2; 0,8], sin pares repetidos, niveles anidados y")
        L.append("cada imagen usada como máximo 1 vez.")
        L.append("")
    L.append("## Comparacion con manifiestos anteriores")
    L.append("")
    ma = r["manifiesto_anterior"]
    if ma:
        L.append(f"- Anterior v{ma['version']}: {ma['pares']} pares en total (`{ma['ruta']}`), solo Lung Opacity.")
    L.append(f"- v4: {r['resumen']['pares']} pares, solo Lung Opacidad, cada imagen max 1 vez.")
    L.append("")
    L.append("## Nota")
    L.append("")
    L.append("La inspeccion y las metricas de este manifiesto son preliminares y no clinicas.")
    L.append("La validacion clinica queda fuera del alcance del trabajo.")
    L.append("")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--niveles", nargs="+", type=int, default=NIVELES_DEFAULT)
    parser.add_argument("--semilla", type=int, default=SEED_DEFAULT)
    parser.add_argument("--proporcion", choices=sorted(FACTOR_PROPORCION), default=PROPORCION_DEFAULT)
    parser.add_argument("--esquema", choices=["similitud", "azar"], default="similitud")
    parser.add_argument("--salida", type=Path, default=OUT_MANIFEST)
    parser.add_argument("--reporte", type=Path, default=OUT_REPORT_JSON)
    parser.add_argument("--reporte-md", type=Path, default=OUT_REPORT_MD)
    parser.add_argument("--experimento-salida", type=Path, default=OUT_EXPERIMENT)
    parser.add_argument("--sin-experimento", action="store_true")
    parser.add_argument("--recalcular-embeddings", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    args.niveles = sorted(set(int(n) for n in args.niveles if n > 0))
    if not args.niveles:
        raise SystemExit("ERROR: --niveles debe incluir al menos un entero positivo.")
    t0 = time.time()

    print("Construyendo base elegible (Lung Opacity, train, no reservada, con edad y .npy)...")
    base, info, sin_npy = construir_base()
    print(f"Imagenes elegibles: {len(base)} | sin .npy: {len(sin_npy)}")
    if len(base) < 2:
        raise SystemExit("ERROR: no hay suficientes imagenes Lung Opacity elegibles.")
    for vista in ["AP", "PA"]:
        print(f"  {vista}: {int((base['vista'] == vista).sum())}")

    params_por_vista, suma_pre_por_vista = cargar_registros()
    emb = cargar_o_calcular_embeddings(base, params_por_vista, suma_pre_por_vista, args)

    print(f"\nGenerando manifiesto v4 ({args.esquema}, cada imagen max 1 vez, N={args.niveles})...")
    filas, cupos, usados_global = generar_manifest(base, emb, args)
    print(f"Pares generados: {len(filas)}")
    print("Calculando SSIM entre fuentes...")
    rellenar_ssim(filas)

    exp_filas: list[dict] = []
    exp_meta: dict = {}
    if not args.sin_experimento:
        print("\nGenerando experimento 30 similitud vs 30 azar (imagenes no usadas)...")
        exp_filas, exp_meta = generar_experimento(
            base, emb, args, imagenes_usadas=set(usados_global)
        )
        rellenar_ssim(exp_filas)
        print(f"Pares de experimento: {len(exp_filas)}")

    print("\nVerificando...")
    verificacion = verificar(filas, base, info, args)
    print(f"Errores: {len(verificacion['errores'])}")
    ch = verificacion["chequeos"]
    print(f"  Imagenes usadas: {ch['imagenes_usadas']}")
    print(f"  Max participaciones por imagen: {ch['max_participaciones_imagen']}")
    print(f"  Media participaciones por imagen: {ch['media_participaciones_imagen']}")

    # Escribir archivos
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(filas, columns=COLUMNAS)
    df.to_csv(args.salida, index=False, encoding="utf-8")
    print(f"Manifiesto escrito: {args.salida} ({len(df)} pares)")

    if exp_filas:
        exp_df = pd.DataFrame(exp_filas, columns=COLUMNAS)
        args.experimento_salida.parent.mkdir(parents=True, exist_ok=True)
        exp_df.to_csv(args.experimento_salida, index=False, encoding="utf-8")
        print(f"Experimento escrito: {args.experimento_salida} ({len(exp_df)} pares)")

    reporte = construir_reporte(
        filas, exp_filas, base, sin_npy, cupos, info, verificacion, args,
        exp_meta, time.time() - t0, firma_embeddings(params_por_vista), set(usados_global),
    )
    args.reporte.parent.mkdir(parents=True, exist_ok=True)
    args.reporte.write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    escribir_md(reporte, filas, exp_filas, args.reporte_md)
    print(f"Reporte JSON: {args.reporte}")
    print(f"Reporte MD:   {args.reporte_md}")

    # Resumen en consola
    print("\n" + "=" * 60)
    print("RESUMEN")
    print("=" * 60)
    print(df.groupby(["nivel_n", "vista"]).size().to_string())
    print(f"Total pares: {len(df)}")
    g = reporte["resumen"]["similitud_embedding_global"]
    if g:
        print(f"Similitud embedding media: {g['media']} (IC95 {g['ic95'][0]}-{g['ic95'][1]})")
    if reporte["verificacion"]["errores"]:
        print("\nERRORES:")
        for e in reporte["verificacion"]["errores"]:
            print(" -", e)


if __name__ == "__main__":
    main()
