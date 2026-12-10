#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
verificar_lotes.py — Verifica la integridad de los lotes entregables v4.

Comprueba, para cada lote y vista:
  * Que el `estado_shards.csv` tenga filas y todas estén en estado `ok`.
  * Que exista un PNG y un NPY por cada `pair_id` del registro (sin faltantes
    ni archivos sobrantes).
  * Que todos los PNG tengan la resolución esperada (224x224 o 64x64).
  * Que todos los NPY tengan shape (resolución, resolución), dtype float32 y
    suma 1.0 (la masa del baricentro).
  * Estadísticas de iteraciones Sinkhorn, saturación, suma reportada, tiempo de
    solver y memoria pico por par (`tiempo_s` y `memoria_mb`, columnas opcionales).

Opcionalmente escribe:
  * `lotes/reporte_verificacion.json`  (siempre)
  * `lotes/resumen_lotes.csv`          (con --resumen)
  * `lotes/checksums_sha256.csv`       (con --checksums)

Uso
---
    python lotes/scripts/verificar_lotes.py
    python lotes/scripts/verificar_lotes.py --resumen --checksums
    python lotes/scripts/verificar_lotes.py --verificar-checksums

Devuelve código 0 si todo está correcto y 1 si encuentra problemas.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

LOTES_DIR = Path(__file__).resolve().parents[1]
REPORTE = LOTES_DIR / "reporte_verificacion.json"
RESUMEN = LOTES_DIR / "resumen_lotes.csv"
CHECKSUMS = LOTES_DIR / "checksums_sha256.csv"

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
TOL_SUMA = 1e-4

COLUMNAS_RESUMEN = [
    "lote", "resolucion", "vista", "pares", "png", "npy", "errores",
    "niter_min", "niter_max", "niter_media", "frac_saturada_max",
    "tiempo_s_min", "tiempo_s_media", "tiempo_s_max", "tiempo_s_total",
    "memoria_mb_min", "memoria_mb_media", "memoria_mb_max",
    "suma_bary_min", "suma_bary_max", "bytes",
]


def sha256_archivo(ruta: Path, bloque: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for trozo in iter(lambda: f.read(bloque), b""):
            h.update(trozo)
    return h.hexdigest()


def tamano_png(ruta: Path) -> tuple[int, int]:
    """Lee ancho/alto del IHDR sin cargar la imagen completa."""
    with ruta.open("rb") as f:
        if f.read(8) != PNG_MAGIC:
            raise ValueError("firma PNG inválida")
        f.read(4)  # longitud del chunk
        if f.read(4) != b"IHDR":
            raise ValueError("el primer chunk no es IHDR")
        ancho, alto = struct.unpack(">II", f.read(8))
    return int(ancho), int(alto)


def leer_json(ruta: Path):
    with ruta.open(encoding="utf-8") as f:
        return json.load(f)


def resolucion_esperada(carpeta_lote: Path, manifiesto: dict | None) -> int:
    if manifiesto:
        for lote in manifiesto.get("lotes", []):
            if lote.get("carpeta") == carpeta_lote.name:
                return int(lote["resolucion"])
    # Fallback: leer el registro de shard o deducir del nombre.
    for registro in carpeta_lote.glob("*/shard_*/registro_shard.json"):
        datos = leer_json(registro)
        if "resolucion" in datos:
            return int(datos["resolucion"])
    return 64 if "64" in carpeta_lote.name else 224


def analizar_vista(carpeta_lote: Path, vista: str, filas: list[dict],
                   resolucion: int, profundo: bool) -> dict:
    esperado = (resolucion, resolucion)
    resumen = {
        "vista": vista,
        "pares_csv": len(filas),
        "png": 0,
        "npy": 0,
        "faltantes_png": [],
        "faltantes_npy": [],
        "sobrantes_png": [],
        "sobrantes_npy": [],
        "resoluciones_png": [],
        "shapes_npy": [],
        "dtypes_npy": [],
        "suma_min": None,
        "suma_max": None,
        "shards": sorted({f["shard"] for f in filas}),
        "bytes": 0,
        "errores": [],
    }

    ids = {f["pair_id"] for f in filas}
    dims: set[tuple[int, int]] = set()
    shapes: set[tuple[int, ...]] = set()
    dtypes: set[str] = set()
    sumas: list[float] = []
    bytes_vista = 0

    for shard in resumen["shards"]:
        raiz = carpeta_lote / vista / shard
        carpeta_img = raiz / "imagenes"
        carpeta_npy = raiz / "baricentros_npy"
        if not carpeta_img.is_dir():
            resumen["errores"].append(f"no existe {carpeta_img}")
            continue
        if not carpeta_npy.is_dir():
            resumen["errores"].append(f"no existe {carpeta_npy}")
            continue

        pngs = {p.stem: p for p in carpeta_img.glob("*.png")}
        npys = {p.stem: p for p in carpeta_npy.glob("*.npy")}
        resumen["png"] += len(pngs)
        resumen["npy"] += len(npys)
        resumen["faltantes_png"].extend(sorted(ids - set(pngs)))
        resumen["faltantes_npy"].extend(sorted(ids - set(npys)))
        resumen["sobrantes_png"].extend(sorted(set(pngs) - ids))
        resumen["sobrantes_npy"].extend(sorted(set(npys) - ids))

        for ruta in pngs.values():
            bytes_vista += ruta.stat().st_size
            try:
                dims.add(tamano_png(ruta))
            except Exception as exc:  # noqa: BLE001
                resumen["errores"].append(f"PNG ilegible {ruta.name}: {exc}")

        for ruta in npys.values():
            bytes_vista += ruta.stat().st_size
            if np is None:
                continue
            try:
                arr = np.load(ruta, mmap_mode="r")
                shapes.add(tuple(arr.shape))
                dtypes.add(str(arr.dtype))
                if profundo:
                    sumas.append(float(arr.sum(dtype=np.float64)))
            except Exception as exc:  # noqa: BLE001
                resumen["errores"].append(f"NPY ilegible {ruta.name}: {exc}")

    resumen["resoluciones_png"] = sorted(dims)
    resumen["shapes_npy"] = sorted(shapes)
    resumen["dtypes_npy"] = sorted(dtypes)
    resumen["bytes"] = bytes_vista
    if sumas:
        resumen["suma_min"] = min(sumas)
        resumen["suma_max"] = max(sumas)

    # --- Tiempo de solver por par (columna opcional) ---
    tiempos = [float(f["tiempo_s"]) for f in filas
               if f.get("tiempo_s") not in (None, "", "nan")]
    resumen["tiempo_s_min"] = min(tiempos) if tiempos else None
    resumen["tiempo_s_media"] = round(sum(tiempos) / len(tiempos), 2) if tiempos else None
    resumen["tiempo_s_max"] = max(tiempos) if tiempos else None
    resumen["tiempo_s_total"] = round(sum(tiempos), 2) if tiempos else None

    # --- Memoria pico por par (columna opcional; vacía en las corridas históricas) ---
    memorias = [float(f["memoria_mb"]) for f in filas
                if f.get("memoria_mb") not in (None, "", "nan")]
    resumen["memoria_mb_min"] = min(memorias) if memorias else None
    resumen["memoria_mb_media"] = round(sum(memorias) / len(memorias), 2) if memorias else None
    resumen["memoria_mb_max"] = max(memorias) if memorias else None

    # --- Controles de contenido del CSV ---
    estados: dict[str, int] = {}
    for fila in filas:
        estados[fila.get("estado", "")] = estados.get(fila.get("estado", ""), 0) + 1
        try:
            if abs(float(fila["suma_bary"]) - 1.0) > 1e-6:
                resumen["errores"].append(
                    f"{fila['pair_id']}: suma_bary={fila['suma_bary']}")
        except (KeyError, TypeError, ValueError):
            resumen["errores"].append(f"{fila['pair_id']}: suma_bary inválida")
    resumen["estados_csv"] = estados

    if estados.get("ok", 0) != len(filas):
        resumen["errores"].append(f"estados no ok en CSV: {estados}")

    if resumen["faltantes_png"]:
        resumen["errores"].append(
            f"{len(resumen['faltantes_png'])} PNG faltantes")
    if resumen["faltantes_npy"]:
        resumen["errores"].append(
            f"{len(resumen['faltantes_npy'])} NPY faltantes")
    if resumen["sobrantes_png"]:
        resumen["errores"].append(
            f"{len(resumen['sobrantes_png'])} PNG sin fila en el CSV")
    if resumen["sobrantes_npy"]:
        resumen["errores"].append(
            f"{len(resumen['sobrantes_npy'])} NPY sin fila en el CSV")
    if dims and dims != {esperado}:
        resumen["errores"].append(f"resoluciones PNG {sorted(dims)} != {esperado}")
    if shapes and shapes != {esperado}:
        resumen["errores"].append(f"shapes NPY {sorted(shapes)} != {esperado}")
    if dtypes and dtypes != {"float32"}:
        resumen["errores"].append(f"dtypes NPY {sorted(dtypes)} != float32")
    if sumas and (min(sumas) < 1.0 - TOL_SUMA or max(sumas) > 1.0 + TOL_SUMA):
        resumen["errores"].append(
            f"sumas NPY fuera de 1±{TOL_SUMA}: {min(sumas)}..{max(sumas)}")

    return resumen


def analizar_lote(carpeta_lote: Path, manifiesto: dict | None,
                  profundo: bool) -> dict:
    csv_estado = carpeta_lote / "estado_shards.csv"
    with csv_estado.open(newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    if not filas:
        raise SystemExit(f"{csv_estado} está vacío")

    resolucion = resolucion_esperada(carpeta_lote, manifiesto)
    por_vista: dict[str, dict] = {}
    for vista in sorted({f["vista"] for f in filas}):
        por_vista[vista] = analizar_vista(
            carpeta_lote, vista,
            [f for f in filas if f["vista"] == vista],
            resolucion, profundo)

    niter = [float(f["niter"]) for f in filas if f.get("niter")]
    frac = [float(f["frac_saturada"]) for f in filas if f.get("frac_saturada")]
    sumas = [float(f["suma_bary"]) for f in filas if f.get("suma_bary")]
    tiempos = [float(f["tiempo_s"]) for f in filas
               if f.get("tiempo_s") not in (None, "", "nan")]
    memorias = [float(f["memoria_mb"]) for f in filas
                if f.get("memoria_mb") not in (None, "", "nan")]

    errores = []
    for vista, datos in por_vista.items():
        errores.extend(f"{vista}: {e}" for e in datos["errores"])

    return {
        "carpeta": carpeta_lote.name,
        "resolucion": resolucion,
        "pares_csv": len(filas),
        "clase": sorted({f["clase"] for f in filas}),
        "niveles_n": sorted({int(f["nivel_n"]) for f in filas}),
        "estados_csv": dict(sorted(
            {e: sum(1 for f in filas if f["estado"] == e)
             for e in {f["estado"] for f in filas}}.items())),
        "fecha_min": min(f["fecha"] for f in filas),
        "fecha_max": max(f["fecha"] for f in filas),
        "niter_min": int(min(niter)),
        "niter_max": int(max(niter)),
        "niter_media": round(sum(niter) / len(niter), 1),
        "tiempo_s_min": min(tiempos) if tiempos else None,
        "tiempo_s_media": round(sum(tiempos) / len(tiempos), 2) if tiempos else None,
        "tiempo_s_max": max(tiempos) if tiempos else None,
        "tiempo_s_total": round(sum(tiempos), 2) if tiempos else None,
        "memoria_mb_min": min(memorias) if memorias else None,
        "memoria_mb_media": round(sum(memorias) / len(memorias), 2) if memorias else None,
        "memoria_mb_max": max(memorias) if memorias else None,
        "frac_saturada_max": max(frac),
        "suma_bary_min": min(sumas),
        "suma_bary_max": max(sumas),
        "bytes": sum(d["bytes"] for d in por_vista.values()),
        "por_vista": por_vista,
        "errores": errores,
    }


def escribir_resumen(reporte: dict) -> None:
    with RESUMEN.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS_RESUMEN)
        w.writeheader()
        for lote in reporte["lotes"]:
            for vista, d in lote["por_vista"].items():
                w.writerow({
                    "lote": lote["carpeta"],
                    "resolucion": lote["resolucion"],
                    "vista": vista,
                    "pares": d["pares_csv"],
                    "png": d["png"],
                    "npy": d["npy"],
                    "errores": len(d["errores"]),
                    "niter_min": lote["niter_min"],
                    "niter_max": lote["niter_max"],
                    "niter_media": lote["niter_media"],
                    "frac_saturada_max": lote["frac_saturada_max"],
                    "tiempo_s_min": d["tiempo_s_min"],
                    "tiempo_s_media": d["tiempo_s_media"],
                    "tiempo_s_max": d["tiempo_s_max"],
                    "tiempo_s_total": d["tiempo_s_total"],
                    "memoria_mb_min": d["memoria_mb_min"],
                    "memoria_mb_media": d["memoria_mb_media"],
                    "memoria_mb_max": d["memoria_mb_max"],
                    "suma_bary_min": lote["suma_bary_min"],
                    "suma_bary_max": lote["suma_bary_max"],
                    "bytes": d["bytes"],
                })


def escribir_checksums() -> int:
    archivos = [p for p in LOTES_DIR.rglob("*") if p.is_file()]
    # No incluir el propio archivo de checksums ni reportes que cambian al correr,
    # ni artefactos de Python (__pycache__, .pyc).
    excluir = {CHECKSUMS, REPORTE, RESUMEN}
    archivos = [p for p in archivos
                if p not in excluir
                and "__pycache__" not in p.parts
                and p.suffix not in {".pyc", ".pyo"}]
    archivos.sort(key=lambda p: p.relative_to(LOTES_DIR).as_posix())
    with CHECKSUMS.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ruta", "bytes", "sha256"])
        for p in archivos:
            w.writerow([p.relative_to(LOTES_DIR).as_posix(),
                        p.stat().st_size, sha256_archivo(p)])
    return len(archivos)


def verificar_checksums() -> list[str]:
    problemas = []
    if not CHECKSUMS.exists():
        return [f"no existe {CHECKSUMS.name}; ejecute --checksums primero"]
    with CHECKSUMS.open(newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            ruta = LOTES_DIR / fila["ruta"]
            if not ruta.exists():
                problemas.append(f"falta {fila['ruta']}")
                continue
            if ruta.stat().st_size != int(fila["bytes"]):
                problemas.append(f"tamaño distinto: {fila['ruta']}")
                continue
            if sha256_archivo(ruta) != fila["sha256"]:
                problemas.append(f"sha256 distinto: {fila['ruta']}")
    return problemas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verifica integridad de los lotes v4 (224 px y 64 px).")
    ap.add_argument("--rapido", action="store_true",
                    help="No calcula la suma de cada NPY (solo shape/dtype).")
    ap.add_argument("--resumen", action="store_true",
                    help=f"Escribe {RESUMEN.name}.")
    ap.add_argument("--checksums", action="store_true",
                    help=f"Escribe {CHECKSUMS.name} con SHA-256 de cada archivo.")
    ap.add_argument("--verificar-checksums", action="store_true",
                    help=f"Verifica los SHA-256 de {CHECKSUMS.name}.")
    args = ap.parse_args(argv)

    if np is None:
        print("AVISO: numpy no está instalado; se omiten los controles NPY.",
              file=sys.stderr)

    manifiesto = None
    ruta_manifiesto = LOTES_DIR / "manifiesto_lotes.json"
    if ruta_manifiesto.exists():
        manifiesto = leer_json(ruta_manifiesto)

    lotes = [d for d in sorted(LOTES_DIR.iterdir())
             if d.is_dir() and (d / "estado_shards.csv").exists()]
    if not lotes:
        print(f"No se encontraron lotes en {LOTES_DIR}", file=sys.stderr)
        return 1

    resultados = []
    for carpeta in lotes:
        print(f"\n=== {carpeta.name} ===")
        datos = analizar_lote(carpeta, manifiesto, profundo=not args.rapido)
        resultados.append(datos)
        for vista, d in datos["por_vista"].items():
            print(f"  {vista}: {d['pares_csv']} pares | "
                  f"{d['png']} PNG | {d['npy']} NPY | "
                  f"{len(d['errores'])} errores")
            if d["errores"]:
                for e in d["errores"][:10]:
                    print(f"    - {e}")
        print(f"  total: {datos['pares_csv']} pares, "
              f"{datos['bytes'] / (1024 ** 2):.1f} MB")

    problemas_checksums: list[str] = []
    archivos_hasheados = None
    if args.checksums:
        archivos_hasheados = escribir_checksums()
        print(f"\nChecksums escritos: {archivos_hasheados} archivos")
    if args.verificar_checksums:
        problemas_checksums = verificar_checksums()
        if problemas_checksums:
            print(f"\nChecksums con {len(problemas_checksums)} problema(s):")
            for p in problemas_checksums[:10]:
                print(f"  - {p}")
        else:
            print("\nChecksums: todos los archivos coinciden.")

    total_errores = sum(len(l["errores"]) for l in resultados)
    reporte = {
        "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lotes_dir": LOTES_DIR.name,
        "profundo": not args.rapido,
        "total_pares": sum(l["pares_csv"] for l in resultados),
        "total_bytes": sum(l["bytes"] for l in resultados),
        "total_errores": total_errores,
        "ok": total_errores == 0 and not problemas_checksums,
        "checksums": {
            "archivo": CHECKSUMS.name,
            "archivos": archivos_hasheados,
            "verificados": args.verificar_checksums,
            "problemas": problemas_checksums,
        },
        "lotes": resultados,
    }
    REPORTE.write_text(json.dumps(reporte, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    if args.resumen:
        escribir_resumen(reporte)
        print(f"Resumen escrito: {RESUMEN}")

    print(f"\nReporte escrito: {REPORTE}")
    print("RESULTADO:", "OK" if reporte["ok"] else "CON PROBLEMAS")
    return 0 if reporte["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
