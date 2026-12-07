#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Paso 7 del plan: generar ``data/processed/manifiesto_pares.csv``.

El manifiesto se construye ANTES de calcular baricentros. Cada fila es un par
de imágenes de la MISMA clase, MISMA vista y MISMO intervalo etario. Solo se
usan imágenes de ``train`` con ``val_reservada == False``; las distribuciones
de entrada son los ``.npy`` del paso 7 ya ganador por vista:

* AP -> ``step_7/gamma/AP/datos``
* PA -> ``step_7/invertida/PA/datos``

La edad se lee de los DICOM de ``step_1/Todas/<vista>`` (``PatientAge``) y se
guarda en una tabla auxiliar para no volver a recorrer los DICOM. Los
intervalos son 0-19, 20-39, 40-59 y 60+ (se fusionaron 60-79 y 80+ para evitar
celdas pequeñas). Las imágenes sin edad válida se excluyen y se reportan.

La proporción por defecto es 1:1 (un par por imagen real elegible en cada
grupo nivel/clase/vista/intervalo). Se puede pedir 2:1 con ``--proporcion 2:1``.
La cuota es ACUMULATIVA: los pares ya generados en N=100 cuentan para la cuota
de N=500, y en N=500 solo se generan los pares nuevos necesarios para llegar a
la proporción objetivo sobre las imágenes con ``rango_clase <= 500``. Los pares
no se repiten entre niveles: un par usado en N=100 no vuelve a aparecer en
N=500 ni en N=1000.

Uso
---
    python src/preprocessing/generar_manifiesto_pares.py
    python src/preprocessing/generar_manifiesto_pares.py --recalcular-edades
    python src/preprocessing/generar_manifiesto_pares.py --proporcion 2:1
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Permite importar el helper de pesos aunque ``src`` no sea un paquete.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baricentro_pipeline.io_utils import generar_pesos, slug  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"

PARTICION_CSV = PROC / "particion.csv"
EDADES_CSV = PROC / "edades_pacientes.csv"
MANIFEST_CSV = PROC / "manifiesto_pares.csv"
REPORTE_JSON = PROC / "manifiesto_pares_reporte.json"
DONE_TXT = PROC / "paso7_DONE.txt"
FAIL_TXT = PROC / "paso7_FAIL.txt"

FINAL = PROC / "Final_preprocessed"
DICOM_DIRS = {
    "AP": FINAL / "step_1" / "Todas" / "AP",
    "PA": FINAL / "step_1" / "Todas" / "PA",
}
# Variantes ganadoras del grid search v3 (ver paso 6).
NPY_DIRS = {
    "AP": FINAL / "step_7" / "gamma" / "AP" / "datos",
    "PA": FINAL / "step_7" / "invertida" / "PA" / "datos",
}

NIVELES_DEFAULT = [100, 500, 1000]
SEED_DEFAULT = 42
PROPORCION_DEFAULT = "1:1"
PESO_MIN = 0.2
ESTADO_INICIAL = "pendiente"

INTERVALOS = [
    (0, 20, "0-19"),
    (20, 40, "20-39"),
    (40, 60, "40-59"),
    (60, np.inf, "60+"),
]
ETIQUETAS_INTERVALO = [name for _, _, name in INTERVALOS]
VALID_INTERVALOS = set(ETIQUETAS_INTERVALO)

CODIGO_CLASE = {
    "Lung Opacity": "LO",
    "No Lung Opacity / Not Normal": "NON",
    "Normal": "NM",
}
FACTOR_PROPORCION = {"1:1": 1, "2:1": 2}

COLUMNAS_MANIFESTO = [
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
]

AGE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([YMWD])?\s*$", re.IGNORECASE)


def parse_patient_age(raw) -> float | None:
    """Convierte el ``PatientAge`` de DICOM a años. Devuelve None si no es válido."""
    if raw is None:
        return None
    texto = str(raw).strip()
    if not texto:
        return None
    m = AGE_RE.match(texto)
    if m is None:
        return None
    valor = float(m.group(1))
    sufijo = (m.group(2) or "Y").upper()
    factor = {"Y": 1.0, "M": 1.0 / 12.0, "W": 1.0 / 52.1429, "D": 1.0 / 365.25}[sufijo]
    edad = valor * factor
    if not np.isfinite(edad) or edad < 0 or edad > 120:
        return None
    return round(float(edad), 2)


def intervalo_de_edad(edad: float | None) -> str | None:
    if edad is None or not np.isfinite(edad) or edad < 0:
        return None
    for lo, hi, nombre in INTERVALOS:
        if lo <= edad < hi:
            return nombre
    return None


def etiqueta_intervalo(intervalo: str) -> str:
    return "E" + slug(intervalo)


def extraer_edades(edades_csv: Path) -> pd.DataFrame:
    """Lee ``PatientAge`` de todos los DICOM y guarda la tabla auxiliar."""
    import pydicom

    warnings.filterwarnings("ignore", category=UserWarning, module="pydicom")

    filas = []
    total = sum(len(list(carpeta.glob("*.dcm"))) for carpeta in DICOM_DIRS.values())
    procesados = 0
    for vista, carpeta in DICOM_DIRS.items():
        if not carpeta.is_dir():
            raise FileNotFoundError(f"No existe la carpeta de DICOM: {carpeta}")
        for ruta in sorted(carpeta.glob("*.dcm")):
            ds = pydicom.dcmread(
                str(ruta),
                stop_before_pixels=True,
                specific_tags=["PatientAge"],
            )
            edad = parse_patient_age(getattr(ds, "PatientAge", None))
            filas.append(
                {
                    "patientId": ruta.stem,
                    "vista": vista,
                    "edad": edad,
                    "intervalo_edad": intervalo_de_edad(edad),
                }
            )
            procesados += 1
            if procesados % 2000 == 0 or procesados == total:
                print(f"  edades leídas: {procesados}/{total}", flush=True)

    edades = pd.DataFrame(filas).sort_values(["vista", "patientId"]).reset_index(drop=True)
    edades_csv.parent.mkdir(parents=True, exist_ok=True)
    edades.to_csv(edades_csv, index=False, encoding="utf-8")
    print(f"Tabla de edades escrita: {edades_csv}")
    return edades


def cargar_edades(edades_csv: Path, recalcular: bool) -> pd.DataFrame:
    if edades_csv.exists() and not recalcular:
        edades = pd.read_csv(
            edades_csv,
            dtype={"patientId": str, "vista": str, "intervalo_edad": str},
        )
        esperadas = {
            "patientId",
            "vista",
            "edad",
            "intervalo_edad",
        }
        if not esperadas.issubset(edades.columns):
            raise ValueError(f"{edades_csv} no tiene las columnas {sorted(esperadas)}")
        ids_cache = set(edades["patientId"].astype(str))
        ids_dicom = {
            f.stem
            for carpeta in DICOM_DIRS.values()
            for f in carpeta.glob("*.dcm")
        }
        if ids_cache != ids_dicom:
            raise ValueError(
                f"{edades_csv} no cubre exactamente los DICOM "
                f"(cache={len(ids_cache)}, dicom={len(ids_dicom)}). "
                "Vuelve a correr con --recalcular-edades."
            )
        print(f"Tabla de edades reutilizada: {edades_csv}")
    else:
        edades = extraer_edades(edades_csv)

    edades["patientId"] = edades["patientId"].astype(str)
    edades["vista"] = edades["vista"].astype(str)
    edades["edad"] = pd.to_numeric(edades["edad"], errors="coerce")
    edades["intervalo_edad"] = edades["intervalo_edad"].astype(str).str.strip()
    edades.loc[
        ~edades["intervalo_edad"].isin(VALID_INTERVALOS),
        "intervalo_edad",
    ] = np.nan
    return edades


def bool_columna(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "t"})


def construir_base(edades: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    particion = pd.read_csv(PARTICION_CSV, dtype={"patientId": str})
    particion["patientId"] = particion["patientId"].astype(str)
    particion["val_reservada"] = bool_columna(particion["val_reservada"])
    particion["rango_clase"] = pd.to_numeric(particion["rango_clase"], errors="coerce")

    df = particion.merge(
        edades[["patientId", "vista", "edad", "intervalo_edad"]],
        on="patientId",
        how="left",
        validate="one_to_one",
    )
    def _tiene_npy(pid: str, vista) -> bool:
        if not isinstance(vista, str) or vista not in NPY_DIRS:
            return False
        return (NPY_DIRS[vista] / f"{pid}.npy").exists()

    df["tiene_npy"] = [
        _tiene_npy(pid, vista)
        for pid, vista in zip(df["patientId"], df["vista"])
    ]

    base = df[
        (df["particion"] == "train")
        & (~df["val_reservada"])
        & (df["rango_clase"] > 0)
        & (df["intervalo_edad"].notna())
        & (df["tiene_npy"])
    ].copy()
    base["rango_clase"] = base["rango_clase"].astype(int)

    info = df.set_index("patientId")[
        [
            "class",
            "particion",
            "val_reservada",
            "rango_clase",
            "vista",
            "intervalo_edad",
        ]
    ].to_dict("index")
    return base, info


def generar_pares(
    base: pd.DataFrame,
    niveles: list[int],
    proporcion: str,
    semilla: int,
) -> tuple[pd.DataFrame, list[dict]]:
    factor = FACTOR_PROPORCION[proporcion]
    usados: set[tuple[str, str]] = set()
    # Un par generado en N=100 sigue perteneciendo al mismo grupo
    # (clase, vista, intervalo) en N=500 y N=1000: cuenta para la cuota acumulada.
    usados_grupo: dict[tuple[str, str, str], set[tuple[str, str]]] = {}
    filas: list[dict] = []
    cupos: list[dict] = []

    for nivel in niveles:
        for clase in sorted(base["class"].unique()):
            for vista in sorted(base["vista"].unique()):
                for intervalo in ETIQUETAS_INTERVALO:
                    grupo = base[
                        (base["rango_clase"] <= nivel)
                        & (base["class"] == clase)
                        & (base["vista"] == vista)
                        & (base["intervalo_edad"] == intervalo)
                    ]
                    ids = sorted(grupo["patientId"].tolist())
                    rango_por_id = dict(
                        zip(grupo["patientId"], grupo["rango_clase"].astype(int))
                    )
                    clave_grupo = (clase, vista, intervalo)
                    pares_previos = len(usados_grupo.get(clave_grupo, set()))
                    objetivo = len(ids) * factor
                    cupo = max(0, objetivo - pares_previos)

                    if cupo == 0 or len(ids) < 2:
                        cupos.append(
                            dict(
                                nivel_n=nivel,
                                clase=clase,
                                vista=vista,
                                intervalo_edad=intervalo,
                                imagenes=len(ids),
                                objetivo_acumulado=objetivo,
                                pares_previos=pares_previos,
                                cupo=cupo if len(ids) >= 2 else 0,
                                pares_generados=0,
                                deficit=cupo if len(ids) < 2 else 0,
                                candidatos_disponibles=0,
                            )
                        )
                        continue

                    rng = random.Random(
                        f"{semilla}|pares|{nivel}|{clase}|{vista}|{intervalo}"
                    )
                    candidatos = [
                        (a, b)
                        for i, a in enumerate(ids)
                        for b in ids[i + 1 :]
                        if (a, b) not in usados
                    ]
                    rng.shuffle(candidatos)
                    elegidos = candidatos[:cupo]

                    tag_clase = CODIGO_CLASE.get(clase, slug(clase))
                    tag_intervalo = etiqueta_intervalo(intervalo)
                    for idx, (a, b) in enumerate(elegidos, start=1):
                        pair_id = (
                            f"N{nivel:04d}_{tag_clase}_{vista}_{tag_intervalo}_{idx:04d}"
                        )
                        rng_pesos = random.Random(f"{semilla}|pesos|{pair_id}")
                        w = generar_pesos(2, "aleatorios", PESO_MIN, rng_pesos)
                        peso_a = round(float(w[0]), 6)
                        peso_b = round(1.0 - peso_a, 6)
                        ra = int(rango_por_id[a])
                        rb = int(rango_por_id[b])
                        filas.append(
                            {
                                "pair_id": pair_id,
                                "img_a": a,
                                "img_b": b,
                                "rango_a": ra,
                                "rango_b": rb,
                                "rango_max": max(ra, rb),
                                "nivel_n": int(nivel),
                                "clase": clase,
                                "vista": vista,
                                "peso_a": peso_a,
                                "peso_b": peso_b,
                                "semilla_par": f"{semilla}|{pair_id}",
                                "estado": ESTADO_INICIAL,
                            }
                        )
                        usados.add((a, b))
                        usados_grupo.setdefault(clave_grupo, set()).add((a, b))

                    cupos.append(
                        dict(
                            nivel_n=nivel,
                            clase=clase,
                            vista=vista,
                            intervalo_edad=intervalo,
                            imagenes=len(ids),
                            objetivo_acumulado=objetivo,
                            pares_previos=pares_previos,
                            cupo=cupo,
                            pares_generados=len(elegidos),
                            deficit=cupo - len(elegidos),
                            candidatos_disponibles=len(candidatos),
                        )
                    )

    manifest = pd.DataFrame(filas, columns=COLUMNAS_MANIFESTO)
    if not manifest.empty:
        manifest = manifest.sort_values(
            ["nivel_n", "clase", "vista", "pair_id"]
        ).reset_index(drop=True)
    return manifest, cupos


def verificar(
    manifest: pd.DataFrame,
    base: pd.DataFrame,
    info: dict,
    niveles: list[int],
) -> dict:
    errores: list[str] = []
    chequeos: dict[str, bool | int] = {}

    if list(manifest.columns) != COLUMNAS_MANIFESTO:
        errores.append(
            f"Esquema incorrecto: {list(manifest.columns)} != {COLUMNAS_MANIFESTO}"
        )
    if manifest.empty:
        errores.append("El manifiesto quedó vacío.")

    ids_por_nivel = {
        nivel: set(
            base.loc[base["rango_clase"] <= nivel, "patientId"].astype(str)
        )
        for nivel in niveles
    }

    claves = []
    pair_ids = []
    for i, r in manifest.iterrows():
        a, b = str(r.img_a), str(r.img_b)
        nivel = int(r.nivel_n)
        claves.append((min(a, b), max(a, b)))
        pair_ids.append(str(r.pair_id))

        if a == b:
            errores.append(f"Fila {i}: img_a == img_b ({a}).")
        if a not in info or b not in info:
            errores.append(f"Fila {i}: id no presente en partición ({a}, {b}).")
            continue
        ia, ib = info[a], info[b]

        if ia["particion"] != "train" or ib["particion"] != "train":
            errores.append(f"Fila {i}: imagen de test en el par {r.pair_id}.")
        if bool(ia["val_reservada"]) or bool(ib["val_reservada"]):
            errores.append(f"Fila {i}: imagen de validación reservada en {r.pair_id}.")
        if ia["vista"] != ib["vista"] or ia["vista"] != r.vista:
            errores.append(f"Fila {i}: vista inconsistente en {r.pair_id}.")
        if ia["class"] != ib["class"] or ia["class"] != r.clase:
            errores.append(f"Fila {i}: clase inconsistente en {r.pair_id}.")
        if ia["intervalo_edad"] != ib["intervalo_edad"]:
            errores.append(f"Fila {i}: intervalo etario distinto en {r.pair_id}.")
        if pd.isna(ia["intervalo_edad"]):
            errores.append(f"Fila {i}: edad inválida en {r.pair_id}.")

        ra, rb = int(r.rango_a), int(r.rango_b)
        if ra != int(ia["rango_clase"]) or rb != int(ib["rango_clase"]):
            errores.append(f"Fila {i}: rango_a/rango_b incorrectos en {r.pair_id}.")
        if int(r.rango_max) != max(ra, rb):
            errores.append(f"Fila {i}: rango_max incorrecto en {r.pair_id}.")
        if max(ra, rb) > nivel:
            errores.append(f"Fila {i}: rango > nivel_n en {r.pair_id}.")
        if a not in ids_por_nivel.get(nivel, set()) or b not in ids_por_nivel.get(nivel, set()):
            errores.append(f"Fila {i}: imagen fuera del subconjunto N={nivel}.")

        ruta_a = NPY_DIRS.get(r.vista, Path("")) / f"{a}.npy"
        ruta_b = NPY_DIRS.get(r.vista, Path("")) / f"{b}.npy"
        if not ruta_a.exists() or not ruta_b.exists():
            errores.append(f"Fila {i}: falta .npy del paso 7 para {r.pair_id}.")

        pa, pb = float(r.peso_a), float(r.peso_b)
        if not (PESO_MIN <= pa <= 1.0 - PESO_MIN + 1e-12):
            errores.append(f"Fila {i}: peso_a fuera de [0.2, 0.8] en {r.pair_id}.")
        if not (PESO_MIN <= pb <= 1.0 - PESO_MIN + 1e-12):
            errores.append(f"Fila {i}: peso_b fuera de [0.2, 0.8] en {r.pair_id}.")
        if abs(pa + pb - 1.0) > 1e-6:
            errores.append(f"Fila {i}: pesos no suman 1 en {r.pair_id}.")
        if nivel not in niveles:
            errores.append(f"Fila {i}: nivel_n={nivel} no previsto.")

    if len(set(pair_ids)) != len(pair_ids):
        errores.append("Hay pair_id repetidos.")
    if len(set(claves)) != len(claves):
        errores.append("Hay pares de imágenes repetidos (incluyendo entre niveles).")

    chequeos["pares"] = int(len(manifest))
    chequeos["pair_ids_unicos"] = int(len(set(pair_ids)))
    chequeos["pares_unicos"] = int(len(set(claves)))
    chequeos["niveles"] = [int(n) for n in sorted(manifest["nivel_n"].unique())]
    chequeos["errores"] = len(errores)

    return {"errores": errores, "chequeos": chequeos}


def construir_reporte(
    edades: pd.DataFrame,
    base: pd.DataFrame,
    manifest: pd.DataFrame,
    cupos: list[dict],
    niveles: list[int],
    proporcion: str,
    semilla: int,
    verificacion: dict,
) -> dict:
    por_nivel_clase = []
    for nivel in niveles:
        for clase in sorted(base["class"].unique()):
            imagenes = int(
                len(base[(base["rango_clase"] <= nivel) & (base["class"] == clase)])
            )
            pares = int(
                (
                    (manifest["nivel_n"] <= nivel)
                    & (manifest["clase"] == clase)
                ).sum()
            )
            por_nivel_clase.append(
                dict(
                    nivel_n=nivel,
                    clase=clase,
                    imagenes_elegibles=imagenes,
                    pares_acumulados=pares,
                    proporcion_efectiva=round(pares / imagenes, 3) if imagenes else None,
                )
            )

    edad_validas = edades["intervalo_edad"].notna().sum()
    sin_npy = sum(
        not (NPY_DIRS.get(vista, Path("")) / f"{pid}.npy").exists()
        for pid, vista in zip(edades["patientId"], edades["vista"])
    )
    return {
        "generado": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "semilla": semilla,
            "niveles": niveles,
            "proporcion": proporcion,
            "factor_pares_por_imagen": FACTOR_PROPORCION[proporcion],
            "cuota": "acumulativa: los pares de niveles anteriores cuentan para el objetivo del nivel actual",
            "peso_min": PESO_MIN,
            "estado_inicial": ESTADO_INICIAL,
            "intervalos": ETIQUETAS_INTERVALO,
            "criterio_emparejamiento": "misma clase, misma vista y mismo intervalo etario",
            "fuentes_npy": {v: str(p) for v, p in NPY_DIRS.items()},
            "fuentes_dicom": {v: str(p) for v, p in DICOM_DIRS.items()},
        },
        "edades": {
            "filas_dicom": int(len(edades)),
            "con_edad_valida": int(edad_validas),
            "sin_edad_valida": int(len(edades) - edad_validas),
            "por_intervalo": {
                k: int(v)
                for k, v in sorted(
                    Counter(edades["intervalo_edad"].dropna().astype(str)).items()
                )
            },
            "por_vista": {
                v: int(n) for v, n in sorted(Counter(edades["vista"]).items())
            },
        },
        "elegibilidad": {
            "imagenes_train_no_reservadas_con_npy_y_edad": int(len(base)),
            "por_vista": {
                v: int(n) for v, n in sorted(Counter(base["vista"]).items())
            },
            "por_clase": {
                c: int(n) for c, n in sorted(Counter(base["class"]).items())
            },
            "sin_npy": int(sin_npy),
        },
        "cupos": cupos,
        "por_nivel_clase": por_nivel_clase,
        "verificacion": verificacion,
    }


def escribir_marcador(exito: bool, mensaje: str) -> None:
    if exito:
        DONE_TXT.write_text(mensaje + "\n", encoding="utf-8")
        if FAIL_TXT.exists():
            FAIL_TXT.unlink()
    else:
        FAIL_TXT.write_text(mensaje + "\n", encoding="utf-8")
        if DONE_TXT.exists():
            DONE_TXT.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--niveles", nargs="+", type=int, default=NIVELES_DEFAULT)
    parser.add_argument("--semilla", type=int, default=SEED_DEFAULT)
    parser.add_argument(
        "--proporcion",
        choices=sorted(FACTOR_PROPORCION),
        default=PROPORCION_DEFAULT,
        help="Pares por imagen real elegible (default: 1:1).",
    )
    parser.add_argument(
        "--recalcular-edades",
        action="store_true",
        help="Ignora la tabla de edades guardada y vuelve a leer los DICOM.",
    )
    parser.add_argument("--edades-csv", type=Path, default=EDADES_CSV)
    parser.add_argument("--salida", type=Path, default=MANIFEST_CSV)
    parser.add_argument("--reporte", type=Path, default=REPORTE_JSON)
    args = parser.parse_args()

    niveles = sorted(set(int(n) for n in args.niveles if n > 0))
    if not niveles:
        raise SystemExit("ERROR: --niveles debe incluir al menos un entero positivo.")

    if not PARTICION_CSV.exists():
        raise FileNotFoundError(f"No existe {PARTICION_CSV}")
    for vista, carpeta in NPY_DIRS.items():
        if not carpeta.is_dir():
            raise FileNotFoundError(f"No existe {carpeta} (paso 7, vista {vista})")

    print("Cargando edades...")
    edades = cargar_edades(args.edades_csv, args.recalcular_edades)
    base, info = construir_base(edades)
    print(
        f"Imágenes elegibles (train, no reservadas, con edad y .npy): {len(base)}"
    )

    print(f"Generando pares {args.proporcion} para N={niveles}...")
    manifest, cupos = generar_pares(base, niveles, args.proporcion, args.semilla)
    verificacion = verificar(manifest, base, info, niveles)
    reporte = construir_reporte(
        edades,
        base,
        manifest,
        cupos,
        niveles,
        args.proporcion,
        args.semilla,
        verificacion,
    )

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.reporte.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.salida, index=False, encoding="utf-8")
    args.reporte.write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if verificacion["errores"]:
        mensaje = (
            "PASO 7 FALLÓ. Errores:\n  - " + "\n  - ".join(verificacion["errores"])
        )
        escribir_marcador(False, mensaje)
        raise SystemExit(mensaje)

    escribir_marcador(
        True,
        f"Paso 7 OK: {len(manifest)} pares; "
        f"N={niveles}; proporción={args.proporcion}; semilla={args.semilla}",
    )

    print(f"Manifiesto escrito: {args.salida} ({len(manifest)} pares)")
    print(f"Reporte escrito: {args.reporte}")
    print("Verificación OK")
    print(manifest.groupby(["nivel_n", "clase", "vista"]).size())
    print(f"Cupo incremental solicitado: {sum(c['cupo'] for c in cupos)}")
    print(f"Déficit acumulado por grupos pequeños: {sum(c['deficit'] for c in cupos)}")


if __name__ == "__main__":
    main()
