#!/usr/bin/env python3
"""
Arma la "carpeta de augmentation para el modelo": los manifiestos CSV de las
cuatro versiones del conjunto de entrenamiento del anteproyecto, más la
validación y el test, que son FIJOS y solo contienen imágenes reales.

  base         originales de train                         (sin aumento)
  tradicional  base + N imágenes de la rama tradicional    (ROS clásico)
  baricentro   base + N baricentros de Wasserstein
  combinado    base + N baricentros con transformaciones clásicas

Las tres versiones aumentadas suman EXACTAMENTE el mismo N de imágenes sintéticas
(mismo presupuesto), para que la comparación sea justa.

Además verifica que NINGUNA imagen sintética provenga de una radiografía de test
ni de la reserva de validación (fuga de datos). Si encuentra una, aborta.

Uso (desde la raíz del repo):
  python src/augmentation/construir_datasets.py
Todos los directorios tienen valores por defecto; ver --help.

Salida (data/modelo/manifiestos/):
  base_train.csv  tradicional_train.csv  baricentro_train.csv  combinado_train.csv
  val.csv  test.csv  resumen.json
Columnas: ruta, id, clase, origen, particion  (rutas relativas a --raiz, con '/')
"""
import argparse
import json
import os
import random
from pathlib import Path

import pandas as pd

VERSIONES_SINTETICAS = ("tradicional", "baricentro", "combinado")


def rel(ruta: Path, raiz: Path) -> str:
    return Path(os.path.relpath(Path(ruta).resolve(), raiz.resolve())).as_posix()


def indexar_pngs(directorio: Path) -> dict:
    """{patientId: ruta} de los PNG bajo `directorio`, incluidas subcarpetas (AP/, PA/, ...)."""
    idx = {}
    for f in Path(directorio).rglob("*.png"):
        idx.setdefault(f.stem, f)
    return idx


def filas_reales(df: pd.DataFrame, reales: Path, raiz: Path, particion: str, idx: dict = None) -> pd.DataFrame:
    idx = idx if idx is not None else {}
    out = pd.DataFrame({
        "ruta": [rel(idx.get(pid, reales / f"{pid}.png"), raiz) for pid in df["patientId"].astype(str)],
        "id": df["patientId"].astype(str).values,
        "clase": df["class"].values,
        "origen": "real",
        "particion": particion,
    })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raiz", type=Path, default=Path("."))
    ap.add_argument("--particion", type=Path, default=Path("data/processed/particion.csv"))
    ap.add_argument("--reales", type=Path, default=Path("data/modelo/reales"),
                    help="Carpeta con los PNG reales <patientId>.png (la salida de convertir_dicom_a_png.py); "
                         "se busca también en subcarpetas")
    ap.add_argument("--baricentros", type=Path, nargs="+", default=[Path("lotes/lotes_v4")],
                    help="Directorio(s) del lote (lotes/lotes_v4 = 224 px, lotes/lotes_v4_64px = 64 px)")
    ap.add_argument("--pares", type=Path, default=Path("data/processed/manifiesto_pares_v4.csv"))
    ap.add_argument("--ros", type=Path, default=Path("data/modelo/aumentadas_ros"))
    ap.add_argument("--combinado", type=Path, default=Path("data/modelo/aumentadas_combinado"))
    ap.add_argument("--salida", type=Path, default=Path("data/modelo/manifiestos"))
    ap.add_argument("--n", type=int, default=None,
                    help="N sintéticas por versión. Por defecto, el mínimo disponible entre las versiones presentes")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--permitir-faltantes", action="store_true",
                    help="Descarta reales cuyo PNG no existe (solo para pruebas)")
    a = ap.parse_args()
    raiz = a.raiz

    # ---- reales: train / val / test -------------------------------------------
    part = pd.read_csv(a.particion)
    val = part["val_reservada"].astype(str).str.lower().eq("true")
    train_df = part[(part["particion"] == "train") & ~val]
    val_df = part[(part["particion"] == "train") & val]
    test_df = part[part["particion"] == "test"]
    permitidos_train = set(train_df["patientId"].astype(str))

    idx_reales = indexar_pngs(a.reales)
    if not idx_reales:
        raise SystemExit(f"No hay PNG en --reales={a.reales}. Apunta a la carpeta que deja convertir_dicom_a_png.py")
    reales = {
        "train": filas_reales(train_df, a.reales, raiz, "train", idx_reales),
        "val": filas_reales(val_df, a.reales, raiz, "val", idx_reales),
        "test": filas_reales(test_df, a.reales, raiz, "test", idx_reales),
    }
    for k, df in reales.items():
        existe = df["ruta"].map(lambda r: (raiz / r).exists())
        faltan = int((~existe).sum())
        if faltan:
            msg = f"[{k}] faltan {faltan} de {len(df)} PNG reales en {a.reales}"
            if not a.permitir_faltantes:
                raise SystemExit(msg + ". Revisa --reales (los PNG deben llamarse <patientId>.png).")
            print("AVISO:", msg, "-> se descartan")
            reales[k] = df[existe].reset_index(drop=True)

    # ---- baricentros + verificación de fuga -----------------------------------
    sinteticas = {}
    bar_png = []
    for d_ in a.baricentros:
        bar_png += sorted(Path(d_).rglob("imagenes/*.png")) or sorted(Path(d_).rglob("*.png"))
    bar_png = sorted(set(bar_png))
    pares = None
    if a.pares.exists():
        pares = pd.read_csv(a.pares).set_index("pair_id")
    else:
        print(f"AVISO: no existe {a.pares}; no se puede verificar fuga en baricentros")

    def fuentes_de_par(pair_id):
        r = pares.loc[pair_id]
        return [str(r["img_a"]), str(r["img_b"])]

    def verificar_par(pair_id, contexto):
        if pares is None:
            return
        if pair_id not in pares.index:
            raise SystemExit(f"[{contexto}] el par {pair_id} no está en {a.pares}")
        malas = [i for i in fuentes_de_par(pair_id) if i not in permitidos_train]
        if malas:
            raise SystemExit(f"FUGA en {contexto}: el par {pair_id} usa fuentes fuera de train: {malas}")

    if bar_png:
        filas = []
        for f in bar_png:
            verificar_par(f.stem, "baricentros")
            filas.append({"ruta": rel(f, raiz), "id": f.stem, "clase": "Lung Opacity",
                          "origen": "baricentro", "particion": "train"})
        sinteticas["baricentro"] = pd.DataFrame(filas)
    else:
        print(f"AVISO: no hay baricentros en {a.baricentros}")

    # ---- tradicional (ROS) y combinado ----------------------------------------
    for nombre, directorio in (("tradicional", a.ros), ("combinado", a.combinado)):
        man = directorio / "manifiesto.csv"
        if not man.exists():
            print(f"AVISO: no existe {man}; versión '{nombre}' omitida")
            continue
        m = pd.read_csv(man)
        for o in m["origen"].astype(str):
            if nombre == "tradicional":
                if o not in permitidos_train:
                    raise SystemExit(f"FUGA en tradicional: la fuente {o} no está en train")
            else:
                verificar_par(o, "combinado")
        sinteticas[nombre] = pd.DataFrame({
            "ruta": [rel(directorio / "imagenes" / f, raiz) for f in m["archivo"]],
            "id": m["archivo"].str.replace(".png", "", regex=False),
            "clase": m["clase"] if "clase" in m else "Lung Opacity",
            "origen": nombre, "particion": "train"})

    if not sinteticas:
        raise SystemExit("No hay ninguna versión sintética disponible")

    # ---- mismo N en las tres versiones ----------------------------------------
    n = a.n if a.n else min(len(v) for v in sinteticas.values())
    rng = random.Random(a.semilla)
    for nombre, df in list(sinteticas.items()):
        if len(df) < n:
            raise SystemExit(f"'{nombre}' tiene {len(df)} imágenes y se piden {n}")
        if len(df) > n:
            idx = sorted(rng.sample(range(len(df)), n))
            sinteticas[nombre] = df.iloc[idx].reset_index(drop=True)

    # ---- escribir ---------------------------------------------------------------
    a.salida.mkdir(parents=True, exist_ok=True)
    cols = ["ruta", "id", "clase", "origen", "particion"]
    resumen = {"n_sinteticas_por_version": n, "semilla": a.semilla}
    base = reales["train"]
    base[cols].to_csv(a.salida / "base_train.csv", index=False)
    resumen["base_train"] = base["clase"].value_counts().to_dict()
    for nombre, df in sinteticas.items():
        tot = pd.concat([base, df], ignore_index=True)
        tot[cols].to_csv(a.salida / f"{nombre}_train.csv", index=False)
        resumen[f"{nombre}_train"] = tot["clase"].value_counts().to_dict()
    reales["val"][cols].to_csv(a.salida / "val.csv", index=False)
    reales["test"][cols].to_csv(a.salida / "test.csv", index=False)
    resumen["val"] = reales["val"]["clase"].value_counts().to_dict()
    resumen["test"] = reales["test"]["clase"].value_counts().to_dict()
    (a.salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nManifiestos en {a.salida}  (N sintéticas por versión = {n})")
    for k, v in resumen.items():
        if isinstance(v, dict):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
