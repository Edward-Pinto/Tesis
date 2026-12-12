#!/usr/bin/env python3
"""
Arma la "carpeta de augmentation para el modelo": los manifiestos CSV de las
cuatro versiones del conjunto de entrenamiento del anteproyecto, más la
validación y el test, que son FIJOS y solo contienen imágenes reales.

  base         radiografías reales de train                (sin aumento)
  tradicional  base + copias con aumento clásico de las reales de las 3 clases
  baricentro   base + baricentros de Wasserstein           (sin aumento clásico)
  combinado    tradicional + baricentros con aumento clásico

Diseño factorial: dos factores (¿se agregan baricentros? ¿se aplica aumento clásico?).
El aumento clásico se aplica a TODO lo que entra en la versión (reales de las tres clases
y baricentros), de modo que su huella no delata la clase por sí sola. `combinado` contiene
exactamente a `tradicional` más los baricentros aumentados, así la diferencia entre ambas
aísla el aporte de Wasserstein. Cantidades: --n-reales (copias de reales) y --n-bar
(baricentros); por defecto, todo lo disponible. Los conteos quedan en resumen.json.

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
    ap.add_argument("--n-reales", type=int, default=None,
                    help="Copias aumentadas de reales a usar (def.: todas las de --ros)")
    ap.add_argument("--n-bar", type=int, default=None,
                    help="Baricentros a usar, tanto sin aumento como aumentados (def.: todos los disponibles)")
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

    # ---- copias aumentadas: de reales (ros) y de baricentros (combinado) ------------
    aug = {}
    for nombre, directorio in (("aug_real", a.ros), ("aug_baricentro", a.combinado)):
        man = directorio / "manifiesto.csv"
        if not man.exists():
            print(f"AVISO: no existe {man}; se omite '{nombre}'")
            continue
        m = pd.read_csv(man)
        for o in m["origen"].astype(str):
            if nombre == "aug_real":
                if o not in permitidos_train:
                    raise SystemExit(f"FUGA en aug_real: la fuente {o} no está en train (sin la reserva de val)")
            else:
                verificar_par(o, "aug_baricentro")
        aug[nombre] = pd.DataFrame({
            "ruta": [rel(directorio / "imagenes" / f, raiz) for f in m["archivo"]],
            "id": m["archivo"].str.replace(".png", "", regex=False),
            "clase": m["clase"] if "clase" in m else "Lung Opacity",
            "origen": nombre, "particion": "train"})

    rng = random.Random(a.semilla)

    def muestrear(df, n, etiqueta):
        if n is None or n == len(df):
            return df
        if n > len(df):
            raise SystemExit(f"'{etiqueta}' tiene {len(df)} imágenes y se piden {n}")
        return df.iloc[sorted(rng.sample(range(len(df)), n))].reset_index(drop=True)

    # mismos baricentros (mismos índices) en la versión sin aumento y en la aumentada
    if a.n_bar is not None:
        if "baricentro" in sinteticas:
            sinteticas["baricentro"] = muestrear(sinteticas["baricentro"], a.n_bar, "baricentro")
        if "aug_baricentro" in aug:
            aug["aug_baricentro"] = muestrear(aug["aug_baricentro"], a.n_bar, "aug_baricentro")
    if "aug_real" in aug:
        aug["aug_real"] = muestrear(aug["aug_real"], a.n_reales, "aug_real")

    # versiones finales
    if "aug_real" in aug:
        sinteticas["tradicional"] = aug["aug_real"]
    if "aug_baricentro" in aug:
        if "aug_real" in aug:
            sinteticas["combinado"] = pd.concat([aug["aug_real"], aug["aug_baricentro"]], ignore_index=True)
        else:
            print("AVISO: no hay reales aumentadas (--ros); 'combinado' solo tendrá baricentros aumentados")
            sinteticas["combinado"] = aug["aug_baricentro"]
    if not sinteticas:
        raise SystemExit("No hay ninguna versión sintética disponible")
    n_info = {"aug_real": len(aug.get("aug_real", [])),
              "baricentro": len(sinteticas.get("baricentro", [])),
              "aug_baricentro": len(aug.get("aug_baricentro", []))}

    # ---- escribir ---------------------------------------------------------------
    a.salida.mkdir(parents=True, exist_ok=True)
    cols = ["ruta", "id", "clase", "origen", "particion"]
    resumen = {"imagenes_agregadas": n_info, "semilla": a.semilla}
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

    print(f"\nManifiestos en {a.salida}  (imágenes agregadas a base: {n_info})")
    for k, v in resumen.items():
        if isinstance(v, dict):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
