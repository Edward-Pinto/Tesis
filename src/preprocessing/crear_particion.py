"""Paso 1 del plan: crear split base 70/30 con val_reservada y rango_clase.

Genera data/processed/particion.csv. No se debe regenerar una vez creado.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "rsna_dataset" / "stage_2_detailed_class_info.csv"
OUT_CSV = ROOT / "data" / "processed" / "particion.csv"


def stratified_split(df: pd.DataFrame, test_size: float, seed: int):
    """Split estratificado por clase sin depender de sklearn."""
    rng = np.random.default_rng(seed)
    train_idx = []
    test_idx = []
    for _, g in df.groupby("class"):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size))
        # Garantizar que ambos lados queden no vacíos cuando hay datos suficientes.
        n_test = min(max(n_test, 1), len(idx) - 1) if len(idx) > 1 else 0
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    return df.loc[train_idx].copy(), df.loc[test_idx].copy()


def main() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"No existe el CSV de entrada: {RAW_CSV}")
    if OUT_CSV.exists():
        raise FileExistsError(
            f"{OUT_CSV} ya existe. El plan indica no regenerar la partición; "
            "bórralo manualmente solo si estás seguro."
        )

    df = pd.read_csv(RAW_CSV).drop_duplicates("patientId").reset_index(drop=True)

    # Verificación: una sola clase por paciente.
    nclass = df.groupby("patientId")["class"].nunique()
    bad = nclass[nclass > 1]
    if not bad.empty:
        raise ValueError(f"Pacientes con más de una clase: {bad.index.tolist()}")

    # Split base 70/30 estratificado por clase, semilla 42.
    train, test = stratified_split(df, test_size=0.30, seed=SEED)
    train = train.assign(particion="train")
    test = test.assign(particion="test", val_reservada=False, rango_clase=-1)

    # Validación reservada: 15% del entrenamiento, estratificada, semilla 42.
    _, val_part = stratified_split(train, test_size=0.15, seed=SEED)
    train["val_reservada"] = train["patientId"].isin(set(val_part["patientId"]))

    # Rango aleatorio dentro de cada clase (solo train no reservado).
    rng = np.random.default_rng(SEED)
    train["rango_clase"] = -1
    for _, g in train[~train["val_reservada"]].groupby("class"):
        perm = rng.permutation(len(g)) + 1
        train.loc[g.index, "rango_clase"] = perm

    out = pd.concat([train, test], ignore_index=True)
    out = out[["patientId", "class", "particion", "val_reservada", "rango_clase"]]
    out = out.sort_values(["particion", "class", "patientId"]).reset_index(drop=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    verificar(out)
    print(f"Escrito: {OUT_CSV}")
    print(out.groupby(["particion", "class"]).size())


def verificar(out: pd.DataFrame) -> None:
    # 3.4: intersección vacía entre particiones.
    parts = {p: set(g["patientId"]) for p, g in out.groupby("particion")}
    ids_train = parts.get("train", set())
    ids_test = parts.get("test", set())
    assert ids_train.isdisjoint(ids_test), "Intersección train/test no vacía"

    # 3.4: suma igual a pacientes únicos.
    raw = pd.read_csv(RAW_CSV).drop_duplicates("patientId")
    assert len(out) == raw["patientId"].nunique(), "Conteo total no coincide"
    assert out["patientId"].nunique() == len(out), "patientId duplicado en salida"

    # 3.4: proporciones de clase similares.
    totals = out["class"].value_counts(normalize=True).sort_index()
    for p, g in out.groupby("particion"):
        props = g["class"].value_counts(normalize=True).sort_index()
        diff = (props - totals).abs()
        print(f"Proporciones {p}:\n{props}")
        assert (diff < 0.02).all(), f"Desbalance inesperado en {p}: {diff}"

    # 3.5: val_reservada verdadero => rango_clase -1
    reserved = out["val_reservada"]
    assert (out.loc[reserved, "rango_clase"] == -1).all(), "Reservados con rango"
    # 3.5: test => val_reservada False, rango_clase -1
    test_rows = out["particion"] == "test"
    assert (~out.loc[test_rows, "val_reservada"]).all(), "Test con val_reservada"
    assert (out.loc[test_rows, "rango_clase"] == -1).all(), "Test con rango"

    # 3.5: rangos dentro de cada clase, sin repetir, de 1 a n.
    eligible = out[(out["particion"] == "train") & (~out["val_reservada"])]
    for cls, g in eligible.groupby("class"):
        ranks = sorted(g["rango_clase"].tolist())
        expected = list(range(1, len(g) + 1))
        assert ranks == expected, f"Rangos inválidos en clase {cls}"

    print("Verificaciones OK")


if __name__ == "__main__":
    main()
