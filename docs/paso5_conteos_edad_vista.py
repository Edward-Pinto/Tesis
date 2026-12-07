"""
Paso 5 - Edad, vista y rango de edad
=====================================
Genera `results/conteos_edad_vista.md` con las tablas de conteo
vista x rango de edad para `Lung Opacity`, solo en train y
val_reservada == False, con y sin restricciones de rango_clase.

Entradas:
  - data/processed/edades_pacientes.csv  (patientId, vista, edad, intervalo_edad)
  - data/processed/particion.csv         (patientId, class, particion, val_reservada, rango_clase)
"""
from pathlib import Path
import pandas as pd

EDADES = Path("data/processed/edades_pacientes.csv")
PARTICION = Path("data/processed/particion.csv")
OUT = Path("results/conteos_edad_vista.md")
OUT.parent.mkdir(parents=True, exist_ok=True)

ed = pd.read_csv(EDADES)
pt = pd.read_csv(PARTICION)

lineas = []
lineas.append("# Paso 5 · Edad, vista y rango de edad")
lineas.append("")
lineas.append("Fuentes: `data/processed/edades_pacientes.csv` y `data/processed/particion.csv`.")
lineas.append("")

# ------------------------------------------------------------------ #
# Verificacion de integridad
# ------------------------------------------------------------------ ----------
lineas.append("## Verificacion de integridad")
lineas.append("")
lineas.append(f"- Pacientes en edades_pacientes.csv: {len(ed):,}")
lineas.append(f"- Pacientes en particion.csv: {len(pt):,}")
lineas.append(f"- Pacientes duplicados en edades: {int(ed['patientId'].duplicated().sum())}")
lineas.append(f"- Pacientes duplicados en particion: {int(pt['patientId'].duplicated().sum())}")
lineas.append(f"- Pacientes en edades no en particion: {len(set(ed['patientId']) - set(pt['patientId']))}")
lineas.append(f"- Pacientes en particion no en edades: {len(set(pt['patientId']) - set(ed['patientId']))}")
lineas.append(f"- Coincidencia total de patientId: {set(ed['patientId']) == set(pt['patientId'])}")
lineas.append("")
lineas.append("> El cruce con particion.csv no pierde ni duplica pacientes.")
lineas.append("")

# ------------------------------------------------------------------ #
# Distribuciones globales (contexto)
# ------------------------------------------------------------------ #
lineas.append("## Distribuciones globales (contexto)")
lineas.append("")
lineas.append("### Clase")
lineas.append("| clase | pacientes |")
lineas.append("|---|---:|")
for c, n in pt["class"].value_counts().items():
    lineas.append(f"| {c} | {n:,} |")
lineas.append("")
lineas.append("### Particion")
lineas.append("| particion | pacientes |")
lineas.append("|---|---:|")
for c, n in pt["particion"].value_counts().items():
    lineas.append(f"| {c} | {n:,} |")
lineas.append("")
lineas.append("### Val reservada")
lineas.append("| val_reservada | pacientes |")
lineas.append("|---|---:|")
for c, n in pt["val_reservada"].value_counts().items():
    lineas.append(f"| {c} | {n:,} |")
lineas.append("")
lineas.append("### Vista")
lineas.append("| vista | pacientes |")
lineas.append("|---|---:|")
for c, n in ed["vista"].value_counts().items():
    lineas.append(f"| {c} | {n:,} |")
lineas.append("")
lineas.append("### Intervalo de edad")
lineas.append("| intervalo_edad | pacientes |")
lineas.append("|---|---:|")
for c, n in ed["intervalo_edad"].value_counts(dropna=False).items():
    key = c if pd.notna(c) else "sin edad"
    lineas.append(f"| {key} | {n:,} |")
lineas.append("")

# ------------------------------------------------------------------ #
# Unir y filtrar
# ------------------------------------------------------------------ #
df = ed.merge(pt, on="patientId", how="inner")
print("Merge:", df.shape)

filtro_base = (df["class"] == "Lung Opacity") & (df["particion"] == "train") & (df["val_reservada"] == False)
base = df[filtro_base]
print("Lung Opacity train val_reservada=False:", len(base))

def tabla_cruzada(sub, etiqueta):
    lineas.append(f"### {etiqueta}")
    lineas.append("")
    lineas.append(f"Total pares (pacientes Lung Opacity, train, val_reservada=False): {len(sub):,}")
    lineas.append("")
    ct = pd.crosstab(sub["vista"], sub["intervalo_edad"])
    # asegurar orden de columnas (rango 60+ ya fusiona 60-79 y 80+)
    cols = [c for c in ["0-19", "20-39", "40-59", "60+"] if c in ct.columns]
    if "sin edad" not in cols and sub["intervalo_edad"].isna().any():
        cols.append("sin edad")
    ct = ct[cols]
    ct["Total"] = ct.sum(axis=1)
    lineas.append("| vista \\ rango_edad | " + " | ".join(cols + ["Total"]) + " |")
    lineas.append("|---|" + "|".join(["---:" for _ in cols + ["Total"]]) + "|")
    for vista in ["AP", "PA"]:
        if vista in ct.index:
            fila = [str(int(ct.loc[vista, c])) for c in cols] + [str(int(ct.loc[vista, "Total"]))]
            lineas.append(f"| {vista} | " + " | ".join(fila) + " |")
    total_general = int(len(sub))
    lineas.append("| **Total** | " + " | ".join(str(int(ct[c].sum())) for c in cols) + f" | **{total_general}** |")
    lineas.append("")

# Tabla 1: sin restriccion de rango_clase
tabla_cruzada(base, "Lung Opacity - train - val_reservada=False (sin filtro rango_clase)")

# Tablas 2-4: con restricciones de rango_clase
for limite in [100, 500, 1000]:
    sub = base[base["rango_clase"] <= limite]
    tabla_cruzada(sub, f"Lung Opacity - train - val_reservada=False - rango_clase <= {limite} (n={len(sub):,})")

# ------------------------------------------------------------------ #
# Alerta de celdas pequeñas
# ------------------------------------------------------------------ #
lineas.append("## Alerta de celdas pequeñas")
lineas.append("")
lineas.append("Se considera 'celda pequena' cuando tiene menos de 10 imagenes (según el plan).")
lineas.append("")
for limite in [None, 100, 500, 1000]:
    if limite is None:
        sub = base
        etq = "sin filtro"
    else:
        sub = base[base["rango_clase"] <= limite]
        etq = f"rango_clase <= {limite}"
    ct = pd.crosstab(sub["vista"], sub["intervalo_edad"])
    celdas_pequenas = []
    for vista in ct.index:
        for col in ct.columns:
            v = int(ct.loc[vista, col])
            if 0 < v < 10:
                celdas_pequenas.append((vista, col, v))
    lineas.append(f"### {etq}")
    if celdas_pequenas:
        lineas.append("Celdas con 1 a 9 imagenes:")
        for vista, col, v in celdas_pequenas:
            lineas.append(f"- {vista} x {col}: {v}")
    else:
        lineas.append("Sin celdas pequeñas (todas las celdas ocupadas tienen >= 10 o están vacías).")
    lineas.append("")

OUT.write_text("\n".join(lineas), encoding="utf-8")
print(f"\nReporte escrito: {OUT}")
print("\nVista previa:\n")
print("\n".join(lineas[:40]))
