"""
analisis_inspeccion_ciega.py
============================
Ejecuta el paso 4.3 Analisis de la inspeccion visual ciega (plan de tesis).

Lee: clave.csv, calificacion_calificador1/2.csv, terciles_inspeccion.csv
Escribe: RESULTADOS_CIEGOS.md + analisis_desanonimizado.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
def cohen_kappa_manual(a, b):
    """Kappa de Cohen para dos vectores de mismas etiquetas."""
    a = np.asarray(a)
    b = np.asarray(b)
    labels = np.unique(np.concatenate([a, b]))
    Po = np.mean(a == b)
    # Probabilidad esperada por azar
    Pe = 0.0
    for lab in labels:
        pa = np.mean(a == lab)
        pb = np.mean(b == lab)
        Pe += pa * pb
    if Pe == 1.0:
        return 1.0
    return (Po - Pe) / (1 - Pe)

BASE = Path("results/inspeccion_visual/ciega")

# ------------------------------------------------------------------ #
# 1. Cargar datos
# ------------------------------------------------------------------ #
clave = pd.read_csv(BASE / "CLAVE_NO_ABRIR" / "clave.csv", encoding="utf-8-sig")
c1 = pd.read_csv(BASE / "calificacion_calificador1.csv", encoding="utf-8-sig")
c2 = pd.read_csv(BASE / "calificacion_calificador2.csv", encoding="utf-8-sig")

cal = c1.merge(c2, on="panel", suffixes=("_c1", "_c2"))

df = cal.merge(
    clave[["panel", "vista", "resolucion", "par_id", "clase",
           "cual_es_X", "cual_es_Y", "es_repetido", "par_repetido_de"]],
    on="panel", how="left"
)

assert df["cual_es_X"].isna().sum() == 0, "Faltan mapeos en la clave"

# ------------------------------------------------------------------ #
# 2. Mapear preferida (X/Y/empate) a metodo real (baricentro / euclidiano)
# ------------------------------------------------------------------ #
def mapear_preferida(row, suf):
    p = str(row[f"preferida_{suf}"]).strip().lower()
    if p == "empate":
        return "empate"
    if p == "x":
        return row["cual_es_X"]
    if p == "y":
        return row["cual_es_Y"]
    return np.nan

df["pref_c1_metodo"] = df.apply(lambda r: mapear_preferida(r, "c1"), axis=1)
df["pref_c2_metodo"] = df.apply(lambda r: mapear_preferida(r, "c2"), axis=1)

# ------------------------------------------------------------------ #
# 3. Analisis principal: solo pares NO repetidos
# ------------------------------------------------------------------ #
df_nr = df[~df["es_repetido"]].copy()
N = len(df_nr)
print(f"Pares unicos (no repetidos): {N}")

# ------------------------------------------------------------------ #
# 4. Tasas de preferencia con IC 95% bootstrap
# ------------------------------------------------------------------ #
def boot_prop(series, metodo, n_boot=5000, seed=42, alpha=0.05):
    vals = (series == metodo).astype(float).values
    n = len(vals)
    rng = np.random.default_rng(seed)
    boots = [rng.choice(vals, size=n, replace=True).mean() for _ in range(n_boot)]
    lo = np.percentile(boots, 100 * alpha / 2)
    hi = np.percentile(boots, 100 * (1 - alpha / 2))
    return vals.mean(), lo, hi

lineas = []
lineas.append("# Resultados inspeccion visual ciega (Paso 4.3 — Analisis)")
lineas.append("")
lineas.append("Generado automaticamente desde `results/inspeccion_visual/ciega/`.")
lineas.append("Inspeccion preliminar **no clinica**. La validacion clinica queda fuera del alcance.")
lineas.append("")
lineas.append(f"## Diseno")
lineas.append(f"- Pares unicos evaluados: {N} (de 120 originales + 10 repetidos con X/Y invertido)")
lineas.append(f"- Calificadores: 2 (ciego, sin hablar entre ellos durante la calificacion)")
lineas.append(f"- Metodos en cada panel: baricentro de Wasserstein vs promedio euclidiano (X/Y aleatorio)")
lineas.append("")
lineas.append("---")
lineas.append("## 1. Tasa de preferencia global")
lineas.append("")
lineas.append("| Calificador | Metodo | N preferido | % | IC 95% |")
lineas.append("|---|---|---|---|---|")

res_global = {}
for label, col in [("Calificador 1", "pref_c1_metodo"), ("Calificador 2", "pref_c2_metodo")]:
    vc = df_nr[col].value_counts()
    res_global[label] = {}
    for m in ["baricentro", "euclidiano", "empate"]:
        k = int(vc.get(m, 0))
        pct = k / N * 100
        mean, lo, hi = boot_prop(df_nr[col], m)
        res_global[label][m] = (k, pct, mean, lo, hi)
        lineas.append(f"| {label} | {m} | {k} | {pct:.1f}% | [{lo:.3f}, {hi:.3f}] |")

lineas.append("")
lineas.append("> Interpretacion: el porcentaje se lee sobre el metodo que ocupa X o Y en cada panel;")
lineas.append("> como la asignacion fue aleatoria, las tasas son directamente comparables entre tecnicas.")
lineas.append("")

# ------------------------------------------------------------------ #
# 5. Kappa de Cohen
# ------------------------------------------------------------------ #
lineas.append("## 2. Acuerdo entre calificadores (kappa de Cohen)")
lineas.append("")
mask = df_nr["pref_c1_metodo"].notna() & df_nr["pref_c2_metodo"].notna()
n_acord = mask.sum()
k = cohen_kappa_manual(df_nr.loc[mask, "pref_c1_metodo"], df_nr.loc[mask, "pref_c2_metodo"])
n_igual = int((df_nr.loc[mask, "pref_c1_metodo"] == df_nr.loc[mask, "pref_c2_metodo"]).sum())
pct_igual = n_igual / n_acord * 100
lineas.append(f"- Pares con ambas calificaciones: {n_acord}")
lineas.append(f"- Kappa de Cohen: **{k:.3f}**")
lineas.append(f"- Acuerdo directo: {n_igual}/{n_acord} = **{pct_igual:.1f}%**")

def kappa_interpretacion(k):
    if k < 0: return "pobre (peor que al azar)"
    if k < 0.20: return "ligeramente mejor que al azar"
    if k < 0.40: return "justo"
    if k < 0.60: return "moderado"
    if k < 0.80: return "sustancial"
    return "casi perfecto"

lineas.append(f"- Interpretacion (Landis & Koch): **{kappa_interpretacion(k)}**")
lineas.append("")
ct = pd.crosstab(df_nr.loc[mask, "pref_c1_metodo"], df_nr.loc[mask, "pref_c2_metodo"])
lineas.append("Tabla de contingencia (cal1 x cal2):")
lineas.append("```")
lineas.append(ct.to_string())
lineas.append("```")
lineas.append("")

# ------------------------------------------------------------------ #
# 6. Consistencia en paneles repetidos
# ------------------------------------------------------------------ #
lineas.append("## 3. Consistencia en paneles repetidos (X/Y intercambiado)")
lineas.append("")
conteos_par = df.groupby("par_id").size()
pares_con_rep = [pid for pid, c in conteos_par.items() if c == 2]
n_pares_rep = len(pares_con_rep)
lineas.append(f"- Pares mostrados dos veces (con X/Y invertido): {n_pares_rep}")
lineas.append("")
lineas.append("| Calificador | Pares consistentes | Total pares | % consistente |")
lineas.append("|---|---|---|---|")

res_rep = {}
for label, col in [("Calificador 1", "pref_c1_metodo"), ("Calificador 2", "pref_c2_metodo")]:
    consistentes = 0
    inconsistentes_detalle = []
    for pid in pares_con_rep:
        grupo = df[df["par_id"] == pid]
        prefs = grupo[col].values
        if len(prefs) == 2 and pd.notna(prefs[0]) and pd.notna(prefs[1]) and prefs[0] == prefs[1]:
            consistentes += 1
        else:
            inconsistentes_detalle.append((pid, prefs[0] if len(prefs) > 0 else None,
                                           prefs[1] if len(prefs) > 1 else None))
    pct = consistentes / n_pares_rep * 100 if n_pares_rep > 0 else 0.0
    res_rep[label] = (consistentes, n_pares_rep, pct)
    lineas.append(f"| {label} | {consistentes} | {n_pares_rep} | {pct:.1f}% |")
    if inconsistentes_detalle:
        lineas.append(f"  Detalle no consistentes ({label}):")
        for pid, p1, p2 in inconsistentes_detalle:
            lineas.append(f"    - {pid}: {p1} vs {p2}")

lineas.append("")
lineas.append("> Un par es consistente si el calificador elige el mismo metodo en ambas")
lineas.append("> presentaciones (aunque X/Y esten intercambiados).")
lineas.append("")

# ------------------------------------------------------------------ #
# 7. Contorno doble por metodo
# ------------------------------------------------------------------ #
lineas.append("## 4. Tasa de contorno doble por metodo")
lineas.append("")
lineas.append("| Calificador | Metodo | N con contorno doble | Total | Tasa |")
lineas.append("|---|---|---|---|---|")

res_cd = {}
for cal_suf in ["c1", "c2"]:
    cd_x = f"contorno_doble_X_{cal_suf}"
    cd_y = f"contorno_doble_Y_{cal_suf}"
    label = "Calificador 1" if cal_suf == "c1" else "Calificador 2"
    for metodo in ["baricentro", "euclidiano"]:
        vals = []
        for _, row in df_nr.iterrows():
            es_x = row["cual_es_X"] == metodo
            v = row[cd_x] if es_x else row[cd_y]
            try:
                vals.append(float(v))
            except (ValueError, TypeError):
                pass
        arr = np.array(vals)
        tasa = arr.mean() if len(arr) > 0 else np.nan
        n_doble = int((arr == 1).sum()) if len(arr) > 0 else 0
        res_cd[(label, metodo)] = (n_doble, len(arr), tasa)
        lineas.append(f"| {label} | {metodo} | {n_doble} | {len(arr)} | {tasa:.3f} |")

lineas.append("")
lineas.append("> La tasa se calcula tomando el valor de contorno_doble del metodo que ocupa X o Y")
lineas.append("> en cada panel, segun la clave desanonimizada.")
lineas.append("")

# ------------------------------------------------------------------ #
# 8. Por vista / resolucion
# ------------------------------------------------------------------ #
lineas.append("## 5. Resultado por vista y resolucion (Calificador 1)")
lineas.append("")
lineas.append("| Vista | Res | N | Baricentro % | Euclidiano % | Empate % |")
lineas.append("|---|---|---|---|---|---|")

res_vista = {}
for (vista, res_), grupo in df_nr.groupby(["vista", "resolucion"]):
    n = len(grupo)
    vc = grupo["pref_c1_metodo"].value_counts()
    b = int(vc.get("baricentro", 0))
    e = int(vc.get("euclidiano", 0))
    t = int(vc.get("empate", 0))
    res_vista[(vista, res_)] = (n, b/n*100, e/n*100, t/n*100)
    lineas.append(f"| {vista} | {res_} | {n} | {b/n*100:.1f}% | {e/n*100:.1f}% | {t/n*100:.1f}% |")

lineas.append("")
# Kappa por vista
lineas.append("### Kappa por vista")
lineas.append("")
lineas.append("| Vista | Kappa | Acuerdo directo |")
lineas.append("|---|---|---|")
for vista, grupo in df_nr.groupby("vista"):
    maskv = grupo["pref_c1_metodo"].notna() & grupo["pref_c2_metodo"].notna()
    if maskv.sum() > 0:
        kv = cohen_kappa_manual(grupo.loc[maskv, "pref_c1_metodo"], grupo.loc[maskv, "pref_c2_metodo"])
        ac = int((grupo.loc[maskv, "pref_c1_metodo"] == grupo.loc[maskv, "pref_c2_metodo"]).sum())
        lineas.append(f"| {vista} | {kv:.3f} | {ac}/{maskv.sum()} ({ac/maskv.sum()*100:.1f}%) |")
lineas.append("")

# ------------------------------------------------------------------ #
# 9. Por tercil de similitud
# ------------------------------------------------------------------ #
lineas.append("## 6. Resultado por tercil de similitud entre fuentes (Calificador 1)")
lineas.append("")
terc = pd.read_csv("results/inspeccion_visual/terciles_inspeccion.csv", encoding="utf-8-sig")
df_t = df_nr.merge(terc[["par_id", "tercil", "ssim_fuentes_ab"]], on="par_id", how="left")
n_sin_tercil = df_t["tercil"].isna().sum()
lineas.append(f"- Pares sin asignacion de tercil: {n_sin_tercil}")
lineas.append("")
lineas.append("| Tercil | N | Similitud fuentes (mean) | Baricentro % | Euclidiano % | Empate % |")
lineas.append("|---|---|---|---|---|---|")

res_terc = {}
for tercil in ["T1_baja_sim", "T2_media_sim", "T3_alta_sim"]:
    grupo = df_t[df_t["tercil"] == tercil]
    if len(grupo) == 0:
        continue
    n = len(grupo)
    ssim_m = grupo["ssim_fuentes_ab"].mean()
    vc = grupo["pref_c1_metodo"].value_counts()
    b = int(vc.get("baricentro", 0))
    e = int(vc.get("euclidiano", 0))
    t = int(vc.get("empate", 0))
    res_terc[tercil] = (n, ssim_m, b/n*100, e/n*100, t/n*100)
    lineas.append(f"| {tercil} | {n} | {ssim_m:.3f} | {b/n*100:.1f}% | {e/n*100:.1f}% | {t/n*100:.1f}% |")

lineas.append("")
lineas.append("> Fuente de similitud: `results/inspeccion_visual/terciles_inspeccion.csv` (Paso 3).")
lineas.append("")

# ------------------------------------------------------------------ #
# 10. Conclusiones
# ------------------------------------------------------------------ #
lineas.append("## 7. Interpretacion y conclusiones")
lineas.append("")

b1 = res_global["Calificador 1"]["baricentro"][1]
e1 = res_global["Calificador 1"]["euclidiano"][1]
b2 = res_global["Calificador 2"]["baricentro"][1]
e2 = res_global["Calificador 2"]["euclidiano"][1]

lineas.append(f"- **Calificador 1**: prefiere baricentro en {b1:.1f}% vs euclidiano en {e1:.1f}%.")
lineas.append(f"- **Calificador 2**: prefiere baricentro en {b2:.1f}% vs euclidiano en {e2:.1f}%.")
lineas.append(f"- **Acuerdo entre calificadores**: kappa {k:.3f} ({kappa_interpretacion(k)}), acuerdo directo {pct_igual:.1f}%.")
lineas.append(f"- **Consistencia en repetidos**: C1 {res_rep['Calificador 1'][2]:.1f}%, C2 {res_rep['Calificador 2'][2]:.1f}%.")
lineas.append("")

# Contorno doble resumen
cd_bary_c1 = res_cd[("Calificador 1", "baricentro")]
cd_euc_c1 = res_cd[("Calificador 1", "euclidiano")]
lineas.append(f"- **Contorno doble (C1)**: baricentro {cd_bary_c1[2]:.3f} ({cd_bary_c1[0]}/{cd_bary_c1[1]}) vs euclidiano {cd_euc_c1[2]:.3f} ({cd_euc_c1[0]}/{cd_euc_c1[1]}).")
lineas.append("")

lineas.append("> **Nota:** es una inspeccion preliminar no clinica. El criterio de paso para escalar")
lineas.append("> se define con el director (Paso 7). La validacion clinica queda fuera del alcance.")
lineas.append("")

# ------------------------------------------------------------------ #
# Escribir reporte
# ------------------------------------------------------------------ -*-
out_md = Path("results/inspeccion_visual/RESULTADOS_CIEGOS.md")
out_md.write_text("\n".join(lineas), encoding="utf-8")
print(f"\nReporte escrito: {out_md}")

# Guardar desanonimizado
df_out = df.copy()
df_out.to_csv(BASE / "analisis_desanonimizado.csv", index=False, encoding="utf-8-sig")
print(f"Desanonimizado guardado: {BASE / 'analisis_desanonimizado.csv'}")

# Imprimir resumen rapido por consola
print("\n" + "="*60)
print("RESUMEN EJECUTIVO")
print("="*60)
print(f"Preferencia C1: baricentro {b1:.1f}% | euclidiano {e1:.1f}% | empate {res_global['Calificador 1']['empate'][1]:.1f}%")
print(f"Preferencia C2: baricentro {b2:.1f}% | euclidiano {e2:.1f}% | empate {res_global['Calificador 2']['empate'][1]:.1f}%")
print(f"Kappa: {k:.3f} | Acuerdo directo: {pct_igual:.1f}%")
print(f"Contorno doble C1: baricentro {cd_bary_c1[2]:.3f} | euclidiano {cd_euc_c1[2]:.3f}")
print(f"Consistencia repetidos: C1 {res_rep['Calificador 1'][2]:.1f}% | C2 {res_rep['Calificador 2'][2]:.1f}%")
