"""
crear_paneles_ciegos.py
=======================
Arma los paneles de la inspección visual CIEGA (paso 4 del plan).

Para cada par de results/inspeccion_visual/pares.csv se genera un panel
    [ Fuente A | Fuente B | X | Y ]
donde X e Y son el baricentro y el promedio euclidiano en posición aleatoria
(semilla fija). Los paneles se barajan y se nombran de forma anónima.

Salidas (dentro de --salida, por defecto results/inspeccion_visual/ciega):
    paneles/panel_001.png ...        <- lo único que ven quienes califican
    calificacion_<nombre>.csv        <- una planilla por calificador
    INSTRUCCIONES.md                 <- rúbrica y cómo leer el panel
    CLAVE_NO_ABRIR/clave.csv         <- qué era X e Y en cada panel (NO abrir hasta terminar)

Uso típico (desde la raíz del proyecto):
    python src/inspeccion/crear_paneles_ciegos.py --calificadores Edward Santiago

Solo neumonía (40 de las 120 filas):
    python src/inspeccion/crear_paneles_ciegos.py --clases "Lung Opacity" \
        --calificadores Edward Santiago

Puntos críticos del formato (verificados contra la estructura descrita):
  * Las imágenes viven en imagenes/<VISTA>_<RES>/ ; NO se usan figuras/ ni contactos/
    porque traen rótulos que revelan el método.
  * Las fuentes usan slug del patientId (todo lo no alfanumérico -> "_").
  * Las sintéticas se indexan por grupo_idx = par_id - 1 (dentro de cada vista×resolución).
  * PNG gris 8 bits; no se reaplica CLAHE ni se lee DICOM.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

# --------------------------------------------------------------------------- #
# Constantes de diseño del panel
# --------------------------------------------------------------------------- #
LADO = 224          # todas las teselas se llevan a 224×224 para que los paneles sean homogéneos
SEPARACION = 6      # px entre teselas
ENCABEZADO = 18     # px de banda superior con las letras A, B, X, Y
GRIS_FONDO = 40     # fondo (uint8)
ETIQUETAS = ("A", "B", "X", "Y")   # rótulos neutros: no revelan el método

COLUMNAS_CALIFICACION = [
    "panel",
    "preferida",                 # X / Y / empate
    "contorno_doble_X",          # 0 / 1
    "contorno_doble_Y",          # 0 / 1
    "anatomia_plausible_X",      # 1 a 3
    "anatomia_plausible_Y",      # 1 a 3
    "artefactos",                # ninguno / halo / ruido / borde duplicado / otro
    "comentario",
    "calificador",
    "fecha",
]


# --------------------------------------------------------------------------- #
# Utilidades de rutas
# --------------------------------------------------------------------------- #
def slug(texto: str) -> str:
    """Igual que io_utils.slug: todo lo no alfanumérico -> '_'."""
    return re.sub(r"[^0-9A-Za-z]", "_", str(texto))


def grupo_idx_de(par_id: str) -> int:
    """AP_224_001 -> 0 ; AP_224_030 -> 29  (grupo_idx = par_id - 1)."""
    return int(str(par_id).rsplit("_", 1)[-1]) - 1


def rutas_del_par(raiz_imgs: Path, fila: pd.Series) -> dict[str, Path]:
    base = raiz_imgs / f"{fila['vista']}_{int(fila['resolucion'])}"
    g = grupo_idx_de(fila["par_id"])
    return {
        "fuente_a": base / f"fuente_{slug(fila['img_a'])}.png",
        "fuente_b": base / f"fuente_{slug(fila['img_b'])}.png",
        "baricentro": base / f"baricentro_g{g:04d}.png",
        "euclidiano": base / f"euclidiano_g{g:04d}.png",
    }


def cargar_tesela(ruta: Path) -> Image.Image:
    """Carga PNG gris 8 bits y lo lleva a LADO×LADO (mismo remuestreo para todas)."""
    im = Image.open(ruta).convert("L")
    if im.size != (LADO, LADO):
        im = im.resize((LADO, LADO), Image.BICUBIC)
    return im


# --------------------------------------------------------------------------- #
# Construcción de un panel
# --------------------------------------------------------------------------- #
def construir_panel(fuente_a, fuente_b, img_x, img_y) -> Image.Image:
    ancho = 4 * LADO + 3 * SEPARACION
    alto = ENCABEZADO + LADO
    lienzo = Image.new("L", (ancho, alto), GRIS_FONDO)
    dib = ImageDraw.Draw(lienzo)
    for i, (im, et) in enumerate(zip((fuente_a, fuente_b, img_x, img_y), ETIQUETAS)):
        x0 = i * (LADO + SEPARACION)
        lienzo.paste(im, (x0, ENCABEZADO))
        dib.text((x0 + LADO // 2 - 3, 4), et, fill=230)
    return lienzo


# --------------------------------------------------------------------------- #
# Programa principal
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="results/inspeccion_visual",
                    help="Carpeta que contiene pares.csv e imagenes/")
    ap.add_argument("--pares", default=None, help="Ruta a pares.csv (por defecto <base>/pares.csv)")
    ap.add_argument("--salida", default=None, help="Carpeta de salida (por defecto <base>/ciega)")
    ap.add_argument("--semilla", type=int, default=20261207)
    ap.add_argument("--n-repetidos", type=int, default=10,
                    help="Paneles repetidos con X e Y intercambiados (consistencia del calificador)")
    ap.add_argument("--clases", nargs="*", default=None,
                    help='Filtrar por clase, p. ej. --clases "Lung Opacity"')
    ap.add_argument("--resoluciones", nargs="*", type=int, default=None,
                    help="Filtrar por resolución, p. ej. --resoluciones 224")
    ap.add_argument("--calificadores", nargs="+", default=["calificador1", "calificador2"],
                    help="Una planilla de calificación por nombre")
    ap.add_argument("--sobrescribir", action="store_true", help="Permite reescribir una salida existente")
    args = ap.parse_args()

    base = Path(args.base)
    ruta_pares = Path(args.pares) if args.pares else base / "pares.csv"
    raiz_imgs = base / "imagenes"
    salida = Path(args.salida) if args.salida else base / "ciega"
    dir_paneles = salida / "paneles"
    dir_clave = salida / "CLAVE_NO_ABRIR"

    if dir_paneles.exists() and any(dir_paneles.iterdir()) and not args.sobrescribir:
        sys.exit(f"[!] {dir_paneles} ya tiene paneles. Use --sobrescribir si de verdad quiere regenerarlos "
                 f"(cambiaría la clave y anularía las calificaciones ya hechas).")

    # ---- leer pares -------------------------------------------------------- #
    pares = pd.read_csv(ruta_pares, encoding="utf-8-sig")
    requeridas = {"par_id", "vista", "resolucion", "clase", "img_a", "img_b", "peso_a", "peso_b"}
    faltan = requeridas - set(pares.columns)
    if faltan:
        sys.exit(f"[!] pares.csv no tiene las columnas: {sorted(faltan)}")

    if args.clases:
        pares = pares[pares["clase"].isin(args.clases)]
    if args.resoluciones:
        pares = pares[pares["resolucion"].isin(args.resoluciones)]
    pares = pares.reset_index(drop=True)
    if pares.empty:
        sys.exit("[!] Tras filtrar no quedan pares.")
    print(f"Pares a procesar: {len(pares)}")

    # ---- verificar que existen TODOS los archivos antes de empezar ---------- #
    faltantes = []
    rutas = {}
    for _, f in pares.iterrows():
        r = rutas_del_par(raiz_imgs, f)
        rutas[f["par_id"]] = r
        faltantes += [str(p) for p in r.values() if not p.exists()]
    if faltantes:
        print("[!] Archivos que no existen (primeros 15):")
        for p in faltantes[:15]:
            print("   ", p)
        sys.exit(f"[!] Faltan {len(faltantes)} archivos. Revise slug / grupo_idx / rutas.")

    # ---- asignar X/Y al azar y elegir repetidos ----------------------------- #
    rng = np.random.default_rng(args.semilla)
    registros = []   # una entrada por panel (incluye repetidos)
    for _, f in pares.iterrows():
        x_es_bary = bool(rng.integers(0, 2))
        registros.append({"fila": f, "x_es_bary": x_es_bary, "es_repetido": False, "panel_original_par": ""})

    n_rep = min(args.n_repetidos, len(pares))
    idx_rep = rng.choice(len(pares), size=n_rep, replace=False) if n_rep > 0 else []
    for i in idx_rep:
        base_reg = registros[int(i)]
        registros.append({
            "fila": base_reg["fila"],
            "x_es_bary": not base_reg["x_es_bary"],      # X e Y intercambiados
            "es_repetido": True,
            "panel_original_par": base_reg["fila"]["par_id"],
        })

    # ---- barajar y numerar -------------------------------------------------- #
    orden = rng.permutation(len(registros))
    registros = [registros[int(i)] for i in orden]

    dir_paneles.mkdir(parents=True, exist_ok=True)
    dir_clave.mkdir(parents=True, exist_ok=True)

    clave_filas = []
    for n, reg in enumerate(registros, start=1):
        f = reg["fila"]
        r = rutas[f["par_id"]]
        a, b = cargar_tesela(r["fuente_a"]), cargar_tesela(r["fuente_b"])
        bary, euc = cargar_tesela(r["baricentro"]), cargar_tesela(r["euclidiano"])
        x, y = (bary, euc) if reg["x_es_bary"] else (euc, bary)

        nombre = f"panel_{n:03d}"
        construir_panel(a, b, x, y).save(dir_paneles / f"{nombre}.png")   # sin metadatos de texto

        clave_filas.append({
            "panel": nombre,
            "vista": f["vista"],
            "resolucion": int(f["resolucion"]),
            "par_id": f["par_id"],
            "grupo_idx": grupo_idx_de(f["par_id"]),
            "clase": f["clase"],
            "img_a": f["img_a"],
            "img_b": f["img_b"],
            "peso_a": f["peso_a"],
            "peso_b": f["peso_b"],
            "cual_es_X": "baricentro" if reg["x_es_bary"] else "euclidiano",
            "cual_es_Y": "euclidiano" if reg["x_es_bary"] else "baricentro",
            "es_repetido": reg["es_repetido"],
            "intercambiado": reg["es_repetido"],
            "par_repetido_de": reg["panel_original_par"],
            "semilla": args.semilla,
        })

    pd.DataFrame(clave_filas).to_csv(dir_clave / "clave.csv", index=False, encoding="utf-8-sig")

    # ---- planillas de calificación (una por calificador) -------------------- #
    paneles_ids = [c["panel"] for c in clave_filas]
    for nombre in args.calificadores:
        plantilla = pd.DataFrame({c: "" for c in COLUMNAS_CALIFICACION}, index=range(len(paneles_ids)))
        plantilla["panel"] = paneles_ids
        plantilla["calificador"] = nombre
        plantilla.to_csv(salida / f"calificacion_{nombre}.csv", index=False, encoding="utf-8-sig")

    # ---- instrucciones ------------------------------------------------------ #
    (salida / "INSTRUCCIONES.md").write_text(INSTRUCCIONES, encoding="utf-8")

    print(f"\nListo: {len(registros)} paneles en {dir_paneles}")
    print(f"       ({len(pares)} pares + {n_rep} repetidos con X/Y intercambiados)")
    print(f"Planillas: {', '.join('calificacion_' + n + '.csv' for n in args.calificadores)}")
    print(f"Clave (NO abrir hasta terminar de calificar): {dir_clave / 'clave.csv'}")


INSTRUCCIONES = """# Inspección visual ciega — instrucciones

Cada panel muestra cuatro radiografías de izquierda a derecha:

| A | B | X | Y |
|---|---|---|---|
| fuente real 1 | fuente real 2 | sintética 1 | sintética 2 |

X e Y son dos imágenes generadas a partir de A y B. **No se dice cuál técnica produjo cada una.**
La asignación de X e Y es aleatoria y cambia de un panel a otro.

## Reglas
1. Califiquen **por separado** y **sin conversar** durante la calificación.
2. Vayan en el orden de la planilla (los paneles ya están barajados).
3. No abran `CLAVE_NO_ABRIR/clave.csv` hasta que ambos terminen.
4. Algunos paneles aparecen dos veces con X e Y invertidos: no intenten recordar la respuesta anterior.
5. Es una inspección preliminar **no clínica**.

## Qué anotar por panel
| Columna | Valores |
|---|---|
| `preferida` | `X`, `Y` o `empate` (cuál se ve más como una radiografía real y plausible) |
| `contorno_doble_X`, `contorno_doble_Y` | `1` si se ven estructuras duplicadas (p. ej. dos juegos de clavículas o costillas superpuestas), `0` si no |
| `anatomia_plausible_X`, `anatomia_plausible_Y` | `1` poco plausible, `2` aceptable, `3` muy plausible |
| `artefactos` | `ninguno`, `halo`, `ruido`, `borde duplicado` u `otro` |
| `comentario` | texto libre (opcional) |
| `fecha` | fecha de la calificación |

## Qué mirar
Costillas, silueta cardiaca, diafragma, clavículas, bordes duplicados, halos y ruido amplificado.
Comparen X e Y entre sí y también con A y B.
"""


if __name__ == "__main__":
    main()
