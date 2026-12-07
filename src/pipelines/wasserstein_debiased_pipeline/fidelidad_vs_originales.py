# -*- coding: utf-8 -*-
"""fidelidad_vs_originales.py — SSIM de generadas contra fuentes SIN recortar.

Calcula la fidelidad de las imágenes generadas contra las fuentes originales
sin recortar (data/raw/rsna/stage_2_train_images), permitiendo comparar
directamente con las fuentes recortadas usadas en el pipeline.

Uso:
    python fidelidad_vs_originales.py --output-dir results/pipelines/wasserstein_debiased_split_recorted/AP/rep1 \
        --data-dir-orig data/raw/rsna/stage_2_train_images
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter


def ssim(x, y, data_range=1.0, win_size=7, k1=0.01, k2=0.03):
    """SSIM medio entre dos imágenes 2D del mismo tamaño (defaults de skimage)."""
    if x.shape != y.shape:
        raise ValueError(f"Tamaños distintos: {x.shape} vs {y.shape}")
    if min(x.shape) < win_size:
        raise ValueError(f"Imagen más chica que la ventana SSIM ({win_size}).")
    x, y = x.astype(np.float64), y.astype(np.float64)
    n_pix = win_size ** 2
    cov_norm = n_pix / (n_pix - 1.0)
    ux, uy = uniform_filter(x, size=win_size), uniform_filter(y, size=win_size)
    vx = cov_norm * (uniform_filter(x * x, size=win_size) - ux * ux)
    vy = cov_norm * (uniform_filter(y * y, size=win_size) - uy * uy)
    vxy = cov_norm * (uniform_filter(x * y, size=win_size) - ux * uy)
    c1, c2 = (k1 * data_range) ** 2, (k2 * data_range) ** 2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))
    pad = (win_size - 1) // 2  # bordes descartados, como skimage
    return float(s[pad:-pad, pad:-pad].mean(dtype=np.float64))


def a_unidad(arr):
    """Lleva una imagen a [0, 1] dividiendo por su máximo."""
    maximo = arr.max()
    if maximo == 0:
        raise ValueError("Imagen en cero; no se puede normalizar.")
    return arr / maximo


def cargar_imagen_original(ruta, resolucion):
    """Carga un DICOM original sin recortar y lo redimensiona."""
    import pydicom
    
    ds = pydicom.dcmread(ruta)
    arr = ds.pixel_array.astype(np.float64)
    
    # Normalizar a [0, 1]
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min)
    
    # Redimensionar usando PIL
    img = Image.fromarray(arr)
    img = img.resize((resolucion, resolucion), Image.LANCZOS)
    arr = np.array(img, dtype=np.float64)
    
    return arr


def leer_imagenes_generadas(ruta_csv):
    """Una fila por imagen generada (promedia nitidez sobre repeticiones)."""
    if not os.path.isfile(ruta_csv):
        raise FileNotFoundError(f"No existe '{ruta_csv}'. Corre primero main.py.")
    filas = defaultdict(list)
    with open(ruta_csv, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            filas[fila["archivo_generado"]].append(fila)
    unicas = []
    for archivo, reps in filas.items():
        fila = dict(reps[0])
        nit = [float(r["nitidez_laplaciano"]) for r in reps if r.get("nitidez_laplaciano")]
        fila["nitidez_laplaciano"] = float(np.mean(nit)) if nit else None
        unicas.append(fila)
    return unicas


def parsear_argumentos():
    parser = argparse.ArgumentParser(
        description="Fidelidad SSIM de generadas vs fuentes SIN recortar."
    )
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Carpeta de resultados de main.py")
    parser.add_argument("--data-dir-orig", type=str, 
                        default="data/raw/rsna/stage_2_train_images",
                        help="Carpeta con las fuentes originales sin recortar")
    return parser.parse_args()


def main():
    args = parsear_argumentos()
    carpeta_generadas = os.path.join(args.output_dir, "imagenes_generadas")
    ruta_results = os.path.join(args.output_dir, "results.csv")
    ruta_salida = os.path.join(args.output_dir, "fidelidad_vs_originales.csv")

    generadas = leer_imagenes_generadas(ruta_results)
    print(f"{len(generadas)} generada(s) en '{ruta_results}'.")

    cache_fuentes = {}

    def cargar_fuente_original(nombre, resolucion):
        clave = (nombre, resolucion)
        if clave not in cache_fuentes:
            ruta_orig = os.path.join(args.data_dir_orig, nombre)
            if not os.path.exists(ruta_orig):
                raise FileNotFoundError(f"No existe '{ruta_orig}'")
            cache_fuentes[clave] = cargar_imagen_original(ruta_orig, resolucion)
        return cache_fuentes[clave]

    filas_salida = []
    for fila in generadas:
        archivo = fila["archivo_generado"]
        try:
            resolucion = int(fila["resolucion"])
            gen = np.array(Image.open(os.path.join(carpeta_generadas, archivo)).convert("L"),
                           dtype=np.float64) / 255.0
            nombres = fila["imagenes_usadas"].split(";")
            fuentes_orig = [cargar_fuente_original(n, resolucion) for n in nombres]
            
            ssim_media_orig = ssim(gen, a_unidad(np.mean(fuentes_orig, axis=0)))
            ssim_fuentes_orig = [ssim(gen, a_unidad(f)) for f in fuentes_orig]
        except Exception as e:
            print(f"  Error con '{archivo}': {e}")
            continue
            
        filas_salida.append({
            "archivo_generado": archivo, "resolucion": resolucion,
            "tamano_grupo": fila["tamano_grupo"], "reg": fila["reg"],
            "backend": fila["backend"], "metodo_sinkhorn": fila["metodo_sinkhorn"],
            "grupo_idx": fila["grupo_idx"], "imagenes_usadas": fila["imagenes_usadas"],
            "nitidez_laplaciano": (None if fila["nitidez_laplaciano"] is None 
                                   else round(fila["nitidez_laplaciano"], 4)),
            "ssim_vs_media_orig": round(ssim_media_orig, 4),
            "ssim_vs_fuentes_orig_prom": round(float(np.mean(ssim_fuentes_orig)), 4),
        })

    if not filas_salida:
        print("Sin fidelidades. Causa común: --data-dir-orig incorrecto.")
        return

    with open(ruta_salida, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=filas_salida[0].keys())
        writer.writeheader()
        writer.writerows(filas_salida)
    print(f"\nListo. {len(filas_salida)} filas en '{ruta_salida}'.")

    # Resumen
    print("\nResumen (promedio) - Fuentes SIN recortar:")
    print(f"{'res':>5} {'grp':>4} {'reg':>8} {'backend':>8} {'metodo':>13} {'n':>4} "
          f"{'nitidez':>10} {'ssim_media_orig':>16} {'ssim_fuentes_orig':>17}")
    grupos = defaultdict(list)
    for r in filas_salida:
        grupos[(r["resolucion"], r["tamano_grupo"], r["reg"], r["backend"], r["metodo_sinkhorn"])].append(r)
    for (res, grp, reg, backend, metodo), rs in sorted(grupos.items()):
        nit = [r["nitidez_laplaciano"] for r in rs if r["nitidez_laplaciano"] is not None]
        nit_txt = f"{np.mean(nit):10.2f}" if nit else f"{'-':>10}"
        print(f"{res:>5} {grp:>4} {reg:>8} {backend:>8} {metodo:>13} {len(rs):>4} "
              f"{nit_txt} {np.mean([r['ssim_vs_media_orig'] for r in rs]):16.4f} "
              f"{np.mean([r['ssim_vs_fuentes_orig_prom'] for r in rs]):17.4f}")


if __name__ == "__main__":
    main()
