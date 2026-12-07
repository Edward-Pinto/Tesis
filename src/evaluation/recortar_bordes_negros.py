# -*- coding: utf-8 -*-
"""
recortar_bordes_negros.py
--------------------------
Detecta y recorta el borde/colimación negra de radiografías DICOM (frecuente
en placas portátiles AP), dejando solo el campo expuesto. NO toca el pipeline
de baricentros (config.py, io_utils.py, barycenter_pipeline.py, main.py,
fidelidad.py): es un script independiente que se corre ANTES, sobre los
DICOM crudos, y escribe copias recortadas en una carpeta nueva.

Por qué: el borde negro es "relleno" (masa ~0), pero su tamaño varía mucho
entre placas (algunas casi no tienen borde, otras como las portátiles AP
tienen 30-45% del área en negro). Cuando dos imágenes de un mismo grupo
tienen bordes muy distintos, el soporte espacial de sus distribuciones de
probabilidad queda muy distinto y el baricentro Sinkhorn debiased (reg baja)
puede colapsar a un pico casi puntual -> PNG casi negro tras reescalar por
su máximo (visto en 2/25 casos de la vista AP, ver análisis previo).

Método (por imagen):
  1. Leer el DICOM y su pixel_array (se preserva su profundidad de bits).
     Si PhotometricInterpretation es MONOCHROME1 (invertido), se interpreta
     la máscara al revés.
  2. Umbral de Otsu para separar "campo expuesto" (más claro) de "borde/
     colimación" (negro), sobre el array crudo (no importa la escala).
  3. Cierre morfológico leve + componentes conexas (scipy.ndimage.label);
     se toma la componente más grande por área -> ese es el campo
     radiográfico real (el texto grabado "PORTABLE", marcadores "L"/"AP",
     etc. quedan fuera al ser componentes mucho más chicas o, si caen
     dentro del bounding box por geometría, no afectan el recorte).
  4. Bounding box de esa componente + margen pequeño (--margen-frac).
  5. Solo se recorta si el ahorro de área supera --area-minima-recorte
     (por defecto 3%); si no, se copia el DICOM tal cual (sin abrir/escribir
     pixel_array) para no tocar nada innecesariamente.
  6. Se escribe un DICOM nuevo con Rows/Columns/PixelData actualizados
     (mismo dtype y misma profundidad de bits que el original). Si el
     archivo venía comprimido, se guarda como Explicit VR Little Endian
     (sin compresión) porque cambiamos los píxeles.

Salidas:
  - <output-dir>/*.dcm            — copias recortadas (o sin cambios)
  - <output-dir>/recorte_log.csv  — una fila por imagen: si se recortó,
    bbox usado, % de área conservada, advertencias.
  - <output-dir>/_qc/*.png        — (opcional, --exportar-qc N) muestra
    antes/después de las primeras N imágenes recortadas, para inspección
    visual rápida.

Uso:
    python recortar_bordes_negros.py \
        --data-dir data/raw/rsna/stage_2_train_images \
        --output-dir data/processed/rsna_recortado

    # Luego, en el pipeline de baricentros, usar la carpeta recortada:
    python main.py --num-images 20 --data-dir data/processed/rsna_recortado \
                   --extension .dcm --output-dir resultados_recortado

No requiere GPU ni depende de POT/torch; solo pydicom, numpy, scipy, Pillow
(las mismas que ya usa el resto del pipeline).
"""

import argparse
import csv
import glob
import os
import shutil

import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian
from scipy import ndimage

try:
    from PIL import Image
except ImportError:
    Image = None

import config  # reutiliza RAIZ_PROYECTO y la ruta default de datos crudos


# --- Parámetros por defecto del protocolo de recorte (ajustables por CLI) ---
MARGEN_FRAC_DEFAULT = 0.02          # margen alrededor del bbox detectado
AREA_MINIMA_RECORTE_DEFAULT = 0.03  # no recortar si el ahorro es < 3% del área
AREA_MINIMA_COMPONENTE_DEFAULT = 0.05  # componente más grande sospechosa si < 5%


def otsu_threshold(arr):
    """Umbral de Otsu (256 bins sobre el rango propio de la imagen).

    Sirve igual sobre 8, 12 o 16 bits: solo separa dos modas (borde vs
    campo expuesto), no depende de la escala absoluta de los píxeles.
    """
    minimo, maximo = float(arr.min()), float(arr.max())
    if maximo <= minimo:
        return minimo
    hist, bin_edges = np.histogram(arr.ravel(), bins=256, range=(minimo, maximo))
    hist = hist.astype(np.float64)
    total = hist.sum()
    suma_total = np.sum(hist * np.arange(256))
    suma_b, peso_b, mejor_var, mejor_bin = 0.0, 0.0, 0.0, 0
    for i in range(256):
        peso_b += hist[i]
        if peso_b == 0:
            continue
        peso_f = total - peso_b
        if peso_f == 0:
            break
        suma_b += i * hist[i]
        media_b = suma_b / peso_b
        media_f = (suma_total - suma_b) / peso_f
        var_entre = peso_b * peso_f * (media_b - media_f) ** 2
        if var_entre > mejor_var:
            mejor_var, mejor_bin = var_entre, i
    return bin_edges[mejor_bin]


def detectar_bbox_campo(arr, invertido, margen_frac, area_minima_componente):
    """Devuelve (top, bottom, left, right, advertencia) del campo expuesto.

    advertencia: None si todo ok, o un texto corto si el resultado es
    sospechoso (para loguearlo y revisar a mano, sin dejar de escribir algo
    razonable como salida).
    """
    h, w = arr.shape
    trabajo = -arr if invertido else arr  # tras esto: "campo expuesto" = valores altos
    umbral = otsu_threshold(trabajo)
    mascara = trabajo > umbral
    mascara = ndimage.binary_closing(mascara, structure=np.ones((5, 5)))

    etiquetas, n_componentes = ndimage.label(mascara)
    if n_componentes == 0:
        return 0, h, 0, w, "sin componentes tras el umbral; se dejó sin recortar"

    tamanos = ndimage.sum(mascara, etiquetas, range(1, n_componentes + 1))
    etiqueta_grande = int(np.argmax(tamanos)) + 1
    area_total = h * w
    advertencia = None
    if tamanos[etiqueta_grande - 1] < area_minima_componente * area_total:
        advertencia = (f"componente más grande cubre solo "
                        f"{tamanos[etiqueta_grande - 1] / area_total:.1%} del área; "
                        "revisar a mano")

    slice_y, slice_x = ndimage.find_objects(etiquetas)[etiqueta_grande - 1]
    top, bottom = slice_y.start, slice_y.stop
    left, right = slice_x.start, slice_x.stop

    margen_y, margen_x = int(h * margen_frac), int(w * margen_frac)
    top = max(0, top - margen_y)
    bottom = min(h, bottom + margen_y)
    left = max(0, left - margen_x)
    right = min(w, right + margen_x)
    return top, bottom, left, right, advertencia


def _a_uint8_para_qc(arr):
    """Solo para las PNG de control visual (--exportar-qc); no toca el DICOM."""
    minimo, maximo = float(arr.min()), float(arr.max())
    if maximo <= minimo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return ((arr - minimo) / (maximo - minimo) * 255.0).clip(0, 255).astype(np.uint8)


def procesar_dicom(ruta_entrada, ruta_salida, margen_frac, area_minima_recorte,
                    area_minima_componente):
    """Procesa un DICOM: decide si recortar, escribe la copia y devuelve el log."""
    ds = pydicom.dcmread(ruta_entrada)
    arr = ds.pixel_array
    h, w = arr.shape[:2]
    invertido = getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1"

    top, bottom, left, right, advertencia = detectar_bbox_campo(
        arr.astype(np.float64), invertido, margen_frac, area_minima_componente
    )
    area_conservada = ((bottom - top) * (right - left)) / (h * w)
    se_recorta = (1 - area_conservada) >= area_minima_recorte

    if se_recorta:
        recorte = np.ascontiguousarray(arr[top:bottom, left:right])
        ds.Rows, ds.Columns = recorte.shape[:2]
        ds.PixelData = recorte.tobytes()
        # Si venía comprimido, tras tocar PixelData hay que declararlo sin comprimir.
        if ds.file_meta.TransferSyntaxUID.is_compressed:
            ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.is_implicit_VR = False
        ds.is_little_endian = True
        forma_final = recorte.shape[:2]
    else:
        forma_final = (h, w)

    ds.save_as(ruta_salida, enforce_file_format=True)

    return {
        "archivo": os.path.basename(ruta_entrada),
        "alto_original": h, "ancho_original": w,
        "alto_final": forma_final[0], "ancho_final": forma_final[1],
        "area_conservada_pct": round(area_conservada * 100, 2),
        "recortado": se_recorta,
        "advertencia": advertencia or "",
    }, (arr, (top, bottom, left, right)) if se_recorta else None


def parsear_argumentos():
    parser = argparse.ArgumentParser(
        description="Recorta el borde negro de radiografías DICOM (solo si hace falta)."
    )
    parser.add_argument("--data-dir", type=str, default=config.CARPETA_DATOS_DEFAULT,
                        help=f"Carpeta con los .dcm originales (default: {config.CARPETA_DATOS_DEFAULT}).")
    parser.add_argument("--output-dir", type=str,
                        default=str(config.RAIZ_PROYECTO / "data" / "processed" / "rsna_recortado"),
                        help="Carpeta de salida para los DICOM recortados (no destructivo; "
                             "se crea si no existe). No debe ser igual a --data-dir.")
    parser.add_argument("--extension", type=str, default=".dcm",
                        help="Extensión de entrada (default: .dcm).")
    parser.add_argument("--margen-frac", type=float, default=MARGEN_FRAC_DEFAULT,
                        help=f"Margen alrededor del campo detectado, como fracción del "
                             f"alto/ancho (default: {MARGEN_FRAC_DEFAULT}).")
    parser.add_argument("--area-minima-recorte", type=float, default=AREA_MINIMA_RECORTE_DEFAULT,
                        help="Solo recorta si se ahorra al menos esta fracción del área "
                             f"(default: {AREA_MINIMA_RECORTE_DEFAULT}; evita recortes triviales).")
    parser.add_argument("--area-minima-componente", type=float, default=AREA_MINIMA_COMPONENTE_DEFAULT,
                        help="Si la componente conexa más grande cubre menos que esta fracción "
                             f"del área, se marca como sospechosa (default: {AREA_MINIMA_COMPONENTE_DEFAULT}).")
    parser.add_argument("--exportar-qc", type=int, default=0,
                        help="Guarda PNG antes/después de las primeras N imágenes recortadas "
                             "en <output-dir>/_qc/, para inspección visual (default: 0 = no).")
    parser.add_argument("--limite", type=int, default=None,
                        help="Procesar solo las primeras N imágenes (útil para probar rápido).")
    return parser.parse_args()


def main():
    args = parsear_argumentos()

    if os.path.abspath(args.data_dir) == os.path.abspath(args.output_dir):
        raise SystemExit("ERROR: --output-dir no puede ser igual a --data-dir "
                          "(este script no modifica los DICOM originales in-place).")

    rutas = sorted(glob.glob(os.path.join(args.data_dir, f"*{args.extension}")))
    if not rutas:
        raise SystemExit(f"No se encontraron archivos '*{args.extension}' en '{args.data_dir}'.")
    if args.limite:
        rutas = rutas[:args.limite]
    print(f"Se procesarán {len(rutas)} archivo(s) de '{args.data_dir}'.")

    os.makedirs(args.output_dir, exist_ok=True)
    carpeta_qc = os.path.join(args.output_dir, "_qc")
    if args.exportar_qc:
        os.makedirs(carpeta_qc, exist_ok=True)

    filas_log = []
    n_recortadas = 0
    n_advertencias = 0
    n_qc_guardadas = 0

    for i, ruta in enumerate(rutas):
        nombre = os.path.basename(ruta)
        ruta_salida = os.path.join(args.output_dir, nombre)
        try:
            fila, datos_qc = procesar_dicom(
                ruta, ruta_salida, args.margen_frac,
                args.area_minima_recorte, args.area_minima_componente,
            )
        except Exception as e:
            print(f"  [{i + 1}/{len(rutas)}] ERROR en '{nombre}': {e}")
            filas_log.append({
                "archivo": nombre, "alto_original": "", "ancho_original": "",
                "alto_final": "", "ancho_final": "", "area_conservada_pct": "",
                "recortado": False, "advertencia": f"ERROR: {e}",
            })
            continue

        filas_log.append(fila)
        if fila["recortado"]:
            n_recortadas += 1
        if fila["advertencia"]:
            n_advertencias += 1
            print(f"  [{i + 1}/{len(rutas)}] AVISO '{nombre}': {fila['advertencia']}")

        if datos_qc is not None and args.exportar_qc and n_qc_guardadas < args.exportar_qc and Image is not None:
            arr, (top, bottom, left, right) = datos_qc
            antes = _a_uint8_para_qc(arr)
            despues = _a_uint8_para_qc(arr[top:bottom, left:right])
            alto = max(antes.shape[0], despues.shape[0])
            lienzo = np.zeros((alto, antes.shape[1] + despues.shape[1] + 10), dtype=np.uint8)
            lienzo[:antes.shape[0], :antes.shape[1]] = antes
            lienzo[:despues.shape[0], antes.shape[1] + 10:] = despues
            Image.fromarray(lienzo).save(
                os.path.join(carpeta_qc, f"qc_{os.path.splitext(nombre)[0]}.png"))
            n_qc_guardadas += 1

        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(rutas)} procesadas...")

    ruta_log = os.path.join(args.output_dir, "recorte_log.csv")
    with open(ruta_log, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=filas_log[0].keys())
        writer.writeheader()
        writer.writerows(filas_log)

    print(f"\nListo. {len(rutas)} archivo(s) escritos en '{args.output_dir}'.")
    print(f"  Recortados: {n_recortadas}/{len(rutas)}  |  Con advertencia: {n_advertencias}")
    print(f"  Log: '{ruta_log}'")
    if args.exportar_qc:
        print(f"  QC visual ({n_qc_guardadas} imagen(es)): '{carpeta_qc}'")


if __name__ == "__main__":
    main()
