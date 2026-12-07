"""
crop_square.py  --  Paso 2 del preprocesamiento: recortar borde negro y re-encuadrar a cuadrado.
Proyecto: baricentros de Wasserstein para aumento de datos en radiografias de torax (RSNA).

REQUISITOS
    pip install numpy opencv-python-headless matplotlib pydicom
    (si los DICOM de entrada estan comprimidos: pip install pylibjpeg pylibjpeg-libjpeg python-gdcm)

QUE HACE
    1. Lee .dcm / .png / .jpg / .tif (los DICOM se llevan a MONOCHROME2 y se aplica rescale).
    2. Detecta el contenido (ignora marcadores de texto y electrodos aislados en el borde).
    3. Recorta el borde negro, re-encuadra a cuadrado y, opcionalmente, reescala a NxN (INTER_AREA).
    4. Genera hojas de revision visual y un report.csv con alertas.

MODOS DE USO
    1) REVISAR (por defecto; no guarda imagenes recortadas):
         python crop_square.py -i data/raw/stage_2_train_images -o results/crop_review --sample 60
       Salida: review_000.png, review_001.png, ... y report.csv

    2) APLICAR y guardar como PNG de 16 bits (sin perdida, pero SIN metadatos):
         python crop_square.py -i data/raw/stage_2_train_images -o data/processed/cropped --apply --size 224

    3) APLICAR y guardar como DICOM (NUEVO, recomendado para el pipeline):
         python crop_square.py -i data/raw/stage_2_train_images -o data/processed/cropped_dcm --apply --size 224 --format dcm

HISTORIAL DE CAMBIOS
    v1.0  Recorte de borde negro y re-encuadre a cuadrado; modo revision y modo aplicar (PNG 16 bits).
    v1.1  Si el lado menor es >= 90% del mayor se recorta al menor (--max-trim), para que no
          reaparezca el borde negro al hacer el cuadrado.
    v1.2  NUEVO: salida en DICOM con --format dcm (con --apply).
            - Conserva los metadatos originales (PatientID, ViewPosition, PatientAge, ...), necesarios
              para la particion por paciente y para filtrar AP/PA y pediatrico/adulto.
            - Conserva los valores de intensidad originales (el PNG los estiraba por percentiles).
              Guarda uint8 si el rango cabe en 8 bits, si no uint16.
            - Actualiza Rows, Columns, PhotometricInterpretation (=MONOCHROME2), BitsAllocated,
              BitsStored, HighBit, PixelRepresentation.
            - Escala PixelSpacing / ImagerPixelSpacing por el factor de reescalado.
            - Genera un nuevo SOPInstanceUID (es una imagen derivada) y anade DerivationDescription.
            - Elimina WindowCenter / WindowWidth (ya no corresponden).
            - Guarda sin comprimir (Explicit VR Little Endian).
            - Con entradas PNG/JPG crea un DICOM minimo (PatientID = nombre del archivo).
          Cambios internos: load_image() ahora devuelve (imagen, dataset); nueva funcion save_dicom();
          nuevo argumento --format {png,dcm}; nueva columna side_px en report.csv.

OTROS PARAMETROS UTILES
    --size N            reescala a NxN (ej. 224 o 64). Sin esto conserva el tamano del recorte.
    --thr 0.05          umbral de "no negro" sobre el rango [0,1].
    --min-frac 0.02     fraccion minima de una fila/columna con contenido para contarla.
    --margin 0.01       margen extra alrededor de la caja.
    --max-trim 0.10     tolerancia para recortar al lado menor en vez de rellenar.
    --sample N          procesa solo N imagenes al azar (util para revisar).
    --per-sheet 6       imagenes por hoja de revision.

ALERTAS EN report.csv
    BORDE_NEGRO_RESIDUAL   queda mucho negro tras el recorte (p. ej. imagen rotada).
    RECORTE_MUY_AGRESIVO   se conserva muy poca area de la imagen original.
    PADDING_ALTO           el cuadrado requirio rellenar con ceros mas del 5%.

NOTA: conserva siempre los originales en data/raw/; el recorte y el reescalado son destructivos.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

EXTS = {".dcm", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


# --------------------------------------------------------------------------- lectura
def load_image(path: Path):
    """Devuelve (imagen 2D float32 en MONOCHROME2, dataset DICOM o None)."""
    if path.suffix.lower() == ".dcm":
        import pydicom
        ds = pydicom.dcmread(str(path))
        img = ds.pixel_array.astype(np.float32)
        img = img * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
        if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
            img = img.max() - img
        return img, ds
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"No se pudo leer {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32), None


def normalize01(img: np.ndarray) -> np.ndarray:
    """Escala a [0,1] con percentiles 0.1-99.9 (ignora pocos pixeles saturados)."""
    lo, hi = np.percentile(img, [0.1, 99.9])
    return np.clip((img - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


# --------------------------------------------------------------------------- recorte
def find_content_bbox(norm, thr, min_frac):
    """
    Caja (y0, y1, x0, x1) del contenido (y1, x1 exclusivos).
    Una fila/columna cuenta como contenido si al menos `min_frac` de sus pixeles supera `thr`.
    Asi un marcador de texto o un electrodo aislado en el borde no ensancha la caja.
    """
    h, w = norm.shape
    mask = (norm > thr).astype(np.uint8)
    k = max(3, int(min(h, w) * 0.005) | 1)  # kernel impar, escala con el tamano
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))

    rows = np.where(mask.mean(axis=1) > min_frac)[0]
    cols = np.where(mask.mean(axis=0) > min_frac)[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, h, 0, w, mask  # no se detecto contenido: no recortar
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1, mask


def expand_margin(box, shape, margin):
    y0, y1, x0, x1 = box
    h, w = shape
    my, mx = int((y1 - y0) * margin), int((x1 - x0) * margin)
    return max(0, y0 - my), min(h, y1 + my), max(0, x0 - mx), min(w, x1 + mx)


def square_crop(img, box, max_trim=0.10):
    """
    Convierte la caja en cuadrado de lado max(alto, ancho), centrado en la caja.
    Si el cuadrado cabe en la imagen se desplaza dentro de ella (contenido real);
    si no cabe, el sobrante se rellena con 0 (padding minimo).
    Devuelve (recorte_cuadrado, pixeles_de_padding).
    """
    h, w = img.shape
    y0, y1, x0, x1 = box
    # si el lado menor es >= (1-max_trim) del mayor, se recorta al menor (se pierde poco
    # contenido y no reaparece el borde negro); si no, se extiende hasta el mayor.
    lo_side, hi_side = sorted((y1 - y0, x1 - x0))
    side = lo_side if lo_side >= (1 - max_trim) * hi_side else hi_side
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    sy0, sx0 = cy - side // 2, cx - side // 2

    # desplazar dentro de la imagen cuando sea posible
    sy0 = min(max(sy0, 0), max(h - side, 0))
    sx0 = min(max(sx0, 0), max(w - side, 0))
    sy1, sx1 = min(sy0 + side, h), min(sx0 + side, w)

    crop = img[sy0:sy1, sx0:sx1]
    pad_y, pad_x = side - crop.shape[0], side - crop.shape[1]
    if pad_y or pad_x:
        crop = np.pad(crop, ((pad_y // 2, pad_y - pad_y // 2), (pad_x // 2, pad_x - pad_x // 2)),
                      mode="constant", constant_values=0)
    return crop, int(pad_y * side + pad_x * side - pad_y * pad_x), (sy0, sy1, sx0, sx1)


def process(img, thr, min_frac, margin, size, max_trim=0.10):
    norm = normalize01(img)
    box = find_content_bbox(norm, thr, min_frac)
    mask = box[4]
    box = expand_margin(box[:4], img.shape, margin)
    crop, pad_px, sq = square_crop(img, box, max_trim)
    side_px = crop.shape[0]
    if size:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    crop_norm = normalize01(crop)
    stats = {
        "side_px": side_px,
        "orig_h": img.shape[0], "orig_w": img.shape[1],
        "box_y0": box[0], "box_y1": box[1], "box_x0": box[2], "box_x1": box[3],
        "black_frac_before": float((norm <= thr).mean()),
        "black_frac_after": float((crop_norm <= thr).mean()),
        "kept_area_frac": float((box[1] - box[0]) * (box[3] - box[2]) / (img.shape[0] * img.shape[1])),
        "padding_frac": pad_px / (crop.shape[0] * crop.shape[1]) if not size else pad_px / (max(box[1]-box[0], box[3]-box[2]) ** 2),
    }
    return crop, norm, sq, stats


def flags_for(s, max_black_after, min_kept):
    f = []
    if s["black_frac_after"] > max_black_after:
        f.append("BORDE_NEGRO_RESIDUAL")
    if s["kept_area_frac"] < min_kept:
        f.append("RECORTE_MUY_AGRESIVO")
    if s["padding_frac"] > 0.05:
        f.append("PADDING_ALTO")
    return ";".join(f)


# --------------------------------------------------------------------------- escritura DICOM
def save_dicom(crop, ds, path, side_px, stem):
    """
    Guarda `crop` como DICOM conservando los metadatos del original (PatientID, ViewPosition,
    PatientAge, etc.). Conserva los valores de intensidad (no estira el histograma).
    Si `ds` es None (entrada PNG/JPG) crea un DICOM minimo.
    """
    import copy
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    if ds is None:
        out = Dataset()
        out.SOPClassUID = "1.2.840.10008.5.1.4.1.1.7"  # Secondary Capture
        out.Modality = "DX"
        out.PatientID = stem
    else:
        out = copy.deepcopy(ds)

    # valores: sin estirar; si hay negativos se desplazan y se declara en RescaleIntercept
    lo, hi = float(crop.min()), float(crop.max())
    offset = min(lo, 0.0)
    arr = np.rint(crop - offset)
    if hi - offset <= 255:
        arr, bits, vr = arr.astype(np.uint8), 8, "OB"
    else:
        arr, bits, vr = np.clip(arr, 0, 65535).astype(np.uint16), 16, "OW"
    raw = arr.tobytes()
    if len(raw) % 2:
        raw += b"\x00"

    if "PixelData" in out:
        del out["PixelData"]
    out.add_new((0x7FE0, 0x0010), vr, raw)
    out.Rows, out.Columns = arr.shape
    out.SamplesPerPixel = 1
    out.PhotometricInterpretation = "MONOCHROME2"
    out.BitsAllocated = out.BitsStored = bits
    out.HighBit = bits - 1
    out.PixelRepresentation = 0
    if "PlanarConfiguration" in out:
        del out["PlanarConfiguration"]
    out.RescaleSlope, out.RescaleIntercept = 1, offset
    if "WindowCenter" in out:
        del out["WindowCenter"]
    if "WindowWidth" in out:
        del out["WindowWidth"]

    # el tamano de pixel cambia si se reescalo
    factor = side_px / arr.shape[0]
    for tag in ("PixelSpacing", "ImagerPixelSpacing"):
        if tag in out:
            out[tag].value = [float(v) * factor for v in out[tag].value]

    # es una imagen derivada: nuevo UID de instancia, mismo paciente y estudio
    out.SOPInstanceUID = generate_uid()
    out.DerivationDescription = "Recorte de borde negro y re-encuadre a cuadrado"
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = out.SOPClassUID
    meta.MediaStorageSOPInstanceUID = out.SOPInstanceUID
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    out.file_meta = meta
    out.save_as(str(path), enforce_file_format=True)


# --------------------------------------------------------------------------- revision visual
def save_review_sheet(items, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = len(items)
    fig, axes = plt.subplots(n, 2, figsize=(8, 4 * n), squeeze=False)
    for i, (name, norm, crop, sq, s, fl) in enumerate(items):
        ax = axes[i, 0]
        ax.imshow(norm, cmap="gray", vmin=0, vmax=1)
        y0, y1, x0, x1 = s["box_y0"], s["box_y1"], s["box_x0"], s["box_x1"]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=1.5))
        sy0, sy1, sx0, sx1 = sq
        ax.add_patch(Rectangle((sx0, sy0), sx1 - sx0, sy1 - sy0, fill=False, ec="red", lw=1.5, ls="--"))
        ax.set_title(f"{name[:28]}\nverde=caja, rojo=cuadrado | negro {s['black_frac_before']:.0%}", fontsize=8)
        ax.axis("off")
        ax = axes[i, 1]
        ax.imshow(normalize01(crop), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"resultado {crop.shape[1]}x{crop.shape[0]} | negro {s['black_frac_after']:.0%}"
                     + (f"\n{fl}" if fl else ""), fontsize=8, color="red" if fl else "black")
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True, help="carpeta con imagenes")
    ap.add_argument("-o", "--output", required=True, help="carpeta de salida")
    ap.add_argument("--apply", action="store_true", help="guardar imagenes recortadas (sin esto solo revisa)")
    ap.add_argument("--format", choices=["png", "dcm"], default="png",
                    help="formato de salida en modo --apply (def. png)")
    ap.add_argument("--size", type=int, default=None, help="reescalar a NxN con INTER_AREA (ej. 224 o 64)")
    ap.add_argument("--thr", type=float, default=0.05, help="umbral de 'no negro' sobre rango [0,1] (def. 0.05)")
    ap.add_argument("--min-frac", type=float, default=0.02, help="fraccion minima de fila/columna con contenido (def. 0.02)")
    ap.add_argument("--margin", type=float, default=0.01, help="margen extra alrededor de la caja (def. 1%%)")
    ap.add_argument("--max-trim", type=float, default=0.10,
                    help="si el lado menor es >=90%% del mayor, recorta al menor en vez de rellenar (def. 0.10)")
    ap.add_argument("--sample", type=int, default=None, help="procesar solo N imagenes al azar")
    ap.add_argument("--per-sheet", type=int, default=6, help="imagenes por hoja de revision (def. 6)")
    ap.add_argument("--max-black-after", type=float, default=0.15, help="alerta si el negro residual supera esto")
    ap.add_argument("--min-kept", type=float, default=0.35, help="alerta si se conserva menos de esta fraccion del area")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    in_dir, out_dir = Path(args.input), Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in in_dir.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No hay imagenes en {in_dir}")
    if args.sample and args.sample < len(files):
        random.Random(args.seed).shuffle(files)
        files = sorted(files[:args.sample])
    print(f"{len(files)} imagenes | modo: {'APLICAR' if args.apply else 'REVISAR'}")

    rows, sheet, sheet_id = [], [], 0
    for k, path in enumerate(files, 1):
        try:
            img, ds = load_image(path)
            crop, norm, sq, s = process(img, args.thr, args.min_frac, args.margin, args.size, args.max_trim)
        except Exception as e:
            print(f"  [ERROR] {path.name}: {e}")
            rows.append({"file": path.name, "flags": f"ERROR:{e}"})
            continue
        fl = flags_for(s, args.max_black_after, args.min_kept)
        rows.append({"file": path.name, **{kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in s.items()}, "flags": fl})

        if args.apply and args.format == "dcm":
            save_dicom(crop, ds, out_dir / f"{path.stem}.dcm", s["side_px"], path.stem)
        elif args.apply:
            lo, hi = np.percentile(crop, [0.1, 99.9])
            out16 = (np.clip((crop - lo) / (hi - lo + 1e-8), 0, 1) * 65535).astype(np.uint16)
            cv2.imwrite(str(out_dir / f"{path.stem}.png"), out16)
        else:
            sheet.append((path.name, norm, crop, sq, s, fl))
            if len(sheet) == args.per_sheet:
                save_review_sheet(sheet, out_dir / f"review_{sheet_id:03d}.png")
                sheet, sheet_id = [], sheet_id + 1
        if k % 500 == 0:
            print(f"  {k}/{len(files)}")

    if sheet:
        save_review_sheet(sheet, out_dir / f"review_{sheet_id:03d}.png")

    keys = ["file", "orig_h", "orig_w", "box_y0", "box_y1", "box_x0", "box_x1", "side_px",
            "black_frac_before", "black_frac_after", "kept_area_frac", "padding_frac", "flags"]
    with open(out_dir / "report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # Parametros con los que se corrio el recorte (los lee evaluar_calidad_baricentro.py)
    params = dict(thr=args.thr, min_frac=args.min_frac, margin=args.margin, max_trim=args.max_trim,
                  size=args.size, formato=args.format if args.apply else None, apply=args.apply,
                  max_black_after=args.max_black_after, min_kept=args.min_kept, seed=args.seed,
                  sample=args.sample,
                  normalizacion_percentiles=[0.1, 99.9],   # fijo en normalize01()
                  apertura_morfologica="MORPH_OPEN kernel impar = max(3, int(min(h,w)*0.005)|1)",
                  n_imagenes=len(rows))
    (out_dir / "parametros_recorte.json").write_text(json.dumps(params, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")

    ok = [r for r in rows if "black_frac_before" in r]
    flagged = [r for r in ok if r["flags"]]
    if ok:
        print(f"Negro medio antes: {np.mean([r['black_frac_before'] for r in ok]):.1%} | "
              f"despues: {np.mean([r['black_frac_after'] for r in ok]):.1%}")
    print(f"Con alertas: {len(flagged)}/{len(ok)}  ->  {out_dir / 'report.csv'}")


if __name__ == "__main__":
    main()