# -*- coding: utf-8 -*-
"""postproceso.py — Paso 8 (parte 2): posprocesamiento y CLAHE común.

Convierte un baricentro (distribución, suma 1) en una imagen de intensidad
comparable con el resto del dataset:

    1. Reescalar de "masa" a intensidad.
         escala "suma_pre":  m = bary * suma_pre - eps
              suma_pre = suma de la masa ANTES de normalizar en el paso 7
              (promedio ponderado de las fuentes del grupo). Se resta el piso eps.
         escala "percentil": m = bary / percentil(bary, 99.5)
    2. Acotar a [0,1] (se registra la fracción de píxeles que pasaba de 1).
    3. Deshacer la variante de masa del paso 7:
         directa   x = m
         invertida x = 1 - m
         gamma     x = m ** (1/gamma)
    4. Ventana central: solo en la variante `invertida` con máscara, donde fuera
       del elipse la masa es ~0 y la inversión daría blanco. Se multiplica por la
       misma ventana del paso 7 para que el exterior quede negro. (En `directa` y
       `gamma` la máscara ya está incorporada en x; no se reaplica.)
    5. CLAHE (cv2.createCLAHE) en 8 bits con parámetros comunes (config.py).

Los mismos pasos 3-5 se aplican a las imágenes FUENTE y, mediante
exportar_reales.py, a las imágenes reales del clasificador, para que reales y
sintéticas estén en el mismo dominio de intensidad.
"""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

import config


# ----------------------------------------------------------------------------
# Ventana central (misma fórmula que masa_normalizacion.py)
# ----------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _ventana(shape: tuple, cy: float, cx: float, ry: float, rx: float, suavidad: float) -> np.ndarray:
    h, w = shape
    y = (np.arange(h, dtype=np.float64) + 0.5) / h
    x = (np.arange(w, dtype=np.float64) + 0.5) / w
    yy, xx = np.meshgrid(y, x, indexing="ij")
    r = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
    z = np.clip((r - 1.0) / suavidad, -60, 60)
    return 1.0 / (1.0 + np.exp(z))


def ventana_desde_params(params: dict, shape: tuple) -> np.ndarray | None:
    """Ventana del paso 7 según su registro; None si no se usó máscara."""
    if params.get("mascara") != "elipse":
        return None
    return _ventana(tuple(shape), params["cy"], params["cx"], params["ry"], params["rx"], params["suavidad"])


# ----------------------------------------------------------------------------
# Masa -> intensidad
# ----------------------------------------------------------------------------
def masa_a_intensidad(p: np.ndarray, suma_pre: float | None, params: dict,
                      escala: str = "suma_pre") -> tuple[np.ndarray, float]:
    """Devuelve (x float32 en [0,1], fracción de píxeles que superaba 1 antes de acotar)."""
    if escala == "suma_pre" and suma_pre is not None:
        m = p * suma_pre - params["eps"]
    else:
        m = p / np.percentile(p, config.PERCENTIL_ESCALA)
    frac_sat = float((m > 1.0).mean())
    m = np.clip(m, 0.0, 1.0)

    variante = params["variante"]
    if variante == "invertida":
        x = 1.0 - m
    elif variante == "gamma":
        x = m ** (1.0 / params["gamma"])
    else:
        x = m

    if variante == "invertida":
        w = ventana_desde_params(params, x.shape)
        if w is not None:
            x = x * w
    return x.astype(np.float32), frac_sat


def clahe_comun(x01: np.ndarray, clip: float | None = None, grid: int | None = None) -> np.ndarray:
    """CLAHE en 8 bits con los parámetros comunes del proyecto. Devuelve uint8."""
    clip = config.CLAHE_CLIP if clip is None else clip
    grid = config.CLAHE_GRID if grid is None else grid
    u8 = np.round(np.clip(x01, 0, 1) * 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(u8)


def distribucion_a_imagen_final(p: np.ndarray, suma_pre: float | None, params: dict,
                                escala: str = "suma_pre") -> tuple[np.ndarray, np.ndarray, float]:
    """p (suma 1) -> (x float32 [0,1] sin CLAHE, u8 con CLAHE, frac_saturada)."""
    x, frac_sat = masa_a_intensidad(p, suma_pre, params, escala)
    return x, clahe_comun(x), frac_sat


# ----------------------------------------------------------------------------
# Guardado / lectura de la imagen final
# ----------------------------------------------------------------------------
def guardar_png(u8: np.ndarray, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(ruta), u8):
        raise IOError(f"No se pudo escribir {ruta}")


def guardar_dcm(u8: np.ndarray, ruta: Path, patient_id: str, comentario: str = "",
                sintetica: bool = True) -> None:
    """DICOM de 8 bits, MONOCHROME2, sin comprimir. No hereda metadatos de pacientes reales."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fm = pydicom.dataset.FileMetaDataset()
    fm.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = pydicom.dataset.FileDataset(str(ruta), {}, file_meta=fm, preamble=b"\0" * 128)
    ds.SOPClassUID = fm.MediaStorageSOPClassUID
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.PatientID = patient_id[:64]   # VR LO: máx. 64 caracteres
    ds.Modality = "CR"
    if sintetica:
        ds.ImageType = ["DERIVED", "SECONDARY"]
        ds.SeriesDescription = "Synthetic - Wasserstein barycenter"
    ds.Rows, ds.Columns = u8.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 8, 8, 7
    ds.PixelRepresentation = 0
    ds.PixelData = np.ascontiguousarray(u8).tobytes()
    if comentario:
        ds.ImageComments = comentario[:1024]
    ds.save_as(str(ruta))


def guardar_imagen(u8: np.ndarray, ruta_sin_ext: Path, formato: str, patient_id: str,
                   comentario: str = "", sintetica: bool = True) -> Path:
    if formato == "dcm":
        ruta = ruta_sin_ext.parent / (ruta_sin_ext.name + ".dcm")   # sin with_suffix: el nombre puede llevar puntos
        guardar_dcm(u8, ruta, patient_id, comentario, sintetica)
    else:
        ruta = ruta_sin_ext.parent / (ruta_sin_ext.name + ".png")
        guardar_png(u8, ruta)
    return ruta


def leer_imagen_final(ruta: Path) -> np.ndarray:
    if ruta.suffix.lower() == ".dcm":
        return pydicom.dcmread(str(ruta)).pixel_array.astype(np.uint8)
    return cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
