# -*- coding: utf-8 -*-
"""io_utils.py — Entrada/salida del pipeline.

Lista y selecciona imágenes, las carga (DICOM o PNG/JPG) normalizadas a
distribución de probabilidad (requisito de POT), arma los grupos, limpia/crea
la carpeta de salida, guarda el baricentro como PNG y mide nitidez
(varianza del laplaciano). No contiene el algoritmo; eso vive en
barycenter_pipeline.py.
"""

import glob
import os
import random
import shutil

import numpy as np
import pydicom
from PIL import Image


def listar_dicoms(carpeta_datos, extension=".dcm"):
    """Lista ordenada de rutas con la extensión dada dentro de carpeta_datos (recursivo)."""
    if not os.path.isdir(carpeta_datos):
        raise FileNotFoundError(
            f"No existe la carpeta de datos '{carpeta_datos}'. "
            "Revisa que el dataset esté ahí."
        )
    return sorted(glob.glob(os.path.join(carpeta_datos, "**", f"*{extension}"), recursive=True))


def seleccionar_imagenes(rutas, n_imagenes, aleatorio=False, semilla=None):
    """Toma las primeras N rutas (reproducible) o N al azar con semilla.
    
    Si semilla es None, usa una basada en tiempo para corridas distintas.
    """
    if not rutas:
        raise ValueError("La carpeta de datos no tiene archivos con esa extensión.")
    if n_imagenes > len(rutas):
        print(f"Se pidieron {n_imagenes} pero solo hay {len(rutas)}; se usan las disponibles.")
        n_imagenes = len(rutas)
    if aleatorio:
        if semilla is None:
            import time
            semilla = int(time.time() * 1000) % (2**32)
            print(f"Semilla aleatoria (basada en tiempo): {semilla}")
        return random.Random(semilla).sample(rutas, n_imagenes)
    return rutas[:n_imagenes]


def _pil_a_distribucion(img, resolucion, ruta):
    """Redimensiona a (resolucion, resolucion) y normaliza a suma 1."""
    img = img.resize((resolucion, resolucion), Image.BILINEAR)
    arr = np.array(img, dtype=np.float64)
    arr = np.clip(arr, 0, None)
    total = arr.sum()
    if total == 0:
        raise ValueError(f"La imagen {ruta} quedó en cero tras normalizar.")
    return arr / total


def cargar_imagen_dcm(ruta, resolucion):
    """Lee un DICOM, lo redimensiona y lo normaliza a suma 1."""
    ds = pydicom.dcmread(ruta)
    return _pil_a_distribucion(Image.fromarray(ds.pixel_array.astype(np.float32)), resolucion, ruta)


def cargar_imagen_estandar(ruta, resolucion):
    """Lee un PNG/JPG en grises, lo redimensiona y lo normaliza a suma 1."""
    return _pil_a_distribucion(Image.open(ruta).convert("L"), resolucion, ruta)


def cargar_imagen(ruta, resolucion):
    """Elige lector por extensión: .dcm -> DICOM, otro -> imagen estándar."""
    if ruta.lower().endswith(".dcm"):
        return cargar_imagen_dcm(ruta, resolucion)
    return cargar_imagen_estandar(ruta, resolucion)


def preparar_lote(rutas_grupo, resolucion):
    """Arma el array (n_imagenes, resolucion, resolucion) que espera POT."""
    return np.stack([cargar_imagen(r, resolucion) for r in rutas_grupo], axis=0)


def crear_grupos(rutas, tamano_grupo):
    """Parte las rutas en grupos consecutivos; cada grupo da UNA imagen nueva.

    Las sobrantes que no completan un grupo se descartan (se avisa).
    """
    n_grupos = len(rutas) // tamano_grupo
    sobrantes = len(rutas) - n_grupos * tamano_grupo
    if sobrantes:
        print(f"Aviso: sobran {sobrantes} imagen(es) que no forman grupo completo y se descartan.")
    return [rutas[i * tamano_grupo:(i + 1) * tamano_grupo] for i in range(n_grupos)]


def limpiar_y_crear_carpeta(ruta_carpeta):
    """Borra ruta_carpeta si existe y la recrea vacía (corrida limpia)."""
    if os.path.exists(ruta_carpeta):
        shutil.rmtree(ruta_carpeta)
    os.makedirs(ruta_carpeta, exist_ok=True)


def _escalar_a_uint8(bary):
    """Reescala un baricentro (suma 1) a 0-255 por su máximo, para PNG y nitidez."""
    maximo = bary.max()
    if maximo == 0:
        raise ValueError("El baricentro quedó en cero; no se puede escalar como imagen.")
    return (bary / maximo * 255.0).clip(0, 255).astype(np.uint8)


def guardar_imagen_generada(bary, ruta_salida):
    """Guarda un baricentro como PNG legible (reescalado a 0-255)."""
    Image.fromarray(_escalar_a_uint8(bary)).save(ruta_salida)


def varianza_laplaciano(bary):
    """Nitidez = varianza del laplaciano (kernel 4 vecinos, bordes por reflexión).

    Equivale a cv2.Laplacian sin requerir OpenCV. Solo comparable entre
    imágenes de igual resolución y escalado.
    """
    img = _escalar_a_uint8(bary).astype(np.float64)
    p = np.pad(img, 1, mode="reflect")
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * img
    return float(lap.var())
