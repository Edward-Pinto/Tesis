# -*- coding: utf-8 -*-
"""
io_utils.py
-----------
Funciones de entrada/salida del pipeline:

  - listar y seleccionar archivos .dcm de la carpeta de datos crudos
  - cargar cada DICOM y normalizarlo a distribucion de probabilidad (POT
    exige que cada imagen sume 1)
  - armar los "grupos" de imagenes que se promediaran en cada baricentro
  - limpiar/crear la carpeta de imagenes generadas
  - guardar el baricentro resultante como una imagen legible (PNG)

Nada de esto conoce el algoritmo de baricentro en si; eso vive en
barycenter_pipeline.py. Aqui solo se mueven archivos y arreglos de numpy.
"""

import glob
import os
import random
import shutil

import numpy as np
import pydicom
from PIL import Image


def listar_dicoms(carpeta_datos, extension=".dcm"):
    """Devuelve la lista ordenada de rutas .dcm dentro de carpeta_datos."""
    if not os.path.isdir(carpeta_datos):
        raise FileNotFoundError(
            f"No existe la carpeta de datos '{carpeta_datos}'. "
            "Revisa que el dataset RSNA este descomprimido ahi."
        )
    patron = os.path.join(carpeta_datos, f"*{extension}")
    rutas = sorted(glob.glob(patron))
    return rutas


def seleccionar_imagenes(rutas, n_imagenes, aleatorio=False, semilla=None):
    """Selecciona n_imagenes rutas de la lista completa.

    Por defecto toma las primeras n_imagenes en orden alfabetico (100%
    reproducible sin necesidad de semilla). Si aleatorio=True, hace un
    muestreo aleatorio con la semilla dada (tambien reproducible).
    """
    disponibles = len(rutas)
    if disponibles == 0:
        raise ValueError("La carpeta de datos no tiene archivos .dcm.")

    if n_imagenes > disponibles:
        print(
            f"Se pidieron {n_imagenes} imagenes pero solo hay {disponibles} "
            f"disponibles. Se usaran las {disponibles} imagenes existentes."
        )
        n_imagenes = disponibles

    if aleatorio:
        rng = random.Random(semilla)
        return rng.sample(rutas, n_imagenes)

    return rutas[:n_imagenes]


def cargar_imagen_dcm(ruta, resolucion):
    """Lee un archivo DICOM, lo redimensiona y lo normaliza a distribucion
    de probabilidad (los valores deben sumar 1, requisito de POT)."""
    ds = pydicom.dcmread(ruta)
    arr = ds.pixel_array.astype(np.float32)
    img = Image.fromarray(arr)
    img = img.resize((resolucion, resolucion), Image.BILINEAR)
    arr = np.array(img, dtype=np.float64)
    arr = np.clip(arr, 0, None)  # por seguridad, sin valores negativos
    total = arr.sum()
    if total == 0:
        raise ValueError(f"La imagen {ruta} quedo en cero tras normalizar.")
    return arr / total


def preparar_lote(rutas_grupo, resolucion):
    """Arma el array (n_imagenes, resolucion, resolucion) que espera POT
    a partir de las rutas de un grupo especifico."""
    imgs = [cargar_imagen_dcm(r, resolucion) for r in rutas_grupo]
    return np.stack(imgs, axis=0)


def crear_grupos(rutas, tamano_grupo):
    """Parte la lista de rutas seleccionadas en grupos consecutivos de
    tamano_grupo imagenes cada uno. Cada grupo produce UNA imagen nueva
    (el baricentro de ese grupo). Si sobran imagenes al final que no
    alcanzan para formar un grupo completo, se descartan (se avisa)."""
    n = len(rutas)
    n_grupos = n // tamano_grupo
    sobrantes = n - n_grupos * tamano_grupo
    if sobrantes:
        print(
            f"Aviso: con {n} imagenes y grupos de {tamano_grupo}, sobran "
            f"{sobrantes} imagen(es) que no forman un grupo completo y se "
            "descartan para este tamano de grupo."
        )
    grupos = [
        rutas[i * tamano_grupo:(i + 1) * tamano_grupo]
        for i in range(n_grupos)
    ]
    return grupos


def limpiar_y_crear_carpeta(ruta_carpeta):
    """Borra por completo ruta_carpeta si ya existe y la vuelve a crear
    vacia. Esto es lo que garantiza que cada corrida deje solo las
    imagenes de la corrida actual, sin mezclarse con corridas viejas."""
    if os.path.exists(ruta_carpeta):
        shutil.rmtree(ruta_carpeta)
    os.makedirs(ruta_carpeta, exist_ok=True)


def guardar_imagen_generada(bary, ruta_salida):
    """Guarda un baricentro (array 2D que suma 1) como imagen PNG legible.

    Como los valores de un baricentro normalizado son muy pequenos (suman
    1 entre miles de pixeles), se reescalan al rango 0-255 usando el
    maximo del propio arreglo, solo para que la imagen se pueda ver bien.
    """
    maximo = bary.max()
    if maximo == 0:
        raise ValueError("El baricentro generado quedo en cero; no se puede guardar como imagen.")
    escalado = (bary / maximo * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(escalado).save(ruta_salida)
