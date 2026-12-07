# -*- coding: utf-8 -*-
"""
barycenter_pipeline.py
-----------------------
Calculo del baricentro de Wasserstein propiamente dicho, junto con la
medicion de costo (tiempo y memoria) que ya se habia validado en el
protocolo original (benchmark.py). Este modulo es el unico que sabe de
POT/PyTorch; io_utils y main no necesitan importarlos directamente.
"""

import os
import time

import numpy as np
import ot
import psutil

from config import NUM_ITER_MAX, STOP_THR

try:
    import torch
except ImportError:
    torch = None


def medir_y_generar_barycenter(lote, reg, backend):
    """Calcula el baricentro de un lote de imagenes y mide su costo.

    Parametros
    ----------
    lote : np.ndarray de forma (n_imagenes, resolucion, resolucion)
        Cada imagen ya normalizada para sumar 1 (ver io_utils.cargar_imagen_dcm).
    reg : float
        Coeficiente de regularizacion entropica.
    backend : "cpu" | "gpu"

    Devuelve
    --------
    bary : np.ndarray (resolucion, resolucion)
        La imagen generada (el baricentro), como arreglo de numpy en CPU,
        lista para guardarse con io_utils.guardar_imagen_generada.
    tiempo : float
        Segundos que tardo el calculo.
    memoria_mb : float
        Memoria pico usada durante el calculo (MB).
    iteraciones : int | None
        Iteraciones que uso el solver de POT hasta converger.
    """
    if backend == "gpu" and torch is None:
        raise RuntimeError(
            "Se pidio backend='gpu' pero PyTorch no esta instalado en este entorno."
        )

    proceso = psutil.Process(os.getpid())
    mem_antes = proceso.memory_info().rss / (1024 ** 2)  # MB

    if backend == "gpu":
        datos = torch.tensor(lote, dtype=torch.float64, device="cuda")
    else:
        datos = lote

    inicio = time.perf_counter()
    bary, log = ot.bregman.convolutional_barycenter2d(
        datos, reg, numItermax=NUM_ITER_MAX, stopThr=STOP_THR, log=True, warn=False
    )
    fin = time.perf_counter()

    if backend == "gpu":
        torch.cuda.synchronize()
        mem_pico = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
        torch.cuda.reset_peak_memory_stats()
        bary = bary.detach().cpu().numpy()
    else:
        mem_despues = proceso.memory_info().rss / (1024 ** 2)
        mem_pico = mem_despues - mem_antes
        bary = np.asarray(bary)

    tiempo = fin - inicio
    iteraciones = log.get("niter", None)
    return bary, tiempo, mem_pico, iteraciones
