# -*- coding: utf-8 -*-
"""barycenter_pipeline.py — Baricentro debiased + medición de costo.

Usa ot.bregman.convolutional_barycenter2d_debiased (corrige el sesgo
entrópico del baricentro clásico: imágenes más nítidas, a más costo).
Mide tiempo (solo solver), memoria pico e iteraciones.
"""

import os
import time

import numpy as np
import ot
import psutil

from config import METODOS_SINKHORN, NUM_ITER_MAX, STAB_THR, STOP_THR

try:
    import torch
except ImportError:
    torch = None


def medir_y_generar_barycenter(lote, reg, backend, metodo="sinkhorn"):
    """Calcula el baricentro debiased de un lote y mide su costo.

    lote: (n_imagenes, resolucion, resolucion), cada imagen suma 1.
    reg: regularización entrópica. backend: "cpu" | "gpu".
    metodo: "sinkhorn" | "sinkhorn_log".

    Devuelve (bary, tiempo_s, memoria_mb, iteraciones). Si el solver llega a
    NUM_ITER_MAX sin converger devuelve NUM_ITER_MAX - 1 sin avisar
    (warn=False); main.py lo marca en la columna "convergio".
    """
    if metodo not in METODOS_SINKHORN:
        pass  # método explícito fuera de la lista de config: se permite

    if backend == "gpu" and torch is None:
        raise RuntimeError("backend='gpu' pedido pero PyTorch no está instalado.")

    proceso = psutil.Process(os.getpid())
    mem_antes = proceso.memory_info().rss / (1024 ** 2)

    if backend == "gpu":
        torch.cuda.reset_peak_memory_stats()  # pico de ESTE cálculo, no acumulado
        datos = torch.tensor(lote, dtype=torch.float64, device="cuda")
        torch.cuda.synchronize()  # la copia a GPU no cuenta como tiempo del solver
    else:
        datos = lote

    kwargs_extra = {}
    if STAB_THR is not None:
        kwargs_extra["stabThr"] = STAB_THR

    inicio = time.perf_counter()
    bary, log = ot.bregman.convolutional_barycenter2d_debiased(
        datos, reg, method=metodo,
        numItermax=NUM_ITER_MAX, stopThr=STOP_THR,
        log=True, warn=False, **kwargs_extra,
    )
    if backend == "gpu":
        torch.cuda.synchronize()  # esperar a la GPU antes de parar el cronómetro
    fin = time.perf_counter()

    if backend == "gpu":
        mem_pico = torch.cuda.max_memory_allocated() / (1024 ** 2)
        bary = bary.detach().cpu().numpy()
    else:
        mem_pico = proceso.memory_info().rss / (1024 ** 2) - mem_antes
        bary = np.asarray(bary)

    return bary, fin - inicio, mem_pico, log.get("niter", None)
