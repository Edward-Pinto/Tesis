# -*- coding: utf-8 -*-
"""barycenter_pipeline.py — Baricentro de Wasserstein (estándar o debiased) + medición de costo.

`variante="estandar"` usa ot.bregman.convolutional_barycenter2d (minimiza el costo
regularizado). `variante="debiased"` usa convolutional_barycenter2d_debiased (minimiza
la suma ponderada de divergencias de Sinkhorn: menos desenfoque, más costo).
Ambas comparten `metodo` (sinkhorn / sinkhorn_log) y los pesos por imagen.
Mide tiempo (solo solver), memoria pico e iteraciones.
"""

import os
import time

import numpy as np
import ot
import psutil

from config import NUM_ITER_MAX, STAB_THR, STOP_THR

try:
    import torch
except ImportError:
    torch = None


VARIANTES_BARY = ("debiased", "estandar")


def medir_y_generar_barycenter(lote, reg, backend, metodo="sinkhorn", pesos=None,
                               variante="debiased", num_iter_max=None, stop_thr=None):
    """Calcula el baricentro de un lote y mide su costo.

    lote : (n_imagenes, H, W), cada imagen suma 1 (float64).
    reg  : regularización entrópica efectiva.
    backend : "cpu" | "gpu".   metodo : "sinkhorn" | "sinkhorn_log".
    pesos : array (n_imagenes,) que suma 1, o None (uniformes).
    variante : "debiased" (POT convolutional_barycenter2d_debiased) o "estandar"
               (POT convolutional_barycenter2d).
    num_iter_max / stop_thr : sobrescriben las constantes del módulo (None = usarlas).

    Devuelve (bary, tiempo_s, memoria_mb, iteraciones). Si el solver llega a
    NUM_ITER_MAX sin converger devuelve NUM_ITER_MAX - 1 sin avisar
    (warn=False); main.py lo marca en la columna "convergio".
    """
    if variante not in VARIANTES_BARY:
        raise ValueError(f"variante de baricentro desconocida: {variante!r}. Usa {VARIANTES_BARY}.")
    solver = (ot.bregman.convolutional_barycenter2d_debiased if variante == "debiased"
              else ot.bregman.convolutional_barycenter2d)
    if backend == "gpu" and torch is None:
        raise RuntimeError("backend='gpu' pedido pero PyTorch no está instalado.")

    num_iter_max = NUM_ITER_MAX if num_iter_max is None else int(num_iter_max)
    stop_thr = STOP_THR if stop_thr is None else float(stop_thr)

    proceso = psutil.Process(os.getpid())
    mem_antes = proceso.memory_info().rss / (1024 ** 2)

    if backend == "gpu":
        torch.cuda.reset_peak_memory_stats()  # pico de ESTE cálculo, no acumulado
        datos = torch.tensor(lote, dtype=torch.float64, device="cuda")
        w = None if pesos is None else torch.tensor(pesos, dtype=torch.float64, device="cuda")
        torch.cuda.synchronize()  # la copia a GPU no cuenta como tiempo del solver
    else:
        datos = lote
        w = None if pesos is None else np.asarray(pesos, dtype=np.float64)

    kwargs_extra = {}
    if STAB_THR is not None:
        kwargs_extra["stabThr"] = STAB_THR

    inicio = time.perf_counter()
    bary, log = solver(
        datos, reg, weights=w, method=metodo,
        numItermax=num_iter_max, stopThr=stop_thr,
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
