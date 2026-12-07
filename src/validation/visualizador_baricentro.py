# -*- coding: utf-8 -*-
"""
visualizador_baricentro.py
---------------------------
Herramienta interactiva para ver, en tiempo real, como cambia el
baricentro de Wasserstein al mover el parametro de regularizacion (reg)
y la cantidad de imagenes usadas. Pensado para decidir, mirando el
resultado, que combinacion de reg / n_imagenes es "factible" para tu
problema (es decir, que produce un baricentro que conserva la
informacion util de las radiografias).

IMPORTANTE: este script usa SOLO GPU (CUDA). Si no detecta una GPU
disponible, se detiene con un mensaje de error en vez de caer a CPU.

REQUISITOS (una sola vez):
    pip install pydicom pot numpy pillow matplotlib
    pip install torch --index-url https://download.pytorch.org/whl/cu128

USO:
    1. Deja este script junto a una carpeta "imagenes" con tus .dcm
       (la misma carpeta que usa benchmark.py).
    2. Corre:  python visualizador_baricentro.py
    3. Se abre una ventana con:
       - Dos paneles de resultado uno junto al otro: "Baricentro estandar"
         y "Baricentro debiased" (version que corrige el difuminado
         propio de la regularizacion entropica, dando mas nitidez con
         el mismo reg, ver docstring del modulo).
       - A la derecha: miniaturas de las imagenes de entrada usadas.
       - Sliders: "reg" (escala logaritmica, hasta 0.0001), "n_imagenes"
         y "numItermax" (tope de iteraciones del algoritmo).
       - El calculo SOLO se dispara al presionar el boton (no al mover
         los sliders); cada click calcula AMBAS versiones para que las
         compares directamente.
       - Debajo de cada panel: tiempo de computo en GPU, iteraciones
         usadas vs el limite, y si convergio o no (en rojo si no).
         Si reg queda demasiado bajo y aparecen NaN/Inf en esa version,
         se avisa en vez de mostrar una imagen rota.

Cambia RESOLUCION mas abajo si quieres explorar a otro tamano.
"""

import os
import glob
import time

import numpy as np
import pydicom
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import ot

try:
    import torch
except ImportError:
    raise SystemExit(
        "Este script necesita PyTorch con CUDA.\n"
        "Instala con: pip install torch --index-url https://download.pytorch.org/whl/cu128"
    )

if not torch.cuda.is_available():
    raise SystemExit(
        "No se detecto una GPU con CUDA disponible.\n"
        "Este script esta pensado para usar SOLO GPU.\n"
        "Verifica con: python -c \"import torch; print(torch.cuda.is_available())\""
    )

DEVICE = torch.device("cuda")

# ---------------------------------------------------------------------------
# CONFIGURACION - ajustar aqui si se necesita
# ---------------------------------------------------------------------------
# src/validation/visualizador_baricentro.py -> parents[2] = Tesis/
from pathlib import Path as _Path
CARPETA_IMAGENES = str(_Path(__file__).resolve().parents[2] / "data" / "raw" / "rsna" / "muestra_validacion")
RESOLUCION = 196          # tamano fijo de trabajo (cambialo si quieres)
REG_MIN, REG_MAX = 0.0001, 0.05   # reg muy bajo puede volverse inestable, ver docstring
N_MIN = 1
MAX_MINIATURAS = 8        # cuantas miniaturas de entrada se muestran a la vez
NUMITERMAX_MIN, NUMITERMAX_MAX, NUMITERMAX_STEP = 500, 6000, 500
STOPTHR = 1e-4


def cargar_imagen_dcm(ruta, resolucion):
    """Lee, redimensiona y normaliza un DICOM a distribucion de probabilidad."""
    ds = pydicom.dcmread(ruta)
    arr = ds.pixel_array.astype(np.float32)
    img = Image.fromarray(arr).resize((resolucion, resolucion), Image.BILINEAR)
    arr = np.clip(np.array(img, dtype=np.float64), 0, None)
    total = arr.sum()
    if total == 0:
        raise ValueError(f"{ruta} quedo en cero tras normalizar.")
    return arr / total


def calcular_baricentro(imagenes_np, reg, numitermax, debiased):
    """Corre convolutional_barycenter2d (o su version debiased) en GPU.

    La version debiased corrige el sesgo de difuminado que introduce la
    regularizacion entropica, dando resultados mas nitidos SIN tener que
    bajar reg tanto como con la version estandar (mas estable numericamente).
    """
    lote = np.stack(imagenes_np, axis=0)
    datos = torch.tensor(lote, dtype=torch.float64, device=DEVICE)

    funcion = ot.bregman.convolutional_barycenter2d
    nombre_metodo = "estandar"
    if debiased:
        funcion_debiased = getattr(ot.bregman, "convolutional_barycenter2d_debiased", None)
        if funcion_debiased is not None:
            funcion = funcion_debiased
            nombre_metodo = "debiased"
        else:
            print("Aviso: tu version de POT no tiene convolutional_barycenter2d_debiased; "
                  "se uso la version estandar.")

    inicio = time.perf_counter()
    bar, log = funcion(
        datos, reg, numItermax=numitermax, stopThr=STOPTHR, log=True, warn=False
    )
    torch.cuda.synchronize()
    tiempo = time.perf_counter() - inicio

    bar_np = bar.detach().cpu().numpy()
    hay_nan = bool(np.isnan(bar_np).any()) or bool(np.isinf(bar_np).any())
    return bar_np, tiempo, log.get("niter", None), nombre_metodo, hay_nan


def main():
    rutas = sorted(glob.glob(os.path.join(CARPETA_IMAGENES, "*.dcm")))
    if not rutas:
        raise SystemExit(f"No se encontraron archivos .dcm en la carpeta '{CARPETA_IMAGENES}'.")

    n_max = len(rutas)
    print(f"Se encontraron {n_max} imagenes .dcm. Cargando a {RESOLUCION}px...")
    imagenes_np = [cargar_imagen_dcm(r, RESOLUCION) for r in rutas]
    print("GPU detectada:", torch.cuda.get_device_name(0))

    n_inicial = min(4, n_max)
    reg_inicial = 0.01

    fig = plt.figure(figsize=(12, 7))
    fig.suptitle("Explorador de baricentro de Wasserstein (GPU / CUDA)", fontsize=13)

    # --- resultados lado a lado: estandar (izq) vs debiased (centro) ---
    ax_bar_std = fig.add_axes([0.03, 0.32, 0.3, 0.55])
    ax_bar_std.set_title("Baricentro estandar")
    ax_bar_std.axis("off")
    img_bar_std = ax_bar_std.imshow(np.zeros((RESOLUCION, RESOLUCION)), cmap="gray")
    info_std = ax_bar_std.text(0, -0.06, "", transform=ax_bar_std.transAxes,
                                fontsize=8, va="top")

    ax_bar_deb = fig.add_axes([0.36, 0.32, 0.3, 0.55])
    ax_bar_deb.set_title("Baricentro debiased")
    ax_bar_deb.axis("off")
    img_bar_deb = ax_bar_deb.imshow(np.zeros((RESOLUCION, RESOLUCION)), cmap="gray")
    info_deb = ax_bar_deb.text(0, -0.06, "", transform=ax_bar_deb.transAxes,
                                fontsize=8, va="top")

    # --- miniaturas de entrada (columna derecha) ---
    cols, rows = 2, 4
    thumb_axes = []
    for i in range(MAX_MINIATURAS):
        ax = fig.add_axes([
            0.69 + (i % cols) * 0.15,
            0.80 - (i // cols) * 0.19,
            0.13, 0.16,
        ])
        ax.axis("off")
        thumb_axes.append(ax)

    if n_max > MAX_MINIATURAS:
        fig.text(0.69, 0.9, f"(primeras {MAX_MINIATURAS} de {n_max} imagenes)",
                  fontsize=8, color="gray")

    # --- sliders ---
    ax_reg = fig.add_axes([0.1, 0.18, 0.5, 0.03])
    slider_reg = Slider(
        ax_reg, "reg (log10)", np.log10(REG_MIN), np.log10(REG_MAX),
        valinit=np.log10(reg_inicial),
    )

    ax_n = fig.add_axes([0.1, 0.12, 0.5, 0.03])
    slider_n = Slider(ax_n, "n_imagenes", N_MIN, n_max, valinit=n_inicial, valstep=1)

    ax_iter = fig.add_axes([0.1, 0.06, 0.5, 0.03])
    slider_iter = Slider(
        ax_iter, "numItermax", NUMITERMAX_MIN, NUMITERMAX_MAX,
        valinit=1000, valstep=NUMITERMAX_STEP,
    )

    ax_btn = fig.add_axes([0.7, 0.1, 0.16, 0.07])
    btn = Button(ax_btn, "Recalcular\n(estandar + debiased)")

    def _mostrar_resultado(ax_img, texto_ax, reg, n, numitermax, seleccion, debiased):
        bar_np, tiempo, niter, metodo, hay_nan = calcular_baricentro(
            seleccion, reg, numitermax, debiased
        )
        if hay_nan:
            texto_ax.set_text(f"reg={reg:.6f}: INESTABLE (NaN/Inf)")
            texto_ax.set_color("crimson")
            return
        ax_img.set_data(bar_np)
        ax_img.set_clim(bar_np.min(), bar_np.max())

        no_convergio = (niter is not None) and (niter >= numitermax)
        texto_ax.set_color("crimson" if no_convergio else "black")
        estado = "no convergio" if no_convergio else "OK"
        texto_ax.set_text(
            f"iter: {niter}/{numitermax} ({estado})   |   {tiempo:.3f} s"
        )

    def recalcular(_event=None):
        reg = 10 ** slider_reg.val
        n = int(slider_n.val)
        numitermax = int(slider_iter.val)
        seleccion = imagenes_np[:n]

        for ax in thumb_axes:
            ax.clear()
            ax.axis("off")
        for i, ax in enumerate(thumb_axes[:min(n, MAX_MINIATURAS)]):
            ax.imshow(seleccion[i], cmap="gray")
            ax.set_title(os.path.basename(rutas[i]), fontsize=7)

        fig.suptitle(
            f"Explorador de baricentro de Wasserstein (GPU / CUDA)   "
            f"|   reg={reg:.6f}   n={n}",
            fontsize=12,
        )

        _mostrar_resultado(img_bar_std, info_std, reg, n, numitermax, seleccion, debiased=False)
        _mostrar_resultado(img_bar_deb, info_deb, reg, n, numitermax, seleccion, debiased=True)

        fig.canvas.draw_idle()

    # Los sliders solo actualizan su valor (y las miniaturas si cambia
    # n_imagenes); el calculo del baricentro se dispara UNICAMENTE con
    # el boton "Recalcular".
    def actualizar_miniaturas(_event=None):
        n = int(slider_n.val)
        seleccion = imagenes_np[:n]
        for ax in thumb_axes:
            ax.clear()
            ax.axis("off")
        for i, ax in enumerate(thumb_axes[:min(n, MAX_MINIATURAS)]):
            ax.imshow(seleccion[i], cmap="gray")
            ax.set_title(os.path.basename(rutas[i]), fontsize=7)
        fig.canvas.draw_idle()

    slider_n.on_changed(actualizar_miniaturas)
    btn.on_clicked(recalcular)

    recalcular()
    plt.show()


if __name__ == "__main__":
    main()