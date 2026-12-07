"""
metricas_extra.py
=================
Métricas adicionales para comparar el baricentro de Wasserstein con el promedio
euclidiano. Por ahora contiene una sola: la DENSIDAD DE BORDES RELATIVA.

Motivación
----------
El SSIM (y el PSNR) contra las fuentes favorece por construcción al promedio
euclidiano, porque este contiene ambas imágenes. Un promedio con dos juegos de
clavículas superpuestos puntúa bien aunque anatómicamente sea implausible.
Esta métrica mide lo que el SSIM no ve: si la imagen sintética tiene UNA sola
anatomía o la tiene DUPLICADA.

Definición
----------
    dens(I)     = (# píxeles de borde de I dentro de la máscara) / (# píxeles de la máscara)
    dens_ref    = sum_i  w_i * dens(fuente_i)          (pesos del par; uniformes si no hay)
    dens_rel(S) = dens(S) / dens_ref

Interpretación (a calibrar con sus datos):
    ~ 1.0   la sintética tiene una densidad de bordes como la de una radiografía
            real: una sola anatomía.
    > 1.0   bordes de más: contornos duplicados / efecto fantasma
            (típico del promedio euclidiano de dos tórax desalineados).
    < 1.0   bordes de menos: imagen más suave o borrosa que las fuentes.

Notas de diseño
---------------
* Los umbrales del detector de bordes son RELATIVOS al percentil 99 del
  gradiente de cada imagen (umbral_modo="relativo", por defecto). Así, un borde
  con la mitad de contraste (como los del promedio euclidiano) se cuenta igual
  que un borde de contraste completo; si el umbral fuese absoluto, los
  contornos fantasma de bajo contraste quedarían por debajo y la métrica no
  los vería. También hay modo "absoluto" para usarlo como comprobación.
* Se usa Canny (con supresión de no máximos) para que el grosor del borde no
  dependa del desenfoque.
* Todo se calcula dentro de una máscara elíptica (la misma de la etapa 7), para
  no contar bordes del marco, hombros y esquinas.
* La métrica es DESCRIPTIVA. No sustituye la inspección visual ciega ni el
  desempeño del clasificador; además es sensible a los parámetros del detector,
  por eso conviene calibrarlos (ver `__main__` y la nota al final del archivo)
  y reportar siempre las mismas configuraciones para baricentro y euclidiano.

Dependencias: numpy, opencv (cv2).
"""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Parámetros por defecto del detector (calibrar con los pares de la inspección)
# --------------------------------------------------------------------------- #
SIGMA_DEFECTO = 1.0        # suavizado gaussiano previo (px)
K_ALTO_DEFECTO = 0.30      # umbral alto de Canny = K_ALTO * p99 del gradiente
K_BAJO_DEFECTO = 0.15      # umbral bajo de Canny = K_BAJO * p99 del gradiente
PERCENTIL_REF = 99.0       # percentil del gradiente usado como referencia


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _a_uint8(img: np.ndarray) -> np.ndarray:
    """Convierte a uint8 2D sin reescalar el contraste.

    * uint8   -> se usa tal cual.
    * float   -> se asume en [0, 1] y se recorta a ese rango.
    """
    a = np.asarray(img)
    if a.ndim != 2:
        raise ValueError(f"Se esperaba una imagen 2D, llegó con forma {a.shape}")
    if a.dtype == np.uint8:
        return a
    a = np.nan_to_num(a.astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)


def mascara_toracica(
    forma: tuple[int, int],
    cy: float = 0.5,
    cx: float = 0.5,
    ry: float = 0.46,
    rx: float = 0.42,
) -> np.ndarray:
    """Elipse booleana centrada (mismos valores por defecto que la etapa 7)."""
    h, w = forma
    yy, xx = np.mgrid[0:h, 0:w]
    y = (yy + 0.5) / h
    x = (xx + 0.5) / w
    return (((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2) <= 1.0


# --------------------------------------------------------------------------- #
# Mapa de bordes y densidad
# --------------------------------------------------------------------------- #
def mapa_bordes(
    img: np.ndarray,
    sigma: float = SIGMA_DEFECTO,
    k_alto: float = K_ALTO_DEFECTO,
    k_bajo: float = K_BAJO_DEFECTO,
    umbral_modo: str = "relativo",
    umbral_alto_abs: float = 60.0,
    umbral_bajo_abs: float = 30.0,
    mascara: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Devuelve un mapa booleano de bordes (Canny) restringido a `mascara`.

    umbral_modo="relativo": umbrales = k * p99 del gradiente (dentro de la máscara).
    umbral_modo="absoluto": umbrales fijos en unidades de gradiente Sobel sobre
                            la imagen uint8 (`umbral_alto_abs`, `umbral_bajo_abs`).
    """
    if umbral_modo not in ("relativo", "absoluto"):
        raise ValueError("umbral_modo debe ser 'relativo' o 'absoluto'")

    u8 = _a_uint8(img)
    if mascara is None:
        mascara = mascara_toracica(u8.shape)
    mascara = np.asarray(mascara, dtype=bool)
    if mascara.shape != u8.shape:
        raise ValueError("La máscara y la imagen deben tener la misma forma")

    suave = cv2.GaussianBlur(u8, (0, 0), sigmaX=sigma) if sigma > 0 else u8

    if umbral_modo == "relativo":
        # Mismo operador que usa Canny con L2gradient=True (Sobel 3x3, sin normalizar)
        gx = cv2.Sobel(suave, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(suave, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        ref = float(np.percentile(grad[mascara], PERCENTIL_REF))
        if ref <= 1e-6:                      # imagen plana: no hay bordes
            return np.zeros_like(mascara)
        t_alto, t_bajo = k_alto * ref, k_bajo * ref
    else:
        t_alto, t_bajo = umbral_alto_abs, umbral_bajo_abs

    bordes = cv2.Canny(suave, t_bajo, t_alto, apertureSize=3, L2gradient=True) > 0
    return bordes & mascara


def densidad_bordes(img: np.ndarray, mascara: Optional[np.ndarray] = None, **kw) -> float:
    """Fracción de píxeles de borde dentro de la máscara."""
    u8 = _a_uint8(img)
    if mascara is None:
        mascara = mascara_toracica(u8.shape)
    mascara = np.asarray(mascara, dtype=bool)
    bordes = mapa_bordes(u8, mascara=mascara, **kw)
    return float(bordes.sum() / max(int(mascara.sum()), 1))


# --------------------------------------------------------------------------- #
# Métrica principal
# --------------------------------------------------------------------------- #
def densidad_bordes_relativa(
    sintetica: np.ndarray,
    fuentes: Sequence[np.ndarray],
    pesos: Optional[Sequence[float]] = None,
    mascara: Optional[np.ndarray] = None,
    **kw,
) -> dict:
    """Densidad de bordes relativa de una sintética respecto a sus fuentes.

    Parámetros
    ----------
    sintetica : imagen 2D (baricentro o promedio euclidiano).
    fuentes   : lista de imágenes 2D que la generaron (en el caso actual, 2).
    pesos     : pesos del par (peso_a, peso_b). Si es None, uniformes.
    mascara   : máscara booleana; por defecto, la elipse torácica.
    **kw      : parámetros del detector (sigma, k_alto, k_bajo, umbral_modo, ...).
                IMPORTANTE: usar los mismos para baricentro y euclidiano.

    Devuelve un diccionario con:
        dens_sintetica, dens_fuentes (lista), dens_ref, dens_rel
    """
    if len(fuentes) == 0:
        raise ValueError("Se necesita al menos una fuente")

    if pesos is None:
        w = np.full(len(fuentes), 1.0 / len(fuentes))
    else:
        w = np.asarray(pesos, dtype=np.float64)
        if w.shape != (len(fuentes),):
            raise ValueError("Debe haber un peso por fuente")
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("Los pesos deben ser no negativos y sumar > 0")
        w = w / w.sum()

    if mascara is None:
        mascara = mascara_toracica(_a_uint8(sintetica).shape)

    d_fuentes = [densidad_bordes(f, mascara=mascara, **kw) for f in fuentes]
    d_sint = densidad_bordes(sintetica, mascara=mascara, **kw)
    d_ref = float(np.dot(w, d_fuentes))
    d_rel = float(d_sint / d_ref) if d_ref > 0 else float("nan")

    return {
        "dens_sintetica": d_sint,
        "dens_fuentes": d_fuentes,
        "dens_ref": d_ref,
        "dens_rel": d_rel,
    }


# --------------------------------------------------------------------------- #
# Autoprueba con imágenes sintéticas (sin datos reales)
# --------------------------------------------------------------------------- #
def _banda(forma, y0, ancho=6.0, x0=None, x1=None):
    """Banda horizontal brillante suave (parecida a una clavícula)."""
    h, w = forma
    yy = np.arange(h)[:, None] * np.ones((1, w))
    b = np.exp(-0.5 * ((yy - y0) / (ancho / 2.0)) ** 2)
    if x0 is not None:
        xx = np.arange(w)[None, :] * np.ones((h, 1))
        b = b * ((xx >= x0) & (xx <= x1))
    return b


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    forma = (224, 224)

    # Fuente A y B: una "clavícula" en posiciones distintas + ruido leve
    A = 0.15 + 0.6 * _banda(forma, 95) + rng.normal(0, 0.01, forma)
    B = 0.15 + 0.6 * _banda(forma, 115) + rng.normal(0, 0.01, forma)
    A, B = np.clip(A, 0, 1), np.clip(B, 0, 1)

    pesos = (0.5, 0.5)
    euclidiano = pesos[0] * A + pesos[1] * B                        # dos bandas a medio contraste
    ideal = np.clip(0.15 + 0.6 * _banda(forma, 105)                  # una banda en posición intermedia
                    + rng.normal(0, 0.01, forma), 0, 1)

    for modo in ("relativo", "absoluto"):
        r_e = densidad_bordes_relativa(euclidiano, [A, B], pesos, umbral_modo=modo)
        r_i = densidad_bordes_relativa(ideal, [A, B], pesos, umbral_modo=modo)
        print(f"[{modo:9s}] dens_rel euclidiano (2 contornos) = {r_e['dens_rel']:.2f}"
              f" | dens_rel 'ideal' (1 contorno) = {r_i['dens_rel']:.2f}")

    # NOTA DE CALIBRACIÓN
    # Con radiografías reales, antes de usar la métrica en serio:
    #   1. Revise el par 002 de AP 224: el euclidiano debería dar un dens_rel
    #      claramente mayor que el baricentro.
    #   2. Dibuje `mapa_bordes(...)` de fuentes, euclidiano y baricentro para
    #      comprobar que Canny marca costillas/clavículas y no ruido.
    #   3. Si marca ruido, suba k_bajo/k_alto o sigma; si pierde estructuras,
    #      bájelos. Fije los valores UNA vez y no los cambie entre métodos.
    #   4. Repita con umbral_modo="absoluto" como comprobación de robustez.
